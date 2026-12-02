#!/usr/bin/env python3
"""
3.16 · Desgloses de la evaluación final. No ajusta nada: solo lee los resultados y las notas guardadas por
«hibrido.py evaluar --notas». Cualquier inconsistencia detiene el análisis con un mensaje y código 1.

Comprobaciones previas (obligatorias para el conjunto bloqueado):
  - cada canción del banco tiene resultado y notas, con los tres sistemas y el bloque de propuestas;
  - no hay resultados de canciones que no estén en el banco; no hay dos bancos con el mismo nombre;
  - TP/FP/FN/errores de octava/duplicados son enteros >= 0;
  - las notas guardadas reproducen las métricas: emparejamiento uno a uno (referencias y estimaciones únicas),
    TP = parejas, FP = estimaciones no emparejadas, FN = referencias no emparejadas;
  - alturas enteras; la batería se excluye sin distinguir mayúsculas.
  (pruebas/metricas.emparejar devuelve pares (índice_referencia, índice_estimación); lo fija una prueba.)

Para cada banco y sistema (basic_pitch, propio, hibrido):
  - micro (sumando notas) y macro (media por canción) de precisión, recall y F1;
  - destruidas / recuperadas respecto a Basic Pitch y al propio, por CONJUNTOS de referencias emparejadas (una nota
    recuperada nunca oculta otra perdida);
  - errores de octava y duplicados; recall por instrumento de la referencia y por registro;
  - propuestas: total, las que recuperan referencias nuevas, referencias perdidas por desplazamiento, recuperación
    neta, canciones con pérdidas y precisión de propuestas (= referencias nuevas / propuestas; no es la precisión del
    híbrido).
Para el piloto (con --indice-piloto): por familia y por grupo de escenario (experimentos_piloto.resumir).

  python analisis_final.py --res res.json --notas carpeta_notas --bancos b1 [...] [--indice-piloto indice.json] --json salida.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(AQUI.parents[1] / "pruebas"))
SISTEMAS = ("basic_pitch", "propio", "hibrido")
CONTADORES = ("tp", "fp", "fn", "errores_octava", "duplicados")


class ErrorAnalisis(ValueError):
    pass


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def registro(p):
    return "grave (<Do3)" if p < 48 else "agudo (>=Do5)" if p >= 72 else "medio"


def entero_no_negativo(x):
    return isinstance(x, int) and not isinstance(x, bool) and x >= 0


def leer_ref(d: Path):
    v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
    ref = []
    for c, x in v["verdad"].items():
        if c.lower() == "drums":
            continue
        for n in x:
            if float(n[2]) != int(n[2]):
                raise ErrorAnalisis(f"{d}: altura no entera {n[2]}")
            ref.append([float(n[0]), float(n[1]), int(n[2]), c])
    return ref


def emparejar_comprobado(est, ref, m, clave):
    from metricas import emparejar
    pares = [(int(i), int(j)) for i, j in emparejar([list(e[:3]) for e in est], [x[:3] for x in ref])]
    ri = [i for i, _ in pares]; ej = [j for _, j in pares]
    if len(set(ri)) != len(ri) or len(set(ej)) != len(ej):
        raise ErrorAnalisis(f"{clave}: emparejamiento no es uno a uno")
    tp = len(pares)
    if (m["tp"], m["fp"], m["fn"]) != (tp, len(est) - tp, len(ref) - tp):
        raise ErrorAnalisis(f"{clave}: las notas guardadas no reproducen TP/FP/FN ({m['tp']}, {m['fp']}, {m['fn']}) != "
                            f"({tp}, {len(est) - tp}, {len(ref) - tp})")
    return set(ri)


def analizar_banco(b: Path, res: dict, notas_dir: Path, familias: dict | None):
    nb = b.name
    canciones = sorted(d for d in b.iterdir() if d.is_dir() and d.name.startswith("cancion_"))
    claves_banco = {f"{nb}/{d.name}" for d in canciones}
    sin_res = sorted(k for k in claves_banco if k not in res)
    ajenas = sorted(k for k in res if k.startswith(nb + "/") and k not in claves_banco)
    if sin_res or ajenas:
        raise ErrorAnalisis(f"{nb}: {len(sin_res)} canciones sin resultado (p. ej. {sin_res[:2]}), "
                            f"{len(ajenas)} resultados ajenos al banco (p. ej. {ajenas[:2]})")
    acc = {s: {"tp": 0, "fp": 0, "fn": 0, "oct": 0, "dup": 0, "por_cancion": [], "dest_bp": 0, "rec_bp": 0, "dest_pr": 0, "rec_pr": 0}
           for s in SISTEMAS}
    por_inst, por_reg, por_fam = {}, {}, {}
    prop = {"propuestas": 0, "que_recuperan_referencias_nuevas": 0, "referencias_perdidas_por_desplazamiento": 0,
            "canciones_con_perdidas": 0}
    lat = []
    for d in canciones:
        k = f"{nb}/{d.name}"; r = res[k]
        for s in SISTEMAS:
            if not isinstance(r.get(s), dict) or not all(entero_no_negativo(r[s].get(c)) for c in CONTADORES):
                raise ErrorAnalisis(f"{k}: el sistema {s} falta o tiene contadores no válidos")
        pr = r.get("propuestas")
        if not isinstance(pr, dict) or not all(entero_no_negativo(pr.get(c)) for c in ("n", "referencias_nuevas", "referencias_perdidas")):
            raise ErrorAnalisis(f"{k}: bloque de propuestas ausente o no válido")
        if pr["referencias_nuevas"] > pr["n"]:
            raise ErrorAnalisis(f"{k}: más referencias nuevas que propuestas")
        la = r.get("latencia_s", {})
        if not all(isinstance(la.get(c), (int, float)) and math.isfinite(la[c]) and la[c] >= 0 for c in ("lecturas_bp_y_propio", "validador")):
            raise ErrorAnalisis(f"{k}: latencia ausente o no finita")
        lat.append(la)
        fn_ = notas_dir / nb / f"{d.name}.json"
        if not fn_.exists():
            raise ErrorAnalisis(f"{k}: faltan sus notas guardadas")
        notas = json.loads(fn_.read_text(encoding="utf-8"))["sistemas"]
        if set(SISTEMAS) - set(notas):
            raise ErrorAnalisis(f"{k}: las notas guardadas no tienen los tres sistemas")
        ref = leer_ref(d)
        emp = {s: emparejar_comprobado(notas[s], ref, r[s], f"{k}/{s}") for s in SISTEMAS}
        fam = None
        if familias is not None:
            uid = d.name[len("cancion_"):]
            if uid not in familias:
                raise ErrorAnalisis(f"{k}: el clip {uid} no está en el índice del piloto")
            fam = familias[uid]
        for s in SISTEMAS:
            m = r[s]; t = acc[s]
            t["tp"] += m["tp"]; t["fp"] += m["fp"]; t["fn"] += m["fn"]; t["oct"] += m["errores_octava"]; t["dup"] += m["duplicados"]
            t["por_cancion"].append(prf(m["tp"], m["fp"], m["fn"]))
            t["dest_bp"] += len(emp["basic_pitch"] - emp[s]); t["rec_bp"] += len(emp[s] - emp["basic_pitch"])
            t["dest_pr"] += len(emp["propio"] - emp[s]); t["rec_pr"] += len(emp[s] - emp["propio"])
            for i, x in enumerate(ref):
                for clave, dic in ((x[3], por_inst), (registro(x[2]), por_reg), (fam, por_fam)):
                    if clave is not None:
                        z = dic.setdefault(clave, {}).setdefault(s, [0, 0]); z[0] += int(i in emp[s]); z[1] += 1
        prop["propuestas"] += pr["n"]; prop["que_recuperan_referencias_nuevas"] += pr["referencias_nuevas"]
        prop["referencias_perdidas_por_desplazamiento"] += pr["referencias_perdidas"]
        prop["canciones_con_perdidas"] += int(pr["referencias_perdidas"] > 0)
    sal = {"canciones": len(canciones), "sistemas": {}}
    for s, t in acc.items():
        p, rr, ff = prf(t["tp"], t["fp"], t["fn"]); pc = np.array(t["por_cancion"])
        sal["sistemas"][s] = {"micro_precision": round(p, 4), "micro_recall": round(rr, 4), "micro_f1": round(ff, 4),
                              "macro_precision": round(float(pc[:, 0].mean()), 4), "macro_recall": round(float(pc[:, 1].mean()), 4),
                              "macro_f1": round(float(pc[:, 2].mean()), 4),
                              "tp": t["tp"], "fp": t["fp"], "fn": t["fn"], "errores_octava": t["oct"], "duplicados": t["dup"],
                              "destruidas_vs_bp": t["dest_bp"], "recuperadas_vs_bp": t["rec_bp"],
                              "destruidas_vs_propio": t["dest_pr"], "recuperadas_vs_propio": t["rec_pr"]}
    f1 = {s: [x[2] for x in acc[s]["por_cancion"]] for s in SISTEMAS}
    sal["canciones_donde_hibrido_empeora_f1"] = {
        "vs_basic_pitch": int(sum(h < x - 1e-9 for h, x in zip(f1["hibrido"], f1["basic_pitch"]))),
        "vs_propio": int(sum(h < x - 1e-9 for h, x in zip(f1["hibrido"], f1["propio"])))}
    tabla = lambda dic: {c: {s: round(x[0] / x[1], 4) for s, x in v.items()} | {"notas": v["basic_pitch"][1]} for c, v in sorted(dic.items())}
    sal["recall_por_instrumento"] = tabla(por_inst); sal["recall_por_registro"] = tabla(por_reg)
    if familias is not None:
        sal["recall_por_familia"] = tabla(por_fam)
    prop["recuperacion_neta"] = prop["que_recuperan_referencias_nuevas"] - prop["referencias_perdidas_por_desplazamiento"]
    prop["precision_de_propuestas"] = round(prop["que_recuperan_referencias_nuevas"] / prop["propuestas"], 4) if prop["propuestas"] else None
    sal["propuestas"] = prop
    sal["latencia_s"] = {"lecturas_bp_y_propio_total": round(sum(x["lecturas_bp_y_propio"] for x in lat), 1),
                         "validador_total": round(sum(x["validador"] for x in lat), 2)}
    return sal


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True); ap.add_argument("--notas", required=True)
    ap.add_argument("--bancos", nargs="+", required=True); ap.add_argument("--indice-piloto"); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    try:
        res = json.loads(Path(a.res).read_text(encoding="utf-8"))
        nombres = [Path(b).name for b in a.bancos]
        if len(set(nombres)) != len(nombres):
            raise ErrorAnalisis("dos bancos con el mismo nombre de carpeta")
        conocidos = set(nombres)
        ajenos = sorted({k.split("/", 1)[0] for k in res} - conocidos)
        if ajenos:
            raise ErrorAnalisis(f"resultados de bancos no pedidos: {ajenos}")
        familias = None
        if a.indice_piloto:
            familias = {u: v["familia"] for u, v in json.loads(Path(a.indice_piloto).read_text(encoding="utf-8"))["clips"].items()}
        out = {Path(b).name: analizar_banco(Path(b), res, Path(a.notas), familias) for b in a.bancos}
        if a.indice_piloto:
            import experimentos_piloto as EP
            # experimentos_piloto.resumir espera las carpetas «principal»/«principal+octavas» bajo una salida con indice.json
            out["grupos_de_escenario"] = EP.resumir(Path(a.indice_piloto).parent, Path(a.res))
    except ErrorAnalisis as e:
        print("ANÁLISIS DETENIDO:", e); sys.exit(1)
    Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: {s: (v["sistemas"][s]["micro_f1"], v["sistemas"][s]["micro_recall"]) for s in SISTEMAS}
                      for k, v in out.items() if "sistemas" in v}, ensure_ascii=False))


if __name__ == "__main__":
    main()
