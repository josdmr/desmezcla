#!/usr/bin/env python3
"""
3.16 · Desgloses de la evaluación final. No ajusta nada: solo lee los resultados y las notas guardadas por
«hibrido.py evaluar --notas». Cualquier error de lectura o inconsistencia detiene el análisis con un mensaje y
código 1, sin dejar un informe parcial.

Comprobaciones previas (obligatorias para el conjunto bloqueado):
  - res.json es un objeto; cada entrada es un objeto; ningún banco vacío, repetido o no pedido;
  - cada canción del banco tiene resultado y notas; no hay resultados de canciones ajenas;
  - el archivo de notas es {"sistemas": {...}} con EXACTAMENTE los tres sistemas, cada uno una lista de notas válidas
    de 3 campos, que es lo que guarda «hibrido.py evaluar» (comun_316.error_nota con con_velocity=False);
  - ninguna identidad de partitura (semilla o uid) se repite entre canciones; solo se admite entre los bancos listados
    en --misma-particion y para la misma carpeta de canción (mismo material, otra verdad: el piloto);
  - la verdad es válida (comun_316.validar_verdad); la batería se excluye con comun_316.es_bateria;
  - TP/FP/FN/errores de octava/duplicados/propuestas son enteros >= 0 (no booleanos); latencias numéricas finitas >= 0;
  - emparejar() devuelve índices enteros (no booleanos, no decimales), dentro de rango y sin repetir; con ellos las
    notas guardadas reproducen exactamente TP, FP y FN. (pruebas/metricas.emparejar(est, ref) devuelve
    (índice_referencia, índice_estimación): lo fija la prueba test_emparejar_devuelve_referencia_y_estimacion.)
  - piloto: el índice no tiene uid repetidos, cada familia es una cadena no vacía y cada clip del índice está en
    cada banco del piloto analizado (y al revés).

Métricas (macro = media POR CANCIÓN; no es macro por instrumento ni por stem):
  - micro y macro de precisión, recall y F1;
  - destruidas / recuperadas respecto a Basic Pitch y al propio por CONJUNTOS de referencias emparejadas;
  - errores de octava y duplicados; recall por instrumento de la referencia y por registro (y por familia en el piloto);
  - propuestas: total, las que recuperan referencias nuevas, referencias perdidas por desplazamiento, recuperación neta,
    canciones con pérdidas y precisión de propuestas (= referencias nuevas / propuestas; no es la precisión del híbrido);
  - piloto: grupos de escenario con experimentos_piloto.resumir.

  python analisis_final.py --res res.json --notas carpeta_notas --bancos b1 [...] [--indice-piloto indice.json] --json salida.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(AQUI.parents[1] / "pruebas"))
from comun_316 import error_nota, identidad, leer_json, notas_referencia, numero  # noqa: E402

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
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool) and x >= 0


def indices_validos(pares, n_ref, n_est, clave):
    out = []
    for par in pares:
        if len(par) != 2:
            raise ErrorAnalisis(f"{clave}: emparejar devolvió un par mal formado")
        i, j = par
        for x, n, que in ((i, n_ref, "referencia"), (j, n_est, "estimación")):
            if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
                raise ErrorAnalisis(f"{clave}: índice de {que} no entero ({x!r})")
            if not 0 <= int(x) < n:
                raise ErrorAnalisis(f"{clave}: índice de {que} fuera de rango ({x} de {n})")
        out.append((int(i), int(j)))
    ri = [i for i, _ in out]; ej = [j for _, j in out]
    if len(set(ri)) != len(ri) or len(set(ej)) != len(ej):
        raise ErrorAnalisis(f"{clave}: emparejamiento no es uno a uno")
    return out


def emparejar_comprobado(est, ref, m, clave):
    from metricas import emparejar
    pares = indices_validos(emparejar([list(e[:3]) for e in est], [x[:3] for x in ref]), len(ref), len(est), clave)
    tp = len(pares)
    if (m["tp"], m["fp"], m["fn"]) != (tp, len(est) - tp, len(ref) - tp):
        raise ErrorAnalisis(f"{clave}: las notas guardadas no reproducen TP/FP/FN ({m['tp']}, {m['fp']}, {m['fn']}) != "
                            f"({tp}, {len(est) - tp}, {len(ref) - tp})")
    return {i for i, _ in pares}


def leer_notas(f: Path, clave):
    try:
        doc = leer_json(f)
    except Exception as e:
        raise ErrorAnalisis(f"{clave}: notas ilegibles ({e})")
    if not isinstance(doc, dict) or not isinstance(doc.get("sistemas"), dict):
        raise ErrorAnalisis(f"{clave}: el archivo de notas no es {{'sistemas': {{...}}}}")
    sis = doc["sistemas"]
    if set(sis) != set(SISTEMAS):
        raise ErrorAnalisis(f"{clave}: las notas deben tener exactamente {SISTEMAS}, tienen {sorted(sis)}")
    for s, notas in sis.items():
        if not isinstance(notas, list):
            raise ErrorAnalisis(f"{clave}/{s}: las notas no son una lista")
        for i, n in enumerate(notas):
            e = error_nota(n, con_velocity=False)
            if e:
                raise ErrorAnalisis(f"{clave}/{s}[{i}]: nota no válida ({e})")
    return sis


def leer_familias(indice: Path):
    try:
        doc = leer_json(indice)                               # rechaza uid repetidos (claves JSON repetidas)
    except Exception as e:
        raise ErrorAnalisis(f"índice del piloto ilegible ({e})")
    clips = doc.get("clips") if isinstance(doc, dict) else None
    if not isinstance(clips, dict) or not clips:
        raise ErrorAnalisis("índice del piloto sin clips")
    fam = {}
    for u, v in clips.items():
        f = v.get("familia") if isinstance(v, dict) else None
        if not isinstance(f, str) or not f.strip():
            raise ErrorAnalisis(f"índice del piloto: familia no válida para {u}")
        fam[u] = f
    return fam


def analizar_banco(b: Path, res: dict, notas_dir: Path, familias: dict | None):
    nb = b.name
    try:
        canciones = sorted(d for d in b.iterdir() if d.is_dir() and d.name.startswith("cancion_"))
    except Exception as e:
        raise ErrorAnalisis(f"{nb}: no se puede leer el banco ({e})")
    if not canciones:
        raise ErrorAnalisis(f"{nb}: el banco no tiene canciones")
    claves_banco = {f"{nb}/{d.name}" for d in canciones}
    sin_res = sorted(k for k in claves_banco if k not in res)
    ajenas = sorted(k for k in res if k.startswith(nb + "/") and k not in claves_banco)
    if sin_res or ajenas:
        raise ErrorAnalisis(f"{nb}: {len(sin_res)} canciones sin resultado (p. ej. {sin_res[:2]}), "
                            f"{len(ajenas)} resultados ajenos al banco (p. ej. {ajenas[:2]})")
    if familias is not None:
        uids = {d.name[len("cancion_"):] for d in canciones}
        if uids != set(familias):
            raise ErrorAnalisis(f"{nb}: el índice del piloto y el banco no tienen los mismos clips "
                                f"(solo en el banco: {sorted(uids - set(familias))[:2]}, solo en el índice: {sorted(set(familias) - uids)[:2]})")
    acc = {s: {"tp": 0, "fp": 0, "fn": 0, "oct": 0, "dup": 0, "por_cancion": [], "dest_bp": 0, "rec_bp": 0, "dest_pr": 0, "rec_pr": 0}
           for s in SISTEMAS}
    por_inst, por_reg, por_fam = {}, {}, {}
    prop = {"propuestas": 0, "que_recuperan_referencias_nuevas": 0, "referencias_perdidas_por_desplazamiento": 0,
            "canciones_con_perdidas": 0}
    lat = []
    for d in canciones:
        k = f"{nb}/{d.name}"; r = res[k]
        if not isinstance(r, dict):
            raise ErrorAnalisis(f"{k}: el resultado no es un objeto")
        for s in SISTEMAS:
            if not isinstance(r.get(s), dict) or not all(entero_no_negativo(r[s].get(c)) for c in CONTADORES):
                raise ErrorAnalisis(f"{k}: el sistema {s} falta o tiene contadores no válidos")
        pr = r.get("propuestas")
        if not isinstance(pr, dict) or not all(entero_no_negativo(pr.get(c)) for c in ("n", "referencias_nuevas", "referencias_perdidas")):
            raise ErrorAnalisis(f"{k}: bloque de propuestas ausente o no válido")
        if pr["referencias_nuevas"] > pr["n"]:
            raise ErrorAnalisis(f"{k}: más referencias nuevas que propuestas")
        la = r.get("latencia_s")
        if not isinstance(la, dict) or not all(numero(la.get(c)) and la[c] >= 0 for c in ("lecturas_bp_y_propio", "validador")):
            raise ErrorAnalisis(f"{k}: latencia ausente, booleana o no finita")
        lat.append(la)
        fn_ = notas_dir / nb / f"{d.name}.json"
        if not fn_.exists():
            raise ErrorAnalisis(f"{k}: faltan sus notas guardadas")
        notas = leer_notas(fn_, k)
        try:
            ref = notas_referencia(leer_json(d / "verdad.json"))
        except Exception as e:
            raise ErrorAnalisis(f"{k}: verdad no válida ({e})")
        emp = {s: emparejar_comprobado(notas[s], ref, r[s], f"{k}/{s}") for s in SISTEMAS}
        fam = familias[d.name[len("cancion_"):]] if familias is not None else None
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
    sal = {"canciones": len(canciones), "macro": "media por canción", "sistemas": {}}
    for s, t in acc.items():
        p, rr, ff = prf(t["tp"], t["fp"], t["fn"]); pc = np.array(t["por_cancion"], float).reshape(-1, 3)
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


def comprobar_identidades(bancos, autorizados=()):
    vistos = {}
    for b in bancos:
        b = Path(b)
        for d in sorted(x for x in b.iterdir() if x.is_dir() and x.name.startswith("cancion_")):
            try:
                ident = identidad(leer_json(d / "verdad.json"))
            except Exception as e:
                raise ErrorAnalisis(f"{d}: verdad ilegible ({e})")
            for campo, val in ident.items():
                previo = vistos.get((campo, val))
                if previo and previo != (b.name, d.name):
                    if not (previo[0] != b.name and {previo[0], b.name} <= set(autorizados) and previo[1] == d.name):
                        raise ErrorAnalisis(f"{campo} {val!r} repetido en {previo[0]}/{previo[1]} y {b.name}/{d.name}")
                vistos.setdefault((campo, val), (b.name, d.name))


def analizar(res_path, notas, bancos, indice_piloto=None, misma_particion=()):
    try:
        res = leer_json(res_path)
    except Exception as e:
        raise ErrorAnalisis(f"resultados ilegibles ({e})")
    if not isinstance(res, dict) or not res:
        raise ErrorAnalisis("los resultados no son un objeto no vacío")
    if any(not isinstance(k, str) or k.count("/") != 1 for k in res):
        raise ErrorAnalisis("hay claves de resultado que no son «banco/cancion_x»")
    nombres = [Path(b).name for b in bancos]
    if len(set(nombres)) != len(nombres):
        raise ErrorAnalisis("dos bancos con el mismo nombre de carpeta")
    ajenos = sorted({k.split("/", 1)[0] for k in res} - set(nombres))
    if ajenos:
        raise ErrorAnalisis(f"resultados de bancos no pedidos: {ajenos}")
    if misma_particion and not set(misma_particion) <= set(nombres):
        raise ErrorAnalisis("--misma-particion solo puede nombrar bancos analizados")
    comprobar_identidades(bancos, misma_particion)
    familias = leer_familias(Path(indice_piloto)) if indice_piloto else None
    out = {Path(b).name: analizar_banco(Path(b), res, Path(notas), familias) for b in bancos}
    if indice_piloto:
        import experimentos_piloto as EP
        try:
            out["grupos_de_escenario"] = EP.resumir(Path(indice_piloto).parent, Path(res_path))
        except ValueError as e:
            raise ErrorAnalisis(f"grupos de escenario: {e}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True); ap.add_argument("--notas", required=True)
    ap.add_argument("--bancos", nargs="+", required=True); ap.add_argument("--indice-piloto"); ap.add_argument("--json", required=True)
    ap.add_argument("--misma-particion", nargs="*", default=[], help="bancos que comparten material (p. ej. las dos verdades del piloto)")
    a = ap.parse_args()
    try:
        out = analizar(a.res, a.notas, a.bancos, a.indice_piloto, a.misma_particion)
        tmp = Path(a.json + ".tmp")
        tmp.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(a.json)                                   # nunca queda un informe parcial con el nombre final
    except ErrorAnalisis as e:
        print("ANÁLISIS DETENIDO:", e); sys.exit(1)
    except OSError as e:
        print("ANÁLISIS DETENIDO: no se pudo escribir el informe:", e); sys.exit(1)
    print(json.dumps({k: {s: (v["sistemas"][s]["micro_f1"], v["sistemas"][s]["micro_recall"]) for s in SISTEMAS}
                      for k, v in out.items() if "sistemas" in v}, ensure_ascii=False))


if __name__ == "__main__":
    main()
