#!/usr/bin/env python3
"""
3.16 · Desgloses de la evaluación final (no ajusta nada: solo lee resultados y notas ya guardados por hibrido.py evaluar).

Para cada banco y sistema (basic_pitch, propio, hibrido):
  - micro (sumando notas) y macro (media por canción) de P, R y F1, desde TP/FP/FN;
  - notas destruidas y recuperadas respecto a Basic Pitch y respecto al propio (por referencias emparejadas);
  - errores de octava y duplicados;
  - recall por instrumento de la referencia y por registro (grave < Do3, medio, agudo >= Do5);
  - propuestas: número, referencias nuevas, referencias perdidas (desplazamientos) y precisión.
Para el piloto, además, por grupo de escenario (experimentos_piloto.resumir) y por familia.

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
SISTEMAS = ("basic_pitch", "propio", "hibrido")


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def registro(p):
    return "grave (<Do3)" if p < 48 else "agudo (>=Do5)" if p >= 72 else "medio"


def main():
    from metricas import emparejar
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True); ap.add_argument("--notas", required=True)
    ap.add_argument("--bancos", nargs="+", required=True); ap.add_argument("--indice-piloto"); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    res = json.loads(Path(a.res).read_text(encoding="utf-8"))
    out = {}
    familias = {}
    if a.indice_piloto:
        familias = {u: v["familia"] for u, v in json.loads(Path(a.indice_piloto).read_text(encoding="utf-8"))["clips"].items()}
    for b in a.bancos:
        b = Path(b); nb = b.name
        acc = {s: {"tp": 0, "fp": 0, "fn": 0, "oct": 0, "dup": 0, "f1s": [], "dest_bp": 0, "rec_bp": 0, "dest_pr": 0, "rec_pr": 0}
               for s in SISTEMAS}
        por_inst, por_reg, por_fam = {}, {}, {}
        prop = {"n": 0, "nuevas": 0, "perdidas": 0, "canciones_con_perdidas": 0}
        canciones = 0
        for d in sorted(b.iterdir()):
            k = f"{nb}/{d.name}"
            if k not in res:
                continue
            canciones += 1
            r = res[k]
            v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
            ref = [[n[0], n[1], int(n[2]), c] for c, x in v["verdad"].items() if c != "drums" for n in x]
            notas = json.loads((Path(a.notas) / nb / f"{d.name}.json").read_text(encoding="utf-8"))["sistemas"]
            emp = {s: {int(i) for i, _ in emparejar([list(e[:3]) for e in notas[s]], [x[:3] for x in ref])} for s in SISTEMAS}
            for s in SISTEMAS:
                m = r[s]; t = acc[s]
                assert m["tp"] == len(emp[s]), (k, s)          # las notas guardadas reproducen las métricas
                t["tp"] += m["tp"]; t["fp"] += m["fp"]; t["fn"] += m["fn"]; t["oct"] += m["errores_octava"]; t["dup"] += m["duplicados"]
                t["f1s"].append(f1(m["tp"], m["fp"], m["fn"])[2])
                t["dest_bp"] += len(emp["basic_pitch"] - emp[s]); t["rec_bp"] += len(emp[s] - emp["basic_pitch"])
                t["dest_pr"] += len(emp["propio"] - emp[s]); t["rec_pr"] += len(emp[s] - emp["propio"])
                for i, x in enumerate(ref):
                    for clave, dic in ((x[3], por_inst), (registro(x[2]), por_reg), (familias.get(d.name[len("cancion_"):]), por_fam)):
                        if clave is None:
                            continue
                        z = dic.setdefault(clave, {}).setdefault(s, [0, 0]); z[0] += int(i in emp[s]); z[1] += 1
            pr = r["propuestas"]
            prop["n"] += pr["n"]; prop["nuevas"] += pr["referencias_nuevas"]; prop["perdidas"] += pr["referencias_perdidas"]
            prop["canciones_con_perdidas"] += int(pr["referencias_perdidas"] > 0)
        sal = {"canciones": canciones, "sistemas": {}}
        for s, t in acc.items():
            p, rr, ff = f1(t["tp"], t["fp"], t["fn"])
            sal["sistemas"][s] = {"micro_precision": round(p, 4), "micro_recall": round(rr, 4), "micro_f1": round(ff, 4),
                                  "macro_f1": round(float(np.mean(t["f1s"])), 4) if t["f1s"] else None,
                                  "tp": t["tp"], "fp": t["fp"], "fn": t["fn"], "errores_octava": t["oct"], "duplicados": t["dup"],
                                  "destruidas_vs_bp": t["dest_bp"], "recuperadas_vs_bp": t["rec_bp"],
                                  "destruidas_vs_propio": t["dest_pr"], "recuperadas_vs_propio": t["rec_pr"]}
        f1h = [x for x in acc["hibrido"]["f1s"]]
        sal["canciones_donde_hibrido_empeora"] = {
            "vs_basic_pitch": int(sum(h < bpf - 1e-9 for h, bpf in zip(f1h, acc["basic_pitch"]["f1s"]))),
            "vs_propio": int(sum(h < pf - 1e-9 for h, pf in zip(f1h, acc["propio"]["f1s"])))}
        sal["recall_por_instrumento"] = {c: {s: round(x[0] / x[1], 4) for s, x in d_.items()} | {"notas": d_["basic_pitch"][1]} for c, d_ in sorted(por_inst.items())}
        sal["recall_por_registro"] = {c: {s: round(x[0] / x[1], 4) for s, x in d_.items()} | {"notas": d_["basic_pitch"][1]} for c, d_ in sorted(por_reg.items())}
        if por_fam:
            sal["recall_por_familia"] = {c: {s: round(x[0] / x[1], 4) for s, x in d_.items()} | {"notas": d_["basic_pitch"][1]} for c, d_ in sorted(por_fam.items())}
        prop["precision"] = round(prop["nuevas"] / prop["n"], 4) if prop["n"] else None
        prop["recuperacion_neta"] = prop["nuevas"] - prop["perdidas"]
        sal["propuestas"] = prop
        lat = [res[f"{nb}/{d.name}"]["latencia_s"] for d in sorted(b.iterdir()) if f"{nb}/{d.name}" in res]
        sal["latencia_s"] = {"lecturas_bp_y_propio_total": round(sum(x["lecturas_bp_y_propio"] for x in lat), 1),
                             "validador_total": round(sum(x["validador"] for x in lat), 2)}
        out[nb] = sal
    Path(a.json).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: {"canciones": v["canciones"], **{s: (v["sistemas"][s]["micro_f1"], v["sistemas"][s]["micro_recall"]) for s in SISTEMAS}} for k, v in out.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
