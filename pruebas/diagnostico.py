#!/usr/bin/env python3
"""Clasifica los errores de transcripción del banco: por qué sobra o falta cada nota."""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

def emparejar(est, ref, tol=0.05):
    usados, tp_e = set(), set()
    orden = sorted(range(len(est)), key=lambda i: est[i][0])
    for i in orden:
        s, _, p = est[i][:3]
        mejor = None
        for j, r in enumerate(ref):
            if j in usados or r[2] != p or abs(r[0] - s) > tol: continue
            if mejor is None or abs(r[0] - s) < abs(ref[mejor][0] - s): mejor = j
        if mejor is not None: usados.add(mejor); tp_e.add(i)
    return tp_e, usados

def main(banco, archivo):
    fp, fn = Counter(), Counter()
    for d in sorted(Path(banco).glob("cancion_*")):
        v = json.loads((d / "verdad.json").read_text())["verdad"]
        res = json.loads((d / "salida" / archivo).read_text())
        ref = [n for c, x in v.items() if c != "drums" for n in x]
        est = [n[:3] + [p["stem"]] for p in res["pistas"] if not p["bateria"] for n in p["notas"]]
        tp_e, tp_r = emparejar(est, ref)
        on_r = np.array([r[0] for r in ref])
        for i, n in enumerate(est):
            if i in tp_e: continue
            s, e, p = n[:3]
            cerca = [r for r in ref if abs(r[0] - s) <= 0.05]
            sonando = [r for r in ref if r[0] - 0.05 <= s <= r[1]]
            dup = [m for k, m in enumerate(est) if k in tp_e and m[2] == p and abs(m[0] - s) <= 0.05]
            if dup: fp["duplicada en otro stem"] += 1
            elif any(abs(r[2] - p) == 12 for r in cerca): fp["octava equivocada"] += 1
            elif any(abs(r[2] - p) in (19, 24, 28, 31) for r in sonando): fp["armónico (5ª/2 oct)"] += 1
            elif any(abs(r[2] - p) == 12 for r in sonando): fp["armónico de octava (nota sostenida)"] += 1
            elif any(abs(r[2] - p) in (1, 2) for r in cerca): fp["semitono/tono equivocado"] += 1
            elif any(r[2] == p and 0.05 < abs(r[0] - s) <= 0.2 for r in ref): fp["inicio desplazado 50-200 ms"] += 1
            elif any(r[2] == p for r in sonando): fp["re-ataque falso de nota sostenida"] += 1
            else: fp["inventada (sin relación)"] += 1
        for j, r in enumerate(ref):
            if j in tp_r: continue
            s, e, p = r
            cerca = [n for n in est if abs(n[0] - s) <= 0.05]
            if any(n[2] == p and 0.05 < abs(n[0] - s) <= 0.2 for n in est): fn["detectada con inicio desplazado"] += 1
            elif any(abs(n[2] - p) == 12 for n in cerca): fn["detectada en otra octava"] += 1
            elif any(abs(n[2] - p) in (1, 2) for n in cerca): fn["detectada a 1-2 semitonos"] += 1
            elif any(n[2] == p and n[0] < s and n[1] > s for n in est): fn["fusionada con la nota anterior"] += 1
            else: fn["no detectada"] += 1
    tf, tn = sum(fp.values()), sum(fn.values())
    print(f"NOTAS QUE SOBRAN ({tf}):"); [print(f"  {v:5d} {100*v/tf:5.1f}%  {k}") for k, v in fp.most_common()]
    print(f"NOTAS QUE FALTAN ({tn}):"); [print(f"  {v:5d} {100*v/tn:5.1f}%  {k}") for k, v in fn.most_common()]

main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "correccion.json")
