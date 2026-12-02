#!/usr/bin/env python3
"""
Mide la detección de partes (intro, verso, coro...) contra la estructura real del banco v2.

  python pruebas/evaluar_partes.py carpeta_banco [--params '{"umbral":1.0}']

Métricas:
  - límites F1 (±1 compás, como en las evaluaciones de estructura musical con tolerancia)
  - tipo correcto por compás (grupos: Intro / Verso / Pre-coro+Build-up / Coro / Drop / Break+Puente / Outro)
  - repeticiones: F1 por pares de compases ("¿son la misma parte?")
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
GRUPO = {"Intro": "Intro", "Verso": "Verso", "Pre-coro": "Subida", "Build-up": "Subida", "Coro": "Coro",
         "Drop": "Drop", "Break": "Break", "Puente": "Break", "Outro": "Outro", "Instrumental": "Drop",
         "Canción completa": "?"}


def por_compas(partes, bordes):
    """Etiqueta de cada compás (según el centro del compás)."""
    out = []
    for a, b in zip(bordes[:-1], bordes[1:]):
        c = (a + b) / 2
        p = next((x for x in partes if x["inicio"] <= c < x["fin"]), None)
        out.append(p)
    return out


def evaluar(d: Path, det: dict):
    verdad = json.loads((d / "verdad.json").read_text())
    reales = verdad["partes"]
    compas = 240 / verdad["tempo"]
    dur = max(p["fin"] for p in reales)
    bordes = np.arange(0, dur + 1e-6, compas)
    pred = det["secciones"]
    # límites
    lr = [p["inicio"] for p in reales[1:]]
    lp = [p["inicio"] for p in pred[1:] if p["inicio"] < dur - compas]
    usados, tp = set(), 0
    for t in lp:
        j = min(range(len(lr)), key=lambda k: abs(lr[k] - t)) if lr else None
        if j is not None and j not in usados and abs(lr[j] - t) <= compas * 1.05:
            usados.add(j)
            tp += 1
    P = tp / len(lp) if lp else 0
    R = tp / len(lr) if lr else 1
    f_lim = 2 * P * R / (P + R) if P + R else 0
    # tipo por compás
    vr, vp = por_compas(reales, bordes), por_compas(pred, bordes)
    pares = [(a, b) for a, b in zip(vr, vp) if a is not None and b is not None]
    acierto = np.mean([GRUPO.get(a["tipo"]) == GRUPO.get(b["tipo"]) for a, b in pares]) if pares else 0
    # repeticiones (misma parte = mismo tipo en la verdad; misma letra en la predicción)
    n = len(pares)
    tp = fp = fn = 0
    for i in range(n):
        for j in range(i + 1, n):
            mismo_r = GRUPO.get(pares[i][0]["tipo"]) == GRUPO.get(pares[j][0]["tipo"]) and pares[i][0] is not pares[j][0]
            mismo_p = pares[i][1]["letra"] == pares[j][1]["letra"] and pares[i][1] is not pares[j][1]
            tp += mismo_r and mismo_p
            fp += (not mismo_r) and mismo_p
            fn += mismo_r and not mismo_p
    f_rep = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"limites_f1": f_lim, "tipo": float(acierto), "repeticion_f1": f_rep,
            "n_real": len(reales), "n_pred": len(pred)}


def main():
    banco = Path(sys.argv[1])
    params = json.loads(sys.argv[sys.argv.index("--params") + 1]) if "--params" in sys.argv else {}
    import estructura
    filas = []
    for d in sorted(banco.glob("cancion_*")):
        sal = d / "salida"
        if not (sal / "resumen.json").exists() or not (d / "verdad.json").exists():
            continue
        if "partes" not in json.loads((d / "verdad.json").read_text()):
            continue
        det = estructura.detectar(sal, d / "mezcla.wav", params=params, guardar=False)
        r = evaluar(d, det)
        filas.append(r)
        if "--detalle" in sys.argv:
            print(f"  {d.name}: límites {r['limites_f1']:.2f}  tipo {r['tipo']:.2f}  repetición {r['repeticion_f1']:.2f}  "
                  f"({r['n_pred']} partes detectadas / {r['n_real']} reales)")
    m = {k: float(np.mean([f[k] for f in filas])) for k in ("limites_f1", "tipo", "repeticion_f1")}
    print(json.dumps({"canciones": len(filas), **{k: round(v, 3) for k, v in m.items()}}))
    return m


if __name__ == "__main__":
    main()
