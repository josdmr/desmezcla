#!/usr/bin/env python3
"""
Mide la exactitud de Desmezcla contra el banco de pruebas (partitura real conocida).

  python pruebas/evaluar.py carpeta_banco [--rehacer] [--solo-transcribir]

Métrica: F1 de notas (inicio ±50 ms y misma altura), la estándar de mir_eval.
  - por categoría de stem (bajo, piano, guitarra, voz, otros)
  - TOTAL melódico: todas las notas juntas sin importar en qué stem acabaron
  - batería: inicio ±50 ms y misma pieza (bombo, caja, hi-hat, platos, toms)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

GRUPO_BATERIA = {35: "bombo", 36: "bombo", 37: "caja", 38: "caja", 40: "caja", 39: "caja",
                 42: "hihat", 44: "hihat", 46: "hihat", 49: "plato", 51: "plato", 52: "plato",
                 55: "plato", 57: "plato", 59: "plato", 41: "tom", 43: "tom", 45: "tom", 47: "tom", 48: "tom", 50: "tom"}


def f1_notas(est, ref, tol=0.05):
    import mir_eval
    if not ref and not est:
        return 1.0, 1.0, 1.0
    if not est or not ref:
        return 0.0, 0.0, 0.0
    ref = [[max(0.0, n[0]), n[1], n[2]] for n in ref]
    est = [[max(0.0, n[0]), n[1], n[2]] for n in est]
    ri = np.array([[n[0], max(n[1], n[0] + 0.01)] for n in ref])
    rp = np.array([440 * 2 ** ((n[2] - 69) / 12) for n in ref])
    ei = np.array([[n[0], max(n[1], n[0] + 0.01)] for n in est])
    ep = np.array([440 * 2 ** ((n[2] - 69) / 12) for n in est])
    p, r, f, _ = mir_eval.transcription.precision_recall_f1_overlap(ri, rp, ei, ep, onset_tolerance=tol,
                                                                    offset_ratio=None)
    return p, r, f


def f1_bateria(est, ref, tol=0.05):
    tp = 0
    usados = set()
    for s, _, p in est:
        g = GRUPO_BATERIA.get(p, "otro")
        mejor = None
        for j, (rs, _, rp) in enumerate(ref):
            if j in usados or GRUPO_BATERIA.get(rp, "otro") != g:
                continue
            if abs(rs - s) <= tol and (mejor is None or abs(rs - s) < abs(ref[mejor][0] - s)):
                mejor = j
        if mejor is not None:
            usados.add(mejor)
            tp += 1
    p = tp / len(est) if est else 0
    r = tp / len(ref) if ref else 0
    return p, r, (2 * p * r / (p + r) if p + r else 0)


def notas_de(pistas, cat):
    return [n[:3] for p in pistas if p["stem"] == cat for n in p["notas"]]


def evaluar_cancion(d: Path, archivo: str) -> dict:
    verdad = json.loads((d / "verdad.json").read_text())["verdad"]
    res = json.loads((d / "salida" / archivo).read_text())
    pistas = res["pistas"]
    out = {}
    for cat in ("bass", "piano", "guitar", "vocals", "other"):
        if cat in verdad:
            out[cat] = f1_notas(notas_de(pistas, cat), verdad[cat])
    mel_ref = [n for c, v in verdad.items() if c != "drums" for n in v]
    mel_est = [n[:3] for p in pistas if not p["bateria"] for n in p["notas"]]
    out["TOTAL"] = f1_notas(mel_est, mel_ref)
    if "drums" in verdad:
        out["drums"] = f1_bateria([n[:3] for p in pistas if p["bateria"] for n in p["notas"]], verdad["drums"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("banco", type=Path)
    ap.add_argument("--rehacer", action="store_true", help="vuelve a transcribir (reutiliza los stems de Demucs)")
    ap.add_argument("--sin-correccion", action="store_true", help="solo transcribir (para generar datos de entrenamiento)")
    ap.add_argument("--sensibilidad", type=float, default=None)
    ap.add_argument("--canciones", default="", help="índices separados por comas")
    a = ap.parse_args()
    dirs = sorted(p for p in a.banco.iterdir() if p.is_dir() and (p / "verdad.json").exists())
    if a.canciones:
        quiero = {f"cancion_{int(x):02d}" for x in a.canciones.split(",")}
        dirs = [d for d in dirs if d.name in quiero]

    from ia_a_midi import convertir
    filas = {"original": {}, "corregido": {}}
    for d in dirs:
        sal = d / "salida"
        if a.rehacer or not (sal / "resumen.json").exists():
            stems = d / "stems_demucs"
            extra = {"sensibilidad": a.sensibilidad} if a.sensibilidad else {}
            convertir(d / "mezcla.wav", sal, stems_existentes=stems if stems.exists() else None,
                      corregir_ia=not a.sin_correccion, **extra)
            if not stems.exists() and (sal / "stems").exists():
                import shutil
                shutil.copytree(sal / "stems", stems)
        for tipo, arch in (("original", "resumen.json"), ("corregido", "correccion.json")):
            if (sal / arch).exists():
                filas[tipo][d.name] = evaluar_cancion(d, arch)

    cats = ["bass", "piano", "guitar", "vocals", "other", "drums", "TOTAL"]
    print(f"\n{'':10}" + "".join(f"{c:>10}" for c in cats))
    medias = {}
    for tipo in ("original", "corregido"):
        acum = {c: [] for c in cats}
        for nombre, r in filas[tipo].items():
            for c in cats:
                if c in r:
                    acum[c].append(r[c][2])
        medias[tipo] = {c: (float(np.mean(v)) if v else None) for c, v in acum.items()}
        print(f"{tipo:10}" + "".join(f"{medias[tipo][c]:10.3f}" if medias[tipo][c] is not None else f"{'-':>10}" for c in cats))
    if "--detalle" in sys.argv or True:
        print("\nPor canción (F1 TOTAL melódico / batería), corregido:")
        for n, r in filas["corregido"].items():
            print(f"  {n}: total {r['TOTAL'][2]:.3f}  P {r['TOTAL'][0]:.2f} R {r['TOTAL'][1]:.2f}  batería {r.get('drums', (0, 0, 0))[2]:.3f}")
    (a.banco / "resultados.json").write_text(json.dumps({"medias": medias, "filas": filas}, indent=1))


if __name__ == "__main__":
    main()
