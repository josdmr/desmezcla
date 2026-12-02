#!/usr/bin/env python3
"""Mide la corrección (sin volver a transcribir) con distintas configuraciones sobre un banco.

  python pruebas/medir.py banco '{"intensidad":"prudente"}' '{"intensidad":"agresiva"}'
"""
import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "pruebas"))
from evaluar import evaluar_cancion  # noqa: E402
import corrector  # noqa: E402

CATS = ["bass", "piano", "guitar", "vocals", "other", "drums", "TOTAL"]


def medir(banco: Path, op: dict | None):
    acc = {c: [] for c in CATS}
    for d in sorted(banco.glob("cancion_*")):
        if not (d / "salida" / "resumen.json").exists():
            continue
        if op is None:
            r = evaluar_cancion(d, "resumen.json")
        else:
            corrector.corregir(d / "salida", op, audio_mezcla=d / "mezcla.wav", silencioso=True)
            r = evaluar_cancion(d, "correccion.json")
        for c in CATS:
            if c in r:
                acc[c].append(r[c][2])
    return {c: (round(float(np.mean(v)), 3) if v else None) for c, v in acc.items()}


if __name__ == "__main__":
    banco = Path(sys.argv[1])
    print(f"{'config':32}" + "".join(f"{c:>8}" for c in CATS))
    for arg in ["null"] + sys.argv[2:]:
        op = json.loads(arg)
        m = medir(banco, op)
        print(f"{('sin corregir' if op is None else arg)[:32]:32}" + "".join(f"{m[c] if m[c] is not None else '-':>8}" for c in CATS), flush=True)
