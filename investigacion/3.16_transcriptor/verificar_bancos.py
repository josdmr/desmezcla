#!/usr/bin/env python3
"""
3.16 · Integridad de los bancos antes de la ejecución oficial. Sale con código 1 si algo falta o no cuadra.

Por canción: verdad.json legible y con notas; stems no vacíos (salvo batería); linea_base.json con una entrada por
stem; y, con --rasgos, h316.npz vigente (esquema, huellas de stems y verdad) con valores finitos y el número de columnas
del esquema. Comprueba además que ninguna partitura (semilla o uid) aparezca en dos bancos distintos.

  python verificar_bancos.py banco1 [...] [--rasgos] [--json informe.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bancos", nargs="+"); ap.add_argument("--rasgos", action="store_true"); ap.add_argument("--json")
    a = ap.parse_args()
    import hibrido as HB
    esq = HB.esquema() if a.rasgos else None
    problemas, resumen, origenes = [], {}, {}
    for b in a.bancos:
        canciones = sorted(d for d in Path(b).iterdir() if d.is_dir() and d.name.startswith("cancion_"))
        resumen[b] = {"canciones": len(canciones)}
        for d in canciones:
            try:
                v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
                n = sum(len(x) for c, x in v["verdad"].items() if c != "drums")
                if n == 0:
                    problemas.append(f"{d}: verdad sin notas")
            except Exception as e:
                problemas.append(f"{d}: verdad.json ilegible ({e})"); continue
            o = str(v.get("semilla") or v.get("uid") or d.name)
            if o in origenes and origenes[o] != b:
                problemas.append(f"{d}: la partitura {o} también está en {origenes[o]}")
            origenes[o] = b
            stems = sorted(p for p in (d / "salida" / "stems").glob("*.wav") if not p.stem.startswith("drums"))
            if not stems:
                problemas.append(f"{d}: sin stems"); continue
            for p in stems:
                info = sf.info(str(p))
                if info.frames < 2048:
                    problemas.append(f"{p}: stem vacío o demasiado corto")
            lb = d / "salida" / "linea_base.json"
            if not lb.exists():
                problemas.append(f"{d}: falta linea_base.json")
            else:
                faltan = {p.stem for p in stems} - set(json.loads(lb.read_text(encoding="utf-8")))
                if faltan:
                    problemas.append(f"{d}: linea_base.json no tiene {sorted(faltan)}")
            if a.rasgos:
                f = d / "salida" / "h316.npz"
                if not f.exists():
                    problemas.append(f"{d}: falta h316.npz")
                elif not HB.rasgos_vigentes(d, esq):
                    problemas.append(f"{d}: h316.npz obsoleto (esquema o huellas)")
                else:
                    z = np.load(f, allow_pickle=False)
                    if z["X"].shape[1] != HB.n_rasgos() or not np.all(np.isfinite(z["X"])) or len(z["X"]) != len(z["cands"]) or len(z["cands"]) != len(z["stems"]):
                        problemas.append(f"{d}: h316.npz con forma o valores no válidos")
    salida = {"bancos": resumen, "problemas": problemas, "esquema": esq}
    if a.json:
        Path(a.json).write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"bancos": resumen, "n_problemas": len(problemas), "primeros": problemas[:10]}, ensure_ascii=False, indent=1))
    sys.exit(1 if problemas else 0)


if __name__ == "__main__":
    main()
