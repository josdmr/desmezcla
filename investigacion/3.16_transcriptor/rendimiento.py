#!/usr/bin/env python3
"""
3.16 · Tiempo y memoria de los tres sistemas sobre los mismos stems, cada uno en un proceso nuevo (memoria máxima
residente de ese proceso, medida por él mismo con ru_maxrss). Se normaliza por minuto de audio.

  basic_pitch   ia_a_midi.transcribir_melodico en cada stem
  propio        transcriptor.entradas (incluye la inferencia de Basic Pitch que usa como entrada) + red + decodificación
  hibrido       combinador.lecturas (Basic Pitch + propio) + candidatas + rasgos H316 + validador congelado

  python rendimiento.py --modelo validador.joblib cancion1 [...] --json rendimiento.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]

HIJO = r'''
import sys, json, time, shutil, tempfile
from pathlib import Path
sys.path.insert(0, %(raiz)r); sys.path.insert(0, %(aqui)r)
sistema, d, modelo = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
import ia_a_midi
stems = [p for p in sorted((d / "salida" / "stems").glob("*.wav")) if not p.stem.startswith("drums") and not ia_a_midi.es_silencio(p)]
t0 = time.time()
if sistema == "basic_pitch":
    for p in stems: ia_a_midi.transcribir_melodico(p, p.stem.split("_")[0], 1.0)
elif sistema == "propio":
    from linea_base import propio
    for p in stems: propio(p, p.stem.split("_")[0])
else:
    import hibrido as HB, joblib, numpy as np
    tmp = Path(tempfile.mkdtemp()); (tmp / "salida").mkdir()
    shutil.copytree(d / "salida" / "stems", tmp / "salida" / "stems"); shutil.copy(d / "verdad.json", tmp / "verdad.json")
    HB.rasgos_cancion(tmp, forzar=True)
    z = np.load(tmp / "salida" / "h316.npz", allow_pickle=False); M = joblib.load(modelo)
    p_ = M["modelo"].predict_proba(z["X"])[:, 1] if len(z["X"]) else np.zeros(0)
    HB.decidir(z["cands"], z["stems"], p_, M["u_alta"], M["u_baja"], z["X"]); shutil.rmtree(tmp)
import resource
print(json.dumps({"segundos": time.time() - t0, "maxrss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("canciones", nargs="+"); ap.add_argument("--modelo", required=True); ap.add_argument("--json", required=True)
    a = ap.parse_args()
    import soundfile as sf
    codigo = HIJO % {"raiz": str(RAIZ), "aqui": str(AQUI)}
    res = {}
    for d in a.canciones:
        d = Path(d)
        mins = max(sf.info(str(p)).duration for p in (d / "salida" / "stems").glob("*.wav")) / 60
        for sis in ("basic_pitch", "propio", "hibrido"):
            t0 = time.time()
            r = subprocess.run([sys.executable, "-c", codigo, sis, str(d), a.modelo], capture_output=True, text=True)
            pared = time.time() - t0
            if r.returncode:
                raise RuntimeError(r.stderr[-2000:])
            dat = json.loads(r.stdout.strip().splitlines()[-1]); interno = dat["segundos"]
            rss = dat["maxrss_kb"]                                             # memoria máxima del PROPIO proceso hijo (KB, Linux)
            res.setdefault(d.name, {})[sis] = {"segundos_proceso": round(interno, 1), "segundos_con_arranque": round(pared, 1),
                                               "segundos_por_minuto_audio": round(interno / mins, 1),
                                               "memoria_max_MB": round(rss / 1024, 0)}
            print(d.name, sis, res[d.name][sis], flush=True)
    Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
