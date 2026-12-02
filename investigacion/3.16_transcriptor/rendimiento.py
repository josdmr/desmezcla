#!/usr/bin/env python3
"""
3.16 · Tiempo y memoria de los tres sistemas sobre EXACTAMENTE los mismos stems. Cada medida es un proceso nuevo;
se repite --repeticiones veces con el orden de los sistemas barajado en cada vuelta (semilla fija) y se informa la
mediana y el rango. La 1.ª vuelta se marca como «fría».

Alcance de cada sistema (lo mismo que hacen linea_base.py e hibrido.py):
  basic_pitch   ia_a_midi.transcribir_melodico en cada stem
  propio        linea_base.propio: transcriptor.entradas (incluye la inferencia de Basic Pitch que usa como entrada) +
                red + decodificación + rango + monofonía
  hibrido       hibrido.rasgos_cancion (combinador.lecturas = Basic Pitch + propio, candidatas, rasgos) + validador
                congelado (predict_proba) + decidir
Stems: los no silenciosos según ia_a_midi.es_silencio y sin batería; instrumento con hibrido.cat_de, la MISMA regla
que usan linea_base.py e hibrido.py (bass_2 -> bass).

Tiempos por medida:
  total_s          desde que arranca el proceso hijo hasta que termina (incluye importar módulos)
  preparacion_s    descubrir stems y, en el híbrido, copiar los stems a una carpeta temporal
  inferencia_s     trabajo del sistema (en el híbrido: lecturas + candidatas + rasgos)
  decision_s       solo en el híbrido: validador + decidir
Memoria: máximo de memoria residente del proceso hijo (psutil si está instalado; si no, resource normalizando unidades:
KB en Linux, bytes en macOS). VRAM: este contenedor no tiene GPU; se informa «no disponible», nunca 0.
Minutos de audio: duración de la mezcla original (mezcla.wav o el .wav/.mp3 de la canción); si no hay, la del stem
procesado más largo, y se dice cuál se usó.

  python rendimiento.py --modelo validador.joblib cancion1 [...] --json rendimiento.json [--repeticiones 3]
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]

HIJO = r'''
import sys, json, time, shutil, tempfile, platform
T0 = time.time()
from pathlib import Path
sys.path.insert(0, %(raiz)r); sys.path.insert(0, %(aqui)r)
sistema, d, modelo = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
import ia_a_midi, hibrido as HB
from linea_base import propio
import joblib, numpy as np

def memoria_max_mb():
    try:
        import psutil
        p = psutil.Process(); mi = p.memory_info()
        return round(getattr(mi, "peak_wset", None) or getattr(mi, "peak_rss", None) or mi.rss, 0) / 2**20, "psutil"
    except Exception:
        pass
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return (r / 2**20 if platform.system() == "Darwin" else r / 1024), "resource"
    except Exception:
        return None, "no disponible"

t = time.time()
stems = [p for p in sorted((d / "salida" / "stems").glob("*.wav")) if not p.stem.lower().startswith("drums") and not ia_a_midi.es_silencio(p)]
med = {"stems": [p.name for p in stems]}
if sistema == "hibrido":
    tmp = tempfile.TemporaryDirectory(); raiz = Path(tmp.name)
    (raiz / "salida").mkdir(); (raiz / "salida" / "stems").mkdir()
    for p in stems: shutil.copy(p, raiz / "salida" / "stems" / p.name)
    shutil.copy(d / "verdad.json", raiz / "verdad.json")
med["preparacion_s"] = time.time() - t
try:
    t = time.time()
    if sistema == "basic_pitch":
        for p in stems: ia_a_midi.transcribir_melodico(p, HB.cat_de(p.stem), 1.0)
    elif sistema == "propio":
        for p in stems: propio(p, HB.cat_de(p.stem))
    else:
        HB.rasgos_cancion(raiz, forzar=True)
    med["inferencia_s"] = time.time() - t
    if sistema == "hibrido":
        t = time.time()
        with np.load(raiz / "salida" / "h316.npz", allow_pickle=False) as z:
            X, C, S = z["X"], z["cands"], z["stems"]
        M = joblib.load(modelo)
        p_ = M["modelo"].predict_proba(X)[:, 1] if len(X) else np.zeros(0)
        HB.decidir(C, S, p_, M["u_alta"], M["u_baja"], X)
        med["decision_s"] = time.time() - t
finally:
    if sistema == "hibrido":
        tmp.cleanup()
med["total_s"] = time.time() - T0
med["memoria_max_MB"], med["memoria_metodo"] = memoria_max_mb()
print("@@RESULTADO@@" + json.dumps(med))
'''


def minutos_audio(d: Path):
    import soundfile as sf
    cand = [d / "mezcla.wav"] + sorted(d.glob("*.wav")) + sorted(d.glob("*.mp3"))
    for f in cand:
        if f.exists():
            try:
                return sf.info(str(f)).duration / 60, f.name
            except Exception:
                continue
    durs = [(sf.info(str(p)).duration, p.name) for p in (d / "salida" / "stems").glob("*.wav") if not p.stem.lower().startswith("drums")]
    dur, nombre = max(durs)
    return dur / 60, f"stem {nombre}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("canciones", nargs="+"); ap.add_argument("--modelo", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--repeticiones", type=int, default=3); ap.add_argument("--semilla", type=int, default=316)
    a = ap.parse_args()
    codigo = HIJO % {"raiz": str(RAIZ), "aqui": str(AQUI)}
    rng = random.Random(a.semilla)
    res = {}
    for d in a.canciones:
        d = Path(d)
        mins, fuente = minutos_audio(d)
        if mins <= 0:
            raise ValueError(f"{d}: duración de audio no válida")
        crudo = {s: [] for s in ("basic_pitch", "propio", "hibrido")}
        stems_vistos = {}
        for vuelta in range(a.repeticiones):
            orden = list(crudo); rng.shuffle(orden)
            for sis in orden:
                r = subprocess.run([sys.executable, "-c", codigo, sis, str(d), a.modelo], capture_output=True, text=True)
                if r.returncode:
                    raise RuntimeError(f"{d.name}/{sis}: {r.stderr[-1500:]}")
                linea = [x for x in r.stdout.splitlines() if x.startswith("@@RESULTADO@@")][-1]
                m = json.loads(linea[len("@@RESULTADO@@"):]); m["vuelta"] = vuelta; m["fria"] = vuelta == 0
                stems_vistos.setdefault(tuple(m.pop("stems")), set()).add(sis)
                crudo[sis].append(m)
        if len(stems_vistos) != 1:
            raise ValueError(f"{d.name}: los sistemas no procesaron los mismos stems: {stems_vistos}")
        resumen = {}
        for sis, ms in crudo.items():
            fila = {}
            for c in ("total_s", "preparacion_s", "inferencia_s", "decision_s", "memoria_max_MB"):
                v = [m[c] for m in ms if m.get(c) is not None]
                if v:
                    fila[c] = {"mediana": round(statistics.median(v), 2), "min": round(min(v), 2), "max": round(max(v), 2)}
            fila["inferencia_s_por_minuto_audio"] = round(fila["inferencia_s"]["mediana"] / mins, 2)
            fila["memoria_metodo"] = ms[0]["memoria_metodo"]; fila["vram"] = "no disponible (sin GPU en este entorno)"
            fila["mediciones"] = ms
            resumen[sis] = fila
        res[d.name] = {"minutos_audio": round(mins, 3), "duracion_de": fuente, "stems": list(next(iter(stems_vistos))),
                       "repeticiones": a.repeticiones, "sistemas": resumen}
        print(d.name, {s: (v["inferencia_s"]["mediana"], v["memoria_max_MB"]["mediana"]) for s, v in resumen.items()}, flush=True)
    Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
