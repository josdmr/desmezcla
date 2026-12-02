#!/usr/bin/env python3
"""
3.16 · Versiones procesadas de una muestra del banco piloto. El original se conserva y las etiquetas no cambian:
ningún procesado mueve, añade ni quita notas.

  reverb      sala (pedalboard.Reverb, 30 % húmedo)
  compresion  moderada (umbral -20 dB, 4:1)
  mp3         ida y vuelta a 128 kbps (ffmpeg)
  mezcla      un clip de Vital + un clip de FluidSynth a niveles distintos (-3 dB y -9 dB, o al revés); las etiquetas
              son la unión de las dos, cada nota con su fuente
  demucs      la mezcla separada con el mismo Demucs que la app (htdemucs_6s); se guardan los 6 stems

  python procesar_piloto.py --vital /ruta/piloto_vital --fs /ruta/piloto_fs --salida /ruta/piloto_proc --n 12
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100


def leer(ruta):
    y, sr = sf.read(str(ruta), always_2d=True, dtype="float32")
    assert sr == SR
    return y


def reverb(y):
    from pedalboard import Pedalboard, Reverb
    return Pedalboard([Reverb(room_size=0.5, wet_level=0.3, dry_level=0.8)])(y.T, SR).T


def compresion(y):
    from pedalboard import Pedalboard, Compressor, Gain
    return Pedalboard([Compressor(threshold_db=-20, ratio=4, attack_ms=10, release_ms=120), Gain(6)])(y.T, SR).T


def mp3(y):
    with tempfile.TemporaryDirectory() as d:
        w, m = Path(d) / "a.wav", Path(d) / "a.mp3"
        sf.write(str(w), y, SR)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(w), "-b:a", "128k", str(m)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(m), "-ar", str(SR), "-ac", "2", str(w)], check=True)
        z = leer(w)
    # el códec añade retardo al principio: se mide por correlación y se quita, para que las etiquetas sigan alineadas
    a, b = y.mean(1), z.mean(1)
    n = min(len(a), len(b), SR * 3)
    corr = np.correlate(b[:n + 4096], a[:n], mode="valid")
    d = int(np.argmax(corr))
    z = z[d:]
    z = np.pad(z, ((0, max(0, len(y) - len(z))), (0, 0)))[:len(y)]
    return z, d


def guardar(y, ruta: Path):
    y = y / max(1.0, float(np.abs(y).max()) / 0.99)
    sf.write(str(ruta), y.astype(np.float32), SR, subtype="PCM_24")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vital", type=Path, required=True); ap.add_argument("--fs", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True); ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--semilla", type=int, default=31600); ap.add_argument("--sin-demucs", action="store_true")
    a = ap.parse_args()
    rng = np.random.default_rng(a.semilla)
    for sub in ("audio", "etiquetas"):
        (a.salida / sub).mkdir(parents=True, exist_ok=True)
    def muestra(banco):
        et = sorted((banco / "etiquetas").glob("*.json"))
        return [et[i] for i in rng.choice(len(et), size=min(a.n, len(et)), replace=False)]
    registro = []
    for banco in (a.vital, a.fs):
        for f in muestra(banco):
            et = json.loads(f.read_text()); y = leer(banco / "audio" / f"{et['clip']}.wav")
            for nombre, fn in (("reverb", reverb), ("compresion", compresion), ("mp3", None)):
                if nombre == "mp3":
                    z, d = mp3(y); extra = {"retardo_codec_muestras_quitado": d}
                else:
                    z = fn(y); extra = {}
                clip = f"{et['clip']}__{nombre}"
                guardar(z, a.salida / "audio" / f"{clip}.wav")
                e2 = dict(et, clip=clip, procesado=nombre, original=et["clip"], **extra)
                (a.salida / "etiquetas" / f"{clip}.json").write_text(json.dumps(e2, ensure_ascii=False, indent=1))
                registro.append({"clip": clip, "original": et["clip"], "procesado": nombre})
    # mezclas Vital + FluidSynth
    mezclas = []
    for fv, ff in zip(muestra(a.vital), muestra(a.fs)):
        ev, ef = json.loads(fv.read_text()), json.loads(ff.read_text())
        yv, yf = leer(a.vital / "audio" / f"{ev['clip']}.wav"), leer(a.fs / "audio" / f"{ef['clip']}.wav")
        n = max(len(yv), len(yf)); yv = np.pad(yv, ((0, n - len(yv)), (0, 0))); yf = np.pad(yf, ((0, n - len(yf)), (0, 0)))
        gv, gf = (10 ** (-3 / 20), 10 ** (-9 / 20)) if rng.random() < 0.5 else (10 ** (-9 / 20), 10 ** (-3 / 20))
        def norm(x): return x / (float(np.abs(x).max()) + 1e-9)
        z = gv * norm(yv) + gf * norm(yf)
        clip = f"MEZCLA__{ev['clip']}__{ef['clip']}"
        guardar(z, a.salida / "audio" / f"{clip}.wav")
        notas = [dict(x, fuente_clip="vital", ganancia_db=round(20 * np.log10(gv), 1)) for x in ev["notas"]] + \
                [dict(x, fuente_clip="fluidsynth", ganancia_db=round(20 * np.log10(gf), 1)) for x in ef["notas"]]
        e2 = {"clip": clip, "escenario": f"{ev['escenario']}+{ef['escenario']}", "familia": f"{ev['familia']}+{ef['familia']}",
              "preset": f"{ev['preset']} + {ef['preset']}", "procedencia": {"vital": ev["procedencia"], "fluidsynth": ef["procedencia"]},
              "preset_capas": {"ataque_s": max(ev["preset_capas"].get("ataque_s", 0), 0.0)}, "notas": notas, "procesado": "mezcla"}
        (a.salida / "etiquetas" / f"{clip}.json").write_text(json.dumps(e2, ensure_ascii=False, indent=1))
        registro.append({"clip": clip, "procesado": "mezcla"}); mezclas.append(clip)
    if not a.sin_demucs:
        dest = a.salida / "demucs"; dest.mkdir(exist_ok=True)
        subprocess.run(["python3", "-m", "demucs", "-n", "htdemucs_6s", "-o", str(dest)] +
                       [str(a.salida / "audio" / f"{c}.wav") for c in mezclas], check=True)
    (a.salida / "registro.json").write_text(json.dumps(registro, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
