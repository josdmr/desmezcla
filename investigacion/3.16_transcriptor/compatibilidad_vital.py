#!/usr/bin/env python3
"""
3.16 · Compatibilidad de los .vital que exporta el Synth Designer (synth/vital.py), probada con el Vital de código
abierto compilado sin interfaz (--render-events). NO prueba el Vital comercial: eso requiere abrirlos en Vital real.

Para cada caso: exporta, intenta cargar y renderizar Do3, Do4 y Do5, y mide si suena y a qué altura (CQT).
Casos:
  exportar            sintetizador de referencia -> Vital (lo que usa el Synth Designer)
  exportar_sample     preset con la grabación original en el oscilador Sample
  exportar+sample     el primero con un bloque settings.sample vacío añadido (posible corrección; NO aplicada a producción)
Además compara las claves de settings con las de los presets reales de vital_sounds.

  python compatibilidad_vital.py --vital /ruta/vital --presets /ruta/vital_sounds --salida /ruta/compat
"""
from __future__ import annotations

import argparse
import base64
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE))


def render(vital, preset: Path, salida: Path):
    ev = salida.with_suffix(".txt")
    ev.write_text("0.2 1 48 100\n1.0 0 48 0\n1.4 1 60 100\n2.2 0 60 0\n2.6 1 72 100\n3.4 0 72 0\n")
    r = subprocess.run([vital, "--render-events", str(preset), str(ev), str(salida), "44100", "4.2"], capture_output=True, text=True)
    return r.returncode, (r.stderr or r.stdout).strip()


def alturas(wav: Path):
    import librosa
    y, sr = librosa.load(str(wav), sr=22050, mono=True)
    if np.abs(y).max() < 1e-4:
        return None, float(np.abs(y).max())
    C = np.abs(librosa.cqt(y, sr=sr, hop_length=256, fmin=librosa.midi_to_hz(24), n_bins=84))
    res = []
    for a in (0.5, 1.7, 2.9):
        f = int(a * sr / 256)
        res.append(int(24 + np.argmax(C[:, f:f + 8].mean(1))))
    return res, float(np.abs(y).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vital", required=True); ap.add_argument("--presets", type=Path, required=True)
    ap.add_argument("--salida", type=Path, required=True)
    a = ap.parse_args(); a.salida.mkdir(parents=True, exist_ok=True)
    from synth import vital as V
    from synth.motor import Parametros
    casos = {}
    d, _ = V.exportar(Parametros(), "Referencia", "AI MIDI Studio"); casos["exportar"] = d
    sr = 44100; t = np.arange(int(sr * 1.0)) / sr
    tono = (0.6 * np.sin(2 * np.pi * 261.63 * t) * np.exp(-t * 2)).astype(np.float32)   # Do4 de prueba
    d2, _ = V.exportar_sample(tono, sr, 60, nombre="Sample de prueba"); casos["exportar_sample"] = d2
    d3 = json.loads(json.dumps(d))
    z = np.zeros(4410, np.int16)
    d3["settings"]["sample"] = {"name": "vacio", "length": len(z), "sample_rate": 44100, "samples": base64.b64encode(z.tobytes()).decode()}
    casos["exportar+sample"] = d3
    reales = sorted(a.presets.rglob("*.vital"))
    claves_reales = set.intersection(*[set(json.loads(p.read_text())["settings"]) for p in reales])
    informe = {"vital": "código abierto github.com/mtytel/vital 636ca0e, sin interfaz", "casos": {}}
    for nombre, datos in list(casos.items()) + [(f"real:{reales[0].name}", json.loads(reales[0].read_text()))]:
        p = a.salida / f"{nombre.replace(':', '_').replace(' ', '_')}.vital"
        p.write_text(json.dumps(datos))
        rc, msg = render(a.vital, p, p.with_suffix(".wav"))
        alt, pico = alturas(p.with_suffix(".wav")) if rc == 0 else (None, None)
        faltan = sorted(claves_reales - set(datos["settings"]))
        informe["casos"][nombre] = {"carga": rc == 0, "mensaje": msg[:200], "alturas_detectadas_Do3_Do4_Do5": alt, "pico": pico,
                                    "tiene_sample": "sample" in datos["settings"], "version": datos.get("synth_version"),
                                    "claves_que_tienen_todos_los_presets_reales_y_faltan": faltan[:40], "n_faltan": len(faltan)}
        print(nombre, "carga" if rc == 0 else f"NO CARGA ({msg[:90]})", "alturas", alt, "faltan", len(faltan), flush=True)
    (a.salida / "compatibilidad.json").write_text(json.dumps(informe, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
