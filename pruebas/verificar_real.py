#!/usr/bin/env python3
"""
Verifica un MIDI contra el audio cuando NO hay partitura real (canciones de verdad).

Por cada stem mide:
  - notas con sonido : % de notas del MIDI que tienen energía real en el audio del stem
  - ataques cubiertos: % de ataques claros del audio que tienen una nota del MIDI (±50 ms)
  - armonía (croma) : parecido entre la armonía del MIDI re-sintetizado y la del stem (0-1)

  python pruebas/verificar_real.py carpeta_salida [--corregido]
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
SF2 = "/usr/share/sounds/sf2/FluidR3_GM.sf2"


def croma(y, sr):
    import librosa
    return librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=512)


def verificar(salida: Path, archivo="resumen.json"):
    import librosa
    import pretty_midi
    from corrector import Evidencia

    res = json.loads((salida / archivo).read_text())
    por_stem = {}
    for p in res["pistas"]:
        por_stem.setdefault(p["stem"], []).append(p)
    filas = {}
    for st, pistas in por_stem.items():
        ruta = salida / "stems" / f"{st}.wav"
        if not ruta.exists():
            continue
        e = Evidencia(ruta)
        notas = [n for p in pistas for n in p["notas"]]
        if not notas:
            continue
        bateria = pistas[0]["bateria"]
        # 1. notas con sonido
        if bateria:
            con_sonido = np.mean([e.subida_energia(n[0]) > 3 for n in notas])
        else:
            con_sonido = np.mean([e.saliencia(n[2], n[0], n[1]) > -25 for n in notas])
        # 2. ataques cubiertos
        ataques = [t for t in e.ataques if e.subida_energia(t) > 6]
        inicios = np.array(sorted(n[0] for n in notas))
        cubiertos = np.mean([np.min(np.abs(inicios - t)) < 0.05 for t in ataques]) if ataques else 1.0
        # 3. croma
        sim = None
        if not bateria:
            pm = pretty_midi.PrettyMIDI(initial_tempo=res.get("tempo", 120))
            ins = pretty_midi.Instrument(program=pistas[0]["programa"])
            for n in notas:
                ins.notes.append(pretty_midi.Note(int(n[3]), int(n[2]), float(n[0]), float(n[1])))
            pm.instruments.append(ins)
            with tempfile.TemporaryDirectory() as tmp:
                mid, wav = Path(tmp) / "a.mid", Path(tmp) / "a.wav"
                pm.write(str(mid))
                subprocess.run(["fluidsynth", "-ni", "-r", "22050", "-F", str(wav), SF2, str(mid)],
                               check=True, capture_output=True)
                y_m, _ = librosa.load(str(wav), sr=22050)
            y_s, _ = librosa.load(str(ruta), sr=22050)
            n = min(len(y_m), len(y_s))
            cs, cm = croma(y_s[:n], 22050), croma(y_m[:n], 22050)
            energia = librosa.feature.rms(y=y_s[:n], hop_length=512)[0][:cs.shape[1]]
            activos = energia > np.percentile(energia, 60) * 0.3
            num = (cs * cm).sum(0)
            den = np.linalg.norm(cs, axis=0) * np.linalg.norm(cm, axis=0) + 1e-9
            sim = float(np.mean((num / den)[activos])) if activos.any() else None
        filas[st] = {"notas": len(notas), "con_sonido": float(con_sonido), "ataques_cubiertos": float(cubiertos),
                     "croma": sim}
    return filas


if __name__ == "__main__":
    sal = Path(sys.argv[1])
    for arch in (["resumen.json", "correccion.json"] if (sal / "correccion.json").exists() else ["resumen.json"]):
        print(f"\n== {arch} ==")
        print(f"{'stem':8} {'notas':>6} {'con sonido':>11} {'ataques':>9} {'armonía':>9}")
        for st, f in verificar(sal, arch).items():
            print(f"{st:8} {f['notas']:6} {f['con_sonido']:11.2f} {f['ataques_cubiertos']:9.2f} "
                  f"{f['croma'] if f['croma'] is not None else float('nan'):9.2f}")
