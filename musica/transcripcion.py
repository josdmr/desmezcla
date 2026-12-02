"""
musica/transcripcion.py - Audio sin MIDI -> Pieza estimada, con CONFIANZA por nota y global.

Dos modos (ninguna transcripción automática es perfecta; la confianza lo dice):
  "instrumento": un solo instrumento o un render de un VST. Basic Pitch directo (rápido). Confianza de cada nota =
                 activación media del modelo en esa nota (note_events de Basic Pitch, 0..1).
  "cancion":     una mezcla completa. Usa la cadena completa de la app (Demucs + transcripción + corrector), que
                 da una confianza por nota cuando el modelo de notas está disponible.
La rejilla de pulsos sale de librosa.beat (y su fiabilidad se informa aparte).
"""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from .pieza import Pieza, Pista, rol_de, rejilla_constante


def pulsos_audio(ruta: Path) -> tuple[np.ndarray, float, float]:
    """Pulsos (s), tempo y una medida de regularidad (1 = rejilla perfectamente regular)."""
    import librosa
    y, sr = librosa.load(str(ruta), sr=22050, mono=True)
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    t = librosa.frames_to_time(frames, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    if len(t) < 4:
        dur = len(y) / sr
        return rejilla_constante(tempo or 120.0, int(dur * (tempo or 120) / 60) + 2), tempo or 120.0, 0.0
    d = np.diff(t)
    regular = float(np.clip(1 - np.std(d) / max(np.mean(d), 1e-6) * 4, 0, 1))
    # extender la rejilla a todo el audio
    dur = len(y) / sr
    paso = float(np.median(d))
    antes = np.arange(t[0] - paso, -paso, -paso)[::-1]
    despues = np.arange(t[-1] + paso, dur + 2 * paso, paso)
    return np.concatenate([antes, t, despues]), tempo, regular


def transcribir_instrumento(ruta: Path, nombre: str = "Audio", rango=(21, 108)) -> tuple[Pieza, dict]:
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model, predict
    import librosa
    import ia_a_midi
    m = ia_a_midi._MODELOS.get("basic_pitch")
    if m is None:
        mp = Path(ICASSP_2022_MODEL_PATH)
        onnx = mp.with_suffix(".onnx")
        m = ia_a_midi._MODELOS["basic_pitch"] = Model(str(onnx if onnx.exists() else mp))
    _, _, eventos = predict(str(ruta), m, onset_threshold=0.5, frame_threshold=0.3, minimum_note_length=58,
                            minimum_frequency=float(librosa.midi_to_hz(rango[0])),
                            maximum_frequency=float(librosa.midi_to_hz(rango[1])), multiple_pitch_bends=False,
                            melodia_trick=True)
    notas, conf = [], []
    for ev in sorted(eventos, key=lambda e: e[0]):
        s, e, p, amp = float(ev[0]), float(ev[1]), int(ev[2]), float(ev[3])
        if e > s:
            notas.append([round(s, 4), round(e, 4), p, int(np.clip(round(amp * 127), 1, 127))])
            conf.append(round(amp, 3))
    pulsos, tempo, regular = pulsos_audio(ruta)
    pista = Pista(nombre, notas, 0, False, rol_de(nombre, notas))
    pz = Pieza([pista], pulsos, 4, 0, nombre, str(ruta))
    info = {"modo": "instrumento", "metodo": "Basic Pitch", "notas": len(notas), "tempo": round(tempo, 2),
            "regularidad_pulso": round(regular, 3), "confianza_notas": conf,
            "confianza": round(float(np.mean(conf)) if conf else 0.0, 3),
            "aviso": "Transcripción automática: revisa las notas con poca confianza."}
    pz.anotaciones["confianza_notas"] = {nombre: conf}
    return pz, info


def transcribir_cancion(ruta: Path, nombre: str = "Canción", progreso=None) -> tuple[Pieza, dict]:
    """Cadena completa de la app (separación + transcripción + corrector)."""
    import ia_a_midi
    with tempfile.TemporaryDirectory() as tmp:
        sal = Path(tmp) / "salida"
        ia_a_midi.convertir(Path(ruta), sal, progreso=progreso)
        f = sal / "correccion.json" if (sal / "correccion.json").exists() else sal / "resumen.json"
        d = json.loads(f.read_text())
        res = json.loads((sal / "resumen.json").read_text())
    pistas, confs = [], {}
    for p in d["pistas"]:
        if not p["notas"]:
            continue
        ns = [[float(n[0]), float(n[1]), int(n[2]), int(n[3])] for n in p["notas"]]
        pistas.append(Pista(p["nombre"], ns, int(p.get("programa", 0)), bool(p.get("bateria")),
                            rol_de(p["nombre"], ns, int(p.get("programa", 0)), bool(p.get("bateria")))))
        c = [x for x in (p.get("confianza") or []) if x is not None]
        if c:
            confs[p["nombre"]] = c
    pulsos, tempo, regular = pulsos_audio(ruta)
    pz = Pieza(pistas, pulsos, 4, 0, nombre, str(ruta))
    pz.anotaciones["confianza_notas"] = confs
    todas = [x for v in confs.values() for x in v]
    info = {"modo": "cancion", "metodo": "Demucs + Basic Pitch + corrector", "notas": sum(len(p.notas) for p in pistas),
            "tempo": round(float(res.get("tempo", tempo)), 2), "regularidad_pulso": round(regular, 3),
            "confianza": round(float(np.mean(todas)), 3) if todas else None,
            "aviso": "Transcripción automática de una mezcla: los errores son más probables que con un instrumento solo."}
    return pz, info
