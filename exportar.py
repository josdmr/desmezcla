#!/usr/bin/env python3
"""
exportar.py - Export Center de AI MIDI Studio (Fase 2).

  - MIDI Format 1 multipista: pista 0 = mapa de tempo, compás, tonalidad y marcadores de las partes;
    una pista por instrumento con su nombre, programa y canal (batería en el canal 10).
  - MIDI Format 0: todo en una pista (para equipos/programas que solo leen tipo 0); los instrumentos
    siguen separados por canal.
  - Un MIDI por instrumento (cada uno con el mismo tempo, compás y marcadores, para que caiga en su sitio).
  - MusicXML (partitura cuantizada, con music21).
  - Detección del compás (2/4, 3/4, 4/4, 6/8) a partir de dónde caen los acentos.

Compatibilidad: archivos MIDI estándar (SMF) escritos con mido, con resolución de 960 ticks por negra,
que abren FL Studio, Ableton Live, Logic Pro, Cubase y Reaper.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PPQ = 960
NOMBRES_TON = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]


# ----------------------------------------------------------------------------- compás
def detectar_compas(ruta_audio: Path, tempo: float | None = None, bateria: Path | None = None) -> dict:
    """Compás más probable. Mide la fuerza de los ataques en cada pulso y busca el ciclo de acentos
    (cada 2, 3 o 4 pulsos) que mejor explica dónde caen los golpes fuertes. 6/8 = ciclo de 2 pulsos con
    subdivisión ternaria (corchea con puntillo)."""
    import librosa
    y, sr = librosa.load(str(bateria or ruta_audio), sr=22050, mono=True, duration=240)
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256, aggregate=np.median)
    graves = librosa.onset.onset_strength(y=y, sr=sr, hop_length=256, fmax=200, n_mels=32)
    t, pulsos = librosa.beat.beat_track(onset_envelope=env, sr=sr, hop_length=256, start_bpm=tempo or 120,
                                        units="frames", tightness=200)
    if len(pulsos) < 16:
        return {"numerador": 4, "denominador": 4, "confianza": 0.0, "candidatos": {}}
    fuerza = np.array([graves[max(0, b - 2):b + 3].max() + 0.5 * env[max(0, b - 2):b + 3].max() for b in pulsos])
    fuerza = (fuerza - fuerza.mean()) / (fuerza.std() + 1e-9)
    puntos = {}
    for m in (2, 3, 4):
        mejor = -9
        for fase in range(m):
            sel = np.arange(fase, len(fuerza), m)
            otros = np.setdiff1d(np.arange(len(fuerza)), sel)
            mejor = max(mejor, fuerza[sel].mean() - fuerza[otros].mean())
        puntos[m] = mejor
    # subdivisión: ¿los ataques entre pulsos caen en tercios (ternario) o en mitades?
    tercios = mitades = 0.0
    for a, b in zip(pulsos[:-1], pulsos[1:]):
        L = b - a
        if L < 6:
            continue
        mitades += env[a + L // 2]
        tercios += (env[a + L // 3] + env[a + 2 * L // 3]) / 2
    ternario = tercios > 1.15 * mitades
    # 4 contiene a 2: se prefiere 4 salvo que el ciclo de 2 sea claramente mejor
    bpm_pulsos = float(np.atleast_1d(t)[0])
    if puntos[3] > max(puntos[4], puntos[2]) * 1.15 and puntos[3] > 0.3:
        # si el "pulso" va muy rápido son corcheas agrupadas de 3 en 3: 6/8 (dos pulsos con puntillo)
        corcheas = bpm_pulsos > 160 or (tempo and bpm_pulsos > 1.6 * tempo)
        num, den = (6, 8) if corcheas else (3, 4)
    elif ternario and puntos[2] >= puntos[4] * 0.9:
        num, den = (6, 8)
    else:
        num, den = (4, 4)
    orden = sorted(puntos.values(), reverse=True)
    conf = float(np.clip((orden[0] - orden[1]) / (abs(orden[0]) + 1e-9), 0, 1))
    return {"numerador": num, "denominador": den, "confianza": round(conf, 2),
            "candidatos": {f"{k}": round(float(v), 3) for k, v in puntos.items()}, "ternario": bool(ternario),
            "tempo_detectado": round(float(np.atleast_1d(t)[0]), 2)}


# ----------------------------------------------------------------------------- MIDI profesional
def _canales(pistas):
    """Canal por pista: batería en el 9 (canal 10); el resto 0..15 saltando el 9."""
    libres = [c for c in range(16) if c != 9]
    res, k = [], 0
    for p in pistas:
        if p.get("bateria"):
            res.append(9)
        else:
            res.append(libres[k % len(libres)])
            k += 1
    return res


def _pista_meta(mido, tempo, compas, tonalidad, secciones, nombre, desfase=0.0):
    t = mido.MidiTrack()
    t.append(mido.MetaMessage("track_name", name=nombre[:60], time=0))
    t.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(tempo), time=0))
    num, den = compas
    t.append(mido.MetaMessage("time_signature", numerator=num, denominator=den, clocks_per_click=24,
                              notated_32nd_notes_per_beat=8, time=0))
    if tonalidad:
        t.append(mido.MetaMessage("key_signature", key=tonalidad, time=0))
    eventos = []
    for s in secciones or []:
        eventos.append((s["inicio"] + desfase, mido.MetaMessage("marker", text=str(s["nombre"])[:60], time=0)))
    _volcar(t, eventos, tempo)
    return t


def _volcar(track, eventos, tempo, bend_antes=False):
    """eventos: [(segundos, mensaje)] -> tiempos delta en ticks (tempo constante). bend_antes (versión Expresiva):
    en el mismo instante, el pitch bend va antes del note_on, así la nota ya empieza con su altura."""
    if bend_antes:
        orden = {"note_off": 0, "control_change": 1, "pitchwheel": 2}
        eventos.sort(key=lambda x: (x[0], orden.get(getattr(x[1], "type", ""), 3)))
    else:
        eventos.sort(key=lambda x: (x[0], 0 if getattr(x[1], "type", "") == "note_off" else 1))
    ultimo = 0
    for seg, msg in eventos:
        tick = int(round(max(0.0, seg) * tempo / 60 * PPQ))
        track.append(msg.copy(time=tick - ultimo))
        ultimo = tick
    track.append(__import__("mido").MetaMessage("end_of_track", time=0))


def _pista_notas(mido, p, canal, tempo, desfase=0.0):
    t = mido.MidiTrack()
    t.append(mido.MetaMessage("track_name", name=str(p.get("nombre", "Pista"))[:60], time=0))
    eventos = []
    if canal != 9:
        eventos.append((0.0, mido.Message("program_change", channel=canal, program=int(p.get("programa", 0)) % 128)))
    # MIDI no admite dos notas iguales solapadas en el mismo canal (cada DAW lo resuelve distinto):
    # cada nota termina justo antes de que vuelva a sonar la misma tecla
    siguiente = {}
    orden = sorted(range(len(p["notas"])), key=lambda k: (int(p["notas"][k][2]), float(p["notas"][k][0])))
    for a, b in zip(orden, orden[1:]):
        if int(p["notas"][a][2]) == int(p["notas"][b][2]):
            siguiente[a] = float(p["notas"][b][0])
    margen = 60 / tempo / PPQ          # un tick
    for k, n in enumerate(p["notas"]):
        s, e, alt, v = float(n[0]) + desfase, float(n[1]) + desfase, int(n[2]), int(n[3])
        if k in siguiente:
            e = min(e, siguiente[k] + desfase - margen)
        if e <= s or not 0 <= alt <= 127:
            continue
        eventos.append((s, mido.Message("note_on", channel=canal, note=alt, velocity=max(1, min(127, v)))))
        eventos.append((e, mido.Message("note_off", channel=canal, note=alt, velocity=0)))
    if p.get("expresion") and canal != 9:
        # versión Expresiva (expresion.py): curva medida ya convertida a bends para su rango. Si no es ±2 se declara
        # con el RPN 0 (CC101=0, CC100=0, CC6=semitonos, CC38=0) y se cierra (127/127) en el instante 0.
        rango = int(p.get("rango_bend") or 2)
        if rango != 2:
            eventos[1:1] = [(0.0, mido.Message("control_change", channel=canal, control=cc, value=val))
                            for cc, val in ((101, 0), (100, 0), (6, rango), (38, 0), (101, 127), (100, 127))]
        for tb, valor in p.get("bends") or []:
            eventos.append((float(tb) + desfase, mido.Message("pitchwheel", channel=canal, pitch=int(np.clip(valor, -8192, 8191)))))
        _volcar(t, eventos, tempo, bend_antes=True)
        return t
    import articulacion
    es_voz = p.get("papel") == "voz" or str(p.get("stem", "")).startswith("vocals")
    arts = articulacion.vigentes(p.get("articulaciones") or [], p["notas"]) if p.get("articulaciones") and not es_voz else []
    if not arts:      # la voz (o una pista sin articulaciones) conserva sus pitch bends tal cual
        for tb, valor in p.get("bends") or []:
            eventos.append((float(tb) + desfase, mido.Message("pitchwheel", channel=canal, pitch=int(np.clip(valor, -8192, 8191)))))
    if arts and canal != 9:
        # glide y vibrato como pitch bend (articulacion.py). Si hace falta más de ±2 semitonos se declara el rango con
        # el RPN 0 estándar (CC101=0, CC100=0, CC6=semitonos) y se cierra el RPN (127/127), antes de cualquier nota.
        rango = articulacion.rango_bend(arts)
        if rango != 2:
            rpn = [(0.0, mido.Message("control_change", channel=canal, control=cc, value=val))
                   for cc, val in ((101, 0), (100, 0), (6, rango), (38, 0), (101, 127), (100, 127))]
            eventos[1 if canal != 9 else 0:1 if canal != 9 else 0] = rpn
        for tb, valor in articulacion.bends(arts, rango):
            eventos.append((float(tb) + desfase, mido.Message("pitchwheel", channel=canal, pitch=valor)))
    _volcar(t, eventos, tempo)
    return t


def tonalidad_mido(ton: dict | None) -> str | None:
    if not ton or "tonica" not in ton:
        return None
    n = NOMBRES_TON[int(ton["tonica"]) % 12]
    return n + ("m" if ton.get("modo") == "menor" else "")


def escribir(pistas: list, tempo: float, ruta: Path, formato: int = 1, compas=(4, 4), tonalidad: dict | None = None,
             secciones: list | None = None, nombre: str = "AI MIDI Studio", desfase: float = 0.0) -> Path:
    """MIDI estándar Format 0 o 1 con tempo, compás, tonalidad, marcadores y nombres de pista."""
    import mido
    tempo = float(tempo)
    canales = _canales(pistas)
    meta = _pista_meta(mido, tempo, tuple(compas), tonalidad_mido(tonalidad), secciones, nombre, desfase)
    pistas_midi = [_pista_notas(mido, p, c, tempo, desfase) for p, c in zip(pistas, canales)]
    if formato == 0:
        mid = mido.MidiFile(type=0, ticks_per_beat=PPQ)
        una = mido.merge_tracks([meta] + pistas_midi)
        mid.tracks.append(una)
    else:
        mid = mido.MidiFile(type=1, ticks_per_beat=PPQ)
        mid.tracks.append(meta)
        mid.tracks.extend(pistas_midi)
    Path(ruta).parent.mkdir(parents=True, exist_ok=True)
    mid.save(str(ruta))
    return Path(ruta)


def verificar(ruta: Path) -> dict:
    """Relee el MIDI y resume lo que contiene (para pruebas y para el informe del export)."""
    import mido
    m = mido.MidiFile(str(ruta))
    info = {"formato": m.type, "ppq": m.ticks_per_beat, "pistas": len(m.tracks), "nombres": [], "notas": 0,
            "tempo": None, "compas": None, "tonalidad": None, "marcadores": [], "canales": set()}
    for tr in m.tracks:
        for msg in tr:
            if msg.type == "track_name":
                info["nombres"].append(msg.name)
            elif msg.type == "set_tempo" and info["tempo"] is None:
                info["tempo"] = round(mido.tempo2bpm(msg.tempo), 3)
            elif msg.type == "time_signature":
                info["compas"] = f"{msg.numerator}/{msg.denominator}"
            elif msg.type == "key_signature":
                info["tonalidad"] = msg.key
            elif msg.type == "marker":
                info["marcadores"].append(msg.text)
            elif msg.type == "note_on" and msg.velocity > 0:
                info["notas"] += 1
                info["canales"].add(msg.channel)
    info["canales"] = sorted(info["canales"])
    info["duracion"] = round(m.length, 2)
    return info


# ----------------------------------------------------------------------------- MusicXML
def musicxml(midi_ruta: Path, ruta: Path, titulo: str = "", compas=(4, 4)) -> Path:
    """Partitura MusicXML a partir del MIDI Format 1 (cuantizada a semicorcheas/tresillos)."""
    from music21 import converter, metadata, meter
    sc = converter.parse(str(midi_ruta), quantizePost=True, quarterLengthDivisors=(4, 3))
    sc.metadata = metadata.Metadata()
    sc.metadata.title = titulo or "AI MIDI Studio"
    for parte in sc.parts:
        primeros = parte.recurse().getElementsByClass(meter.TimeSignature)
        if not primeros:
            parte.insert(0, meter.TimeSignature(f"{compas[0]}/{compas[1]}"))
    sc.write("musicxml", fp=str(ruta))
    return Path(ruta)


# ----------------------------------------------------------------------------- utilidades del proyecto
def compas_proyecto(sal: Path, audio: Path | None, tempo: float) -> dict:
    """Compás del proyecto: el guardado (detectado o elegido a mano) o se detecta y se guarda."""
    cj = sal / "compas.json"
    if cj.exists():
        return json.loads(cj.read_text())
    bat = sal / "stems" / "drums.wav"
    r = detectar_compas(audio, tempo, bat if bat.exists() else None) if audio else {"numerador": 4, "denominador": 4, "confianza": 0}
    r["origen"] = "detectado"
    cj.write_text(json.dumps(r))
    return r


def pulsos_por_compas(compas) -> float:
    """En negras: 4/4 -> 4, 3/4 -> 3, 6/8 -> 3 (seis corcheas), 2/4 -> 2."""
    num, den = compas
    return num * 4 / den


def desfase_compas(secciones: list, tempo: float, compas=(4, 4)) -> float:
    """Silencio a añadir al principio para que las partes empiecen en el tiempo 1 de un compás del DAW
    (las canciones con anacrusa empiezan a mitad de compás)."""
    if len(secciones) < 2:
        return 0.0
    dur = pulsos_por_compas(compas) * 60 / float(tempo)
    fases = np.array([(x["inicio"] / dur) % 1 for x in secciones[1:]])
    fase = float(np.angle(np.mean(np.exp(2j * np.pi * fases))) / (2 * np.pi)) % 1
    return round((1 - fase) * dur, 4) if 0.06 < fase < 0.94 else 0.0

def datos_proyecto(sal: Path, version: str = "corregido"):
    """(pistas, tempo, tonalidad, secciones, compás) de un proyecto."""
    archivo = {"editado": "edicion.json", "corregido": "correccion.json", "original": "resumen.json",
               "autocorregido": "autocorregido.json", "sonido": "sonido.json", "expresion": "expresion.json"}.get(version, "correccion.json")
    if not (sal / archivo).exists():
        archivo = "correccion.json" if (sal / "correccion.json").exists() else "resumen.json"
    datos = json.loads((sal / archivo).read_text())
    res = json.loads((sal / "resumen.json").read_text())
    tempo = float(res["tempo"])
    secciones, compas = [], (4, 4)
    if (sal / "secciones.json").exists():
        sj = json.loads((sal / "secciones.json").read_text())
        secciones = sj.get("secciones", [])
        if sj.get("tempo") and abs(sj["tempo"] - tempo) / tempo < 0.03:
            tempo = round(float(sj["tempo"]), 2)
    cj = sal / "compas.json"
    if cj.exists():
        c = json.loads(cj.read_text())
        compas = (int(c["numerador"]), int(c["denominador"]))
    ton = None
    if (sal / "correccion.json").exists():
        ton = json.loads((sal / "correccion.json").read_text()).get("tonalidad")
    # pitch bends (deslizamientos de la voz) del MIDI corregido, por nombre de pista
    m = next((sal / "corregido").glob("*.mid"), None) if (sal / "corregido").is_dir() else None
    if m is not None and archivo != "resumen.json":
        try:
            import pretty_midi
            bends = {ins.name: [(b.time, b.pitch) for b in ins.pitch_bends] for ins in pretty_midi.PrettyMIDI(str(m)).instruments}
            datos["pistas"] = [p if p.get("expresion") else {**p, "bends": bends.get(p["nombre"], [])} for p in datos["pistas"]]
        except Exception:
            pass
    return datos["pistas"], tempo, ton, secciones, compas, archivo
