"""
synth/analisis.py - Audio Analyzer y Synth Recognition.

Mide del audio (todo con número y unidad, nada inventado):
  f0 y su estabilidad (pYIN), armónicos relativos al fundamental, centroide/rolloff/planitud espectral,
  envolvente de amplitud (ataque, decay, sustain, release estimados), transitorios, vibrato y trémolo
  (frecuencia y profundidad de la modulación), ancho estéreo (correlación L/R y energía lateral),
  ruido (planitud) y evolución temporal del brillo (barrido de filtro).

La categoría (Lead, Pluck, Pad, Bass, Sub Bass, Supersaw, Arpeggio, Synth Chord, Atmosphere, FX,
Riddim Bass, Future Bass Lead) se decide con reglas explícitas sobre esas medidas y se devuelve con
su puntuación: es una ESTIMACIÓN, no una etiqueta confirmada.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 44100


def cargar(ruta: Path, sr: int = SR, max_s: float = 30.0) -> np.ndarray:
    """Audio estéreo (2, n)."""
    import librosa
    y, _ = librosa.load(str(ruta), sr=sr, mono=False, duration=max_s)
    if y.ndim == 1:
        y = np.stack([y, y])
    return y.astype(np.float32)


def _envolvente(m: np.ndarray, sr: int, hop: int = 256):
    import librosa
    rms = librosa.feature.rms(y=m, frame_length=1024, hop_length=hop)[0]
    return rms, hop / sr


def _adsr(rms: np.ndarray, dt: float) -> dict:
    """Estima A, D, S, R de la envolvente de UNA nota (la más fuerte)."""
    if rms.max() <= 0:
        return {"attack": 0.01, "decay": 0.2, "sustain": 0.5, "release": 0.2}
    db = 20 * np.log10(rms / rms.max() + 1e-9)
    pico = int(np.argmax(rms))
    # ataque = tiempo del 10 % al 90 % del pico (medida estándar, robusta a la ondulación del RMS),
    # escalado a 0-100 % suponiendo subida lineal; se busca el inicio de la nota que contiene el pico
    nivel = rms / rms.max()
    ini = pico
    while ini > 0 and nivel[ini - 1] > 0.02:
        ini -= 1
    tramo = nivel[ini:pico + 1]
    k10 = int(np.argmax(tramo >= 0.1))
    k90 = int(np.argmax(tramo >= 0.9))
    attack = float(max(0.001, (k90 - k10) * dt / 0.8))
    activo = np.where(db > -40)[0]
    fin = activo[-1] if activo.size else len(db) - 1
    cuerpo = db[pico:fin + 1]
    if cuerpo.size > 4:
        tramo = cuerpo[int(len(cuerpo) * 0.4):int(len(cuerpo) * 0.75)]
        sus_db = float(np.median(tramo)) if tramo.size else -40
    else:
        sus_db = -40
    sustain = float(np.clip(10 ** (sus_db / 20), 0, 1))
    obj = 10 * np.log10(0.37 + 0.63 * sustain ** 2 + 1e-9)    # 63 % del camino hacia el sustain
    k = np.where(cuerpo <= obj)[0]
    decay = float(np.clip((k[0] if k.size else len(cuerpo)) * dt * 4, 0.01, 4))
    # release: caída final desde el último tramo estable
    cola = db[max(pico, fin - int(1.5 / dt)):fin + 1]
    caida = np.where(cola < cola[0] - 20)[0] if cola.size else np.array([])
    release = float(np.clip((caida[0] if caida.size else len(cola)) * dt, 0.01, 4))
    return {"attack": round(attack, 4), "decay": round(decay, 3), "sustain": round(sustain, 3),
            "release": round(release, 3)}


def _modulacion(serie: np.ndarray, dt: float):
    """Frecuencia (Hz) y profundidad de la oscilación más fuerte entre 0.2 y 15 Hz de una serie."""
    serie = serie[np.isfinite(serie)]
    if serie.size < 32:
        return 0.0, 0.0
    x = serie - np.convolve(serie, np.ones(31) / 31, mode="same")
    x = x[15:-15]
    if x.size < 32 or np.std(x) < 1e-9:
        return 0.0, 0.0
    X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), dt)
    m = (f > 0.2) & (f < 15)
    if not m.any():
        return 0.0, 0.0
    k = np.argmax(X * m)
    dominancia = X[k] / (np.sum(X[m]) + 1e-9)
    prof = float(np.std(x) * 2 * np.sqrt(2))
    return float(f[k]), prof if dominancia > 0.08 else 0.0


def analizar(audio: np.ndarray, sr: int = SR) -> dict:
    import librosa
    m = audio.mean(0)
    dur = len(m) / sr
    rms, dt = _envolvente(m, sr)
    # f0 (pYIN)
    f0, voz, _ = librosa.pyin(m, fmin=30, fmax=2000, sr=sr, frame_length=4096, hop_length=512)
    f0v = f0[voz & np.isfinite(f0)] if f0 is not None else np.array([])
    tonal = f0v.size > 0.2 * max(1, len(f0))
    f0_med = float(np.median(f0v)) if f0v.size else 0.0
    midi_med = float(librosa.hz_to_midi(f0_med)) if f0_med > 0 else 0.0
    notas_dist = int(len(np.unique(np.round(librosa.hz_to_midi(f0v))))) if f0v.size else 0
    # espectro medio
    S = np.abs(librosa.stft(m, n_fft=4096, hop_length=1024)) + 1e-9
    esp = S.mean(1)
    frec = librosa.fft_frequencies(sr=sr, n_fft=4096)
    centroide = librosa.feature.spectral_centroid(S=S, sr=sr)[0]
    rolloff = float(np.median(librosa.feature.spectral_rolloff(S=S, sr=sr, roll_percent=0.85)[0]))
    planitud = float(np.median(librosa.feature.spectral_flatness(S=S)[0]))
    # armónicos relativos al fundamental
    armonicos = []
    if f0_med > 0:
        for h in range(1, 17):
            fh = f0_med * h
            if fh > sr / 2 - 200:
                break
            k = np.argmin(np.abs(frec - fh))
            ventana = esp[max(0, k - 3):k + 4]
            armonicos.append(float(ventana.max()))
        armonicos = list(np.round(np.array(armonicos) / (armonicos[0] + 1e-9), 3))
    pares = np.mean(armonicos[1::2][:5]) if len(armonicos) > 3 else 0
    impares = np.mean(armonicos[2::2][:5]) if len(armonicos) > 3 else 0
    # bandas
    def banda(a, b):
        mk = (frec >= a) & (frec < b)
        return float(np.sum(esp[mk] ** 2))
    total = banda(20, sr / 2) + 1e-12
    sub_ratio = banda(20, 80) / total
    graves = banda(20, 250) / total
    # transitorios
    onsets = librosa.onset.onset_detect(y=m, sr=sr, units="time", backtrack=True)
    # modulación: vibrato (f0), trémolo (rms), barrido (centroide)
    vib_hz, vib_prof = (0.0, 0.0)
    if f0 is not None and f0v.size > 64:
        cents = 1200 * np.log2(np.where(voz & np.isfinite(f0), f0, np.nan) / f0_med)
        vib_hz, vib_prof = _modulacion(np.nan_to_num(cents, nan=0.0), 512 / sr)
    trem_hz, trem_prof = _modulacion(20 * np.log10(rms + 1e-6), dt)
    cent_semi = 12 * np.log2(centroide / (np.median(centroide) + 1e-9) + 1e-9)
    barrido_hz, barrido_prof = _modulacion(cent_semi, 1024 / sr)
    # estéreo
    L, R = audio[0], audio[1]
    corr = float(np.corrcoef(L, R)[0, 1]) if np.std(L) > 1e-6 and np.std(R) > 1e-6 else 1.0
    lado = float(np.sum(((L - R) / 2) ** 2) / (np.sum(((L + R) / 2) ** 2) + 1e-12))
    # evolución del brillo
    tercio = max(1, len(centroide) // 3)
    evol = float(np.log2((np.mean(centroide[-tercio:]) + 1) / (np.mean(centroide[:tercio]) + 1)) * 12)
    env = _adsr(rms, dt)
    # unísono/detune: batido (ensanchamiento de los picos armónicos)
    ancho_pico = 0.0
    if f0_med > 0:
        k = np.argmin(np.abs(frec - f0_med * 2))
        pico = esp[max(0, k - 10):k + 11]
        ancho_pico = float(np.sum(pico > pico.max() * 0.5)) * (frec[1] - frec[0]) / (f0_med * 2) * 1200
    res = {
        "duracion": round(dur, 2), "tonal": bool(tonal), "f0_hz": round(f0_med, 2), "nota_midi": round(midi_med, 2),
        "notas_distintas": notas_dist, "estabilidad_f0_cents": round(float(np.std(1200 * np.log2(f0v / f0_med))) if f0v.size else 0, 1),
        "armonicos": armonicos, "pares_vs_impares": round(float(pares / (impares + 1e-9)), 2) if impares else None,
        "centroide_hz": round(float(np.median(centroide)), 1), "rolloff_hz": round(rolloff, 1),
        "planitud": round(planitud, 4), "graves": round(graves, 3), "sub": round(sub_ratio, 3),
        "transitorios": len(onsets), "transitorios_por_s": round(len(onsets) / max(dur, 1e-3), 2),
        "envolvente": env,
        "vibrato": {"hz": round(vib_hz, 2), "cents": round(vib_prof, 1)},
        "tremolo": {"hz": round(trem_hz, 2), "db": round(trem_prof, 1)},
        "barrido_filtro": {"hz": round(barrido_hz, 2), "semitonos": round(barrido_prof, 1),
                           "evolucion_semitonos": round(evol, 1)},
        "estereo": {"correlacion": round(corr, 3), "energia_lateral": round(lado, 3)},
        "detune_estimado_cents": round(ancho_pico, 1),
    }
    res["categorias"] = categorias(res)
    res["categoria"] = res["categorias"][0][0]
    return res


def categorias(a: dict) -> list:
    """Puntuación 0-1 de cada categoría a partir de las medidas (reglas explícitas)."""
    e = a["envolvente"]
    f0 = a["f0_hz"] or 0
    ancho = 1 - a["estereo"]["correlacion"]
    brillo = a["centroide_hz"] / max(f0, 50) if f0 else a["centroide_hz"] / 1000
    largo = a["duracion"]
    corto = e["sustain"] < 0.25 and e["decay"] < 0.6
    lento = e["attack"] > 0.15
    s = {}
    s["Sub Bass"] = (f0 and f0 < 70) * (a["sub"] > 0.5) * 0.9 + (brillo < 3) * 0.1
    s["Bass"] = (f0 and f0 < 160) * 0.6 + (a["graves"] > 0.4) * 0.3 + (not lento) * 0.1
    s["Riddim Bass"] = (f0 and f0 < 160) * 0.4 + (a["tremolo"]["db"] > 6 or a["barrido_filtro"]["semitonos"] > 6) * 0.35 \
        + (brillo > 6) * 0.25
    s["Pluck"] = corto * 0.6 + (e["attack"] < 0.02) * 0.25 + (a["transitorios_por_s"] > 1) * 0.15
    s["Pad"] = lento * 0.45 + (e["sustain"] > 0.5) * 0.25 + (ancho > 0.2) * 0.15 + (largo > 2) * 0.15
    s["Atmosphere"] = lento * 0.3 + (a["planitud"] > 0.05) * 0.3 + (ancho > 0.3) * 0.2 + (not a["tonal"]) * 0.2
    s["Supersaw"] = (a["detune_estimado_cents"] > 15) * 0.45 + (ancho > 0.25) * 0.25 + (brillo > 4) * 0.3
    s["Lead"] = (a["tonal"] and f0 > 200) * 0.4 + (a["notas_distintas"] >= 3) * 0.2 + (not lento) * 0.2 \
        + (a["vibrato"]["cents"] > 5) * 0.2
    s["Future Bass Lead"] = s["Supersaw"] * 0.5 + (a["barrido_filtro"]["evolucion_semitonos"] > 3) * 0.2 \
        + (a["tremolo"]["db"] > 4) * 0.3
    s["Arpeggio"] = (a["transitorios_por_s"] > 4) * 0.5 + corto * 0.3 + (a["notas_distintas"] >= 4) * 0.2
    s["Synth Chord"] = (not a["tonal"] and a["planitud"] < 0.05) * 0.5 + (a["transitorios_por_s"] < 3) * 0.2 + (ancho > 0.15) * 0.3
    s["FX"] = (abs(a["barrido_filtro"]["evolucion_semitonos"]) > 12) * 0.5 + (not a["tonal"]) * 0.2 + (a["planitud"] > 0.2) * 0.3
    return sorted(((k, round(float(v), 2)) for k, v in s.items()), key=lambda x: -x[1])


def parametros_iniciales(a: dict):
    """Primera aproximación de parámetros a partir del análisis (punto de partida del Sound Matcher)."""
    from .motor import Parametros
    p = Parametros()
    arm = a.get("armonicos") or []
    if len(arm) >= 4:
        pares = np.mean(arm[1::2][:4])
        impares = np.mean(arm[2::2][:4])
        riqueza = np.mean(arm[1:6])
        if riqueza < 0.08:
            p.forma = 0.2
        elif pares < 0.35 * impares:
            p.forma = 2.8 if impares > 0.25 else 1.0
        else:
            p.forma = 2.0
    e = a["envolvente"]
    p.attack, p.decay, p.sustain, p.release = e["attack"], e["decay"], e["sustain"], e["release"]
    p.cutoff = float(np.clip(a["rolloff_hz"] * 1.3, 200, 18000))
    p.detune = float(np.clip(a["detune_estimado_cents"], 0, 80))
    p.voces = 7 if p.detune > 12 else (3 if p.detune > 5 else 1)
    p.ancho_unison = float(np.clip((1 - a["estereo"]["correlacion"]) * 2, 0, 1))
    p.sub = float(np.clip(a["sub"] - 0.2, 0, 1))
    p.ruido = float(np.clip(a["planitud"] * 3, 0, 0.6))
    if a["vibrato"]["cents"] > 3:
        p.lfo_hz, p.lfo_pitch = a["vibrato"]["hz"], min(100, a["vibrato"]["cents"])
    elif a["tremolo"]["db"] > 3:
        p.lfo_hz, p.lfo_amp = a["tremolo"]["hz"], min(1.0, a["tremolo"]["db"] / 20)
    p.env_filtro = float(np.clip(-a["barrido_filtro"]["evolucion_semitonos"], 0, 48))
    p.reverb = 0.15 if a["envolvente"]["release"] > 1 else 0.0
    return p
