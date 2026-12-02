"""
synth/inteligencia.py - AI Sound Intelligence: reconoce el tipo de sonido (20 categorías) con puntuaciones.

Datos de entrenamiento (todos con etiqueta conocida, generados aquí; ninguno descargado):
  - sintetizador de referencia (synth/motor.py) con plantillas de diseño sonoro por categoría y parámetros
    al azar: lead, pluck, pad, supersaw, future bass, riddim, dubstep, growl, wobble, reese, sub bass,
    arpegio, fx, riser, impacto;
  - FluidSynth con SoundFonts General MIDI: piano, guitarra, cuerdas, campanas, percusión.
  Aumentos: reverb, inclinación de EQ, filtro tipo mp3, ruido, volumen (para parecerse a stems separados).

Evaluación honesta (nunca con los mismos datos del entrenamiento):
  - acústicos: entreno con FluidR3, prueba con MuseScore General y TimGM6mb (sonidos nunca oídos);
  - leads, pads y FX: además se prueba con los sintetizadores General MIDI de esos SoundFonts (otro motor);
  - resto de sintes: semillas no vistas del sintetizador de referencia (más optimista: mismo motor).

Rasgos (~170): log-mel medio y variación, MFCC, contraste espectral, envolvente (ataque, caída, sostenido),
ritmo de ataques, modulación de volumen y de brillo (velocidad y profundidad), altura y polifonía, graves,
estéreo. Modelo: HistGradientBoosting (scikit-learn), igual que los demás modelos de la app.

  python -m synth.inteligencia generar carpeta [n_por_clase]
  python -m synth.inteligencia evaluar carpeta
  python -m synth.inteligencia entrenar carpeta
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .motor import Parametros, render

SR = 22050
DUR = 2.5
BASE = Path(__file__).resolve().parent.parent
RUTA_MODELO = BASE / "modelos" / "sonidos.joblib"
CLASES = ["lead", "pluck", "pad", "supersaw", "future_bass", "riddim", "dubstep", "growl", "wobble", "reese",
          "sub_bass", "arpegio", "piano", "guitarra", "cuerdas", "campanas", "fx", "riser", "impacto", "percusion"]
NOMBRES = {"lead": "Lead", "pluck": "Pluck", "pad": "Pad", "supersaw": "Supersaw", "future_bass": "Future Bass",
           "riddim": "Riddim", "dubstep": "Dubstep", "growl": "Growl", "wobble": "Wobble Bass", "reese": "Reese Bass",
           "sub_bass": "Sub Bass", "arpegio": "Arpeggio", "piano": "Piano", "guitarra": "Guitar", "cuerdas": "Strings",
           "campanas": "Bells", "fx": "FX", "riser": "Riser", "impacto": "Impact", "percusion": "Percussion"}
SF_ENTRENO = ["/usr/share/sounds/sf2/FluidR3_GM.sf2", "/usr/share/sounds/sf2/FluidR3_GS.sf2"]
SF_PRUEBA = ["/usr/share/sounds/sf3/MuseScore_General.sf3", "/usr/share/sounds/sf2/TimGM6mb.sf2"]
GM = {"piano": [0, 1, 2, 4, 5], "guitarra": [24, 25, 26, 27, 28, 29, 30], "cuerdas": [40, 41, 42, 48, 49, 50, 44],
      "campanas": [8, 9, 10, 11, 14, 112], "lead": [80, 81, 82, 83, 84, 85, 87], "pad": [88, 89, 90, 91, 92, 94, 95],
      "fx": [96, 97, 98, 99, 101, 102, 103]}


# ----------------------------------------------------------------------------- generación
def _r(rng, a, b, log=False):
    return float(np.exp(rng.uniform(np.log(a), np.log(b)))) if log else float(rng.uniform(a, b))


def _sinte(clase, rng):
    """(Parametros, notas) para una categoría de sintetizador."""
    beat = 60 / rng.uniform(85, 150)
    raiz = int(rng.integers(45, 62))
    acorde = [0, 3, 7] if rng.random() < 0.6 else [0, 4, 7]
    P = Parametros(forma=_r(rng, 1.8, 3.0), voces=1, cutoff=_r(rng, 1500, 9000, True), resonancia=_r(rng, 0, 0.4),
                   attack=_r(rng, 0.002, 0.02, True), decay=_r(rng, 0.2, 0.8), sustain=_r(rng, 0.5, 0.9),
                   release=_r(rng, 0.05, 0.4), reverb=float(rng.choice([0, _r(rng, 0.1, 0.3)])))
    melodia = lambda n, paso, dur: [(k * paso, dur, raiz + 12 + int(rng.choice([0, 2, 3, 5, 7, 10, 12])), 0.8) for k in range(n)]
    if clase == "lead":
        P.voces, P.detune = int(rng.choice([1, 2, 3])), _r(rng, 0, 20)
        P.lfo_hz, P.lfo_pitch = _r(rng, 4, 7), float(rng.choice([0, _r(rng, 5, 30)]))
        n = melodia(int(rng.integers(4, 8)), beat / 2, beat / 2 * rng.uniform(0.7, 1.0))
    elif clase == "pluck":
        P.sustain, P.decay, P.release = _r(rng, 0, 0.1), _r(rng, 0.1, 0.45), _r(rng, 0.05, 0.3)
        P.env_filtro, P.decay_filtro, P.cutoff = _r(rng, 20, 48), _r(rng, 0.05, 0.25), _r(rng, 400, 2500, True)
        P.voces, P.detune = int(rng.choice([1, 3])), _r(rng, 0, 15)
        n = melodia(int(rng.integers(4, 8)), beat / 2, beat / 2)
    elif clase == "pad":
        P.attack, P.release, P.sustain = _r(rng, 0.4, 1.5), _r(rng, 0.8, 2.0), _r(rng, 0.7, 1.0)
        P.voces, P.detune, P.ancho_unison = int(rng.choice([3, 5, 7])), _r(rng, 10, 35), _r(rng, 0.6, 1)
        P.cutoff, P.lfo_hz, P.lfo_cutoff = _r(rng, 800, 4000, True), _r(rng, 0.1, 0.6), _r(rng, 0, 8)
        P.reverb = _r(rng, 0.3, 0.7)
        n = [(0, DUR - 0.3, raiz + 12 + i, 0.6) for i in acorde]
    elif clase == "supersaw":
        P.forma, P.voces, P.detune, P.ancho_unison = 2.0, int(rng.choice([7, 9])), _r(rng, 30, 70), _r(rng, 0.8, 1)
        P.cutoff, P.sustain = _r(rng, 5000, 14000, True), _r(rng, 0.7, 1)
        n = [(0, DUR * 0.7, raiz + 12 + i, 0.7) for i in acorde] if rng.random() < 0.5 else melodia(4, beat, beat * 0.9)
    elif clase == "future_bass":
        P.forma, P.voces, P.detune, P.ancho_unison = 2.0, int(rng.choice([5, 7, 9])), _r(rng, 25, 55), 1.0
        P.lfo_hz, P.lfo_amp, P.cutoff = 1 / beat, _r(rng, 0.6, 0.95), _r(rng, 3000, 9000, True)
        P.attack = _r(rng, 0.005, 0.05)
        n = [(k * beat * 2, beat * 1.9, raiz + 12 + i, 0.75) for k in range(2) for i in acorde + [10]]
    elif clase == "riddim":
        P.forma, P.sub = _r(rng, 2.6, 3.0), _r(rng, 0.4, 0.8)
        P.cutoff, P.resonancia, P.distorsion = _r(rng, 500, 1600, True), _r(rng, 0.4, 0.7), _r(rng, 0.5, 0.9)
        P.lfo_hz, P.lfo_amp = float(rng.choice([2, 3, 4])) / beat, _r(rng, 0.7, 1.0)
        n = [(k * beat / 2, beat * 0.45, raiz - 12, 0.9) for k in range(int(DUR / (beat / 2)))]
    elif clase == "dubstep":
        P.forma, P.cutoff, P.resonancia = _r(rng, 2.0, 3.0), _r(rng, 1200, 4000, True), _r(rng, 0.6, 0.9)
        P.lfo_hz, P.lfo_cutoff, P.distorsion = _r(rng, 6, 14), _r(rng, 18, 24), _r(rng, 0.6, 1.0)
        P.voces, P.detune = 2, _r(rng, 5, 20)
        n = [(0, beat * 1.5, raiz - 5, 0.9), (beat * 2, beat * 1.5, raiz - 3, 0.9)]
    elif clase == "growl":
        P.filtro, P.forma = "bp", _r(rng, 2.0, 3.0)
        P.cutoff, P.resonancia, P.distorsion = _r(rng, 500, 1500, True), _r(rng, 0.7, 0.9), _r(rng, 0.7, 1.0)
        P.lfo_hz, P.lfo_cutoff, P.ruido = _r(rng, 2, 6), _r(rng, 12, 24), _r(rng, 0.05, 0.2)
        P.sub = _r(rng, 0.2, 0.6)
        n = [(0, DUR * 0.8, raiz - 12, 0.9)]
    elif clase == "wobble":
        P.forma, P.cutoff, P.resonancia = _r(rng, 2.0, 2.8), _r(rng, 200, 600, True), _r(rng, 0.4, 0.75)
        P.lfo_hz, P.lfo_cutoff, P.distorsion = float(rng.choice([1, 2, 3, 4])) / beat / 2, _r(rng, 20, 24), _r(rng, 0.1, 0.5)
        P.sub = _r(rng, 0.3, 0.7)
        n = [(0, DUR * 0.85, raiz - 12, 0.9)]
    elif clase == "reese":
        P.forma, P.voces, P.detune = 2.0, int(rng.choice([2, 3])), _r(rng, 15, 45)
        P.cutoff, P.lfo_hz, P.lfo_cutoff = _r(rng, 300, 1200, True), _r(rng, 0.1, 0.5), _r(rng, 0, 6)
        P.sub, P.distorsion, P.sustain = _r(rng, 0.2, 0.6), _r(rng, 0, 0.3), 1.0
        n = [(0, DUR * 0.85, raiz - 12, 0.9)]
    elif clase == "sub_bass":
        P.forma, P.cutoff, P.voces, P.sustain = _r(rng, 0, 0.3), _r(rng, 150, 400), 1, 1.0
        n = [(k * beat * 2, beat * 1.8, raiz - 24 + int(rng.choice([0, 0, 3, 5])), 0.9) for k in range(2)]
    elif clase == "arpegio":
        P.sustain, P.decay, P.release = _r(rng, 0, 0.4), _r(rng, 0.08, 0.2), _r(rng, 0.03, 0.12)
        paso = beat / float(rng.choice([2, 4]))
        n = [(k * paso, paso * 0.8, raiz + 12 + (acorde + [12])[k % 4], 0.8) for k in range(int(DUR / paso))]
        P.delay = float(rng.choice([0, _r(rng, 0.1, 0.3)]))
    elif clase == "fx":
        P.ruido, P.filtro = _r(rng, 0.2, 0.8), str(rng.choice(["bp", "hp", "lp"]))
        P.lfo_hz, P.lfo_cutoff, P.lfo_pitch = _r(rng, 0.3, 12, True), _r(rng, 12, 24), _r(rng, 0, 100)
        P.resonancia, P.reverb, P.delay = _r(rng, 0.4, 0.9), _r(rng, 0.2, 0.7), _r(rng, 0, 0.4)
        P.attack, P.release = _r(rng, 0.01, 0.8, True), _r(rng, 0.3, 2)
        n = [(0, DUR * 0.6, int(rng.integers(40, 90)), 0.8)]
    elif clase == "riser":
        P.ruido, P.filtro, P.cutoff = _r(rng, 0.3, 0.9), "lp", _r(rng, 200, 600)
        P.env_filtro, P.decay_filtro = -_r(rng, 10, 24), _r(rng, 2, 3)     # se usa invertido: sube
        P.attack, P.sustain, P.reverb = DUR * 0.85, 1.0, _r(rng, 0.2, 0.5)
        n = [(0, DUR * 0.95, raiz + 12, 0.8)]
    elif clase == "impacto":
        P.forma, P.ruido, P.cutoff = 0.0, _r(rng, 0.3, 0.8), _r(rng, 1500, 6000)
        P.attack, P.decay, P.sustain, P.release = 0.001, _r(rng, 0.4, 1.2), 0.0, _r(rng, 0.3, 1.0)
        P.env_filtro, P.decay_filtro, P.reverb, P.distorsion = _r(rng, 20, 40), 0.1, _r(rng, 0.3, 0.7), _r(rng, 0.2, 0.6)
        n = [(0.05, 0.3, int(rng.integers(26, 38)), 1.0)]
    else:
        raise ValueError(clase)
    return P, [x for x in n if x[0] < DUR - 0.1]


def _riser(audio, rng):
    """El riser sube: se aplica una rampa de brillo y volumen creciente al render."""
    t = np.linspace(0, 1, audio.shape[1])
    from scipy.signal import butter, sosfilt
    salida = np.zeros_like(audio)
    trozos = 16
    for k in range(trozos):
        a, b = k * audio.shape[1] // trozos, (k + 1) * audio.shape[1] // trozos
        fc = 300 * (40 ** (k / (trozos - 1)))
        sos = butter(2, min(fc, SR * 0.45) / (SR / 2), "low", output="sos")
        salida[:, a:b] = sosfilt(sos, audio, axis=1)[:, a:b]
    return salida * (0.1 + 0.9 * t ** 1.5)


def _gm(clase, rng, sf2):
    """Render con FluidSynth de un programa General MIDI (o percusión) de la categoría."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    beat = 60 / rng.uniform(85, 140)
    raiz = int(rng.integers(48, 66))
    if clase == "percusion":
        ins = pretty_midi.Instrument(0, is_drum=True)
        piezas = [35, 36, 38, 40, 42, 46, 49, 51, 41, 45, 39, 54, 56, 70, 75, 76]
        for k in range(int(DUR / (beat / 2))):
            p = int(rng.choice(piezas))
            ins.notes.append(pretty_midi.Note(int(rng.integers(70, 120)), p, k * beat / 2, k * beat / 2 + 0.1))
    else:
        ins = pretty_midi.Instrument(int(rng.choice(GM[clase])))
        if clase in ("cuerdas", "pad") or (clase == "piano" and rng.random() < 0.4):
            for i in ([0, 3, 7] if rng.random() < 0.5 else [0, 4, 7]):
                ins.notes.append(pretty_midi.Note(80, raiz + i, 0.0, DUR - 0.4))
        else:
            t = 0.0
            while t < DUR - 0.4:
                d = beat * float(rng.choice([0.5, 1.0]))
                ins.notes.append(pretty_midi.Note(int(rng.integers(70, 110)), raiz + int(rng.choice([0, 2, 4, 5, 7, 9, 12])), t, t + d * 0.9))
                t += d
    pm.instruments.append(ins)
    with tempfile.TemporaryDirectory() as tmp:
        mid, wav = Path(tmp) / "a.mid", Path(tmp) / "a.wav"
        pm.write(str(mid))
        subprocess.run(["fluidsynth", "-ni", "-g", "0.8", "-r", str(SR), "-F", str(wav), sf2, str(mid)],
                       capture_output=True, timeout=60)
        import soundfile as sf
        y, _ = sf.read(str(wav), always_2d=True)
    y = y.T.astype(np.float32)
    if y.shape[0] == 1:
        y = np.vstack([y, y])
    return y


def aumentar(audio, rng):
    """Variaciones como las de un stem separado de una mezcla real."""
    from scipy.signal import butter, sosfilt
    x = audio.copy()
    if rng.random() < 0.4:   # reverb sencilla (eco difuso)
        largo = int(SR * rng.uniform(0.3, 1.2))
        ir = rng.standard_normal(largo) * np.exp(-np.linspace(0, 6, largo)) * rng.uniform(0.02, 0.08)
        x = x + np.stack([np.convolve(c, ir)[:x.shape[1]] for c in x])
    if rng.random() < 0.5:   # inclinación de EQ
        sos = butter(1, rng.uniform(300, 3000) / (SR / 2), str(rng.choice(["low", "high"])), output="sos")
        x = x * (1 - rng.uniform(0.1, 0.4)) + sosfilt(sos, x, axis=1) * rng.uniform(0.1, 0.4)
    if rng.random() < 0.4:   # pérdida de agudos tipo mp3 / separación
        sos = butter(4, rng.uniform(6000, 10000) / (SR / 2), "low", output="sos")
        x = sosfilt(sos, x, axis=1)
    if rng.random() < 0.4:
        x = x + rng.standard_normal(x.shape) * rng.uniform(1e-4, 3e-3)
    return x * rng.uniform(0.3, 1.0)


def ejemplo(clase: str, rng, sf2: str | None = None) -> np.ndarray:
    if clase in ("piano", "guitarra", "cuerdas", "campanas", "percusion") or sf2:
        y = _gm(clase, rng, sf2 or str(rng.choice(SF_ENTRENO)))
    else:
        P, notas = _sinte(clase, rng)
        y = render(P, notas, sr=SR, cola=0.3)
        if clase == "riser":
            y = _riser(y[:, :int(DUR * SR)] if y.shape[1] > DUR * SR else y, rng)
    n = int(DUR * SR)
    y = y[:, :n] if y.shape[1] >= n else np.pad(y, ((0, 0), (0, n - y.shape[1])))
    m = np.abs(y).max()
    return (y / m * 0.8).astype(np.float32) if m > 1e-6 else y.astype(np.float32)


# ----------------------------------------------------------------------------- rasgos
def rasgos(audio: np.ndarray, sr: int = SR) -> np.ndarray:
    import librosa
    import warnings
    warnings.filterwarnings("ignore")
    if sr != SR:
        audio = np.stack([librosa.resample(c, orig_sr=sr, target_sr=SR) for c in audio])
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    if audio.shape[1] < SR:          # sonidos muy cortos (golpes, one-shots): se completan con silencio
        audio = np.pad(audio, ((0, 0), (0, SR - audio.shape[1])))
    m = audio.mean(0)
    m = m / (np.abs(m).max() + 1e-9)
    hop = 512
    M = librosa.power_to_db(librosa.feature.melspectrogram(y=m, sr=SR, n_fft=2048, hop_length=hop, n_mels=48, fmin=30) + 1e-10)
    mfcc = librosa.feature.mfcc(S=M, n_mfcc=20)
    S = np.abs(librosa.stft(m, n_fft=2048, hop_length=hop))
    contraste = librosa.feature.spectral_contrast(S=S, sr=SR)
    cent = librosa.feature.spectral_centroid(S=S, sr=SR)[0]
    plan = librosa.feature.spectral_flatness(S=S)[0]
    rms = librosa.feature.rms(S=S)[0]
    dt = hop / SR
    db = 20 * np.log10(rms / (rms.max() + 1e-9) + 1e-6)
    activo = db > -40
    pico = int(np.argmax(rms))
    nivel = rms / (rms.max() + 1e-9)
    k10 = int(np.argmax(nivel[:pico + 1] >= 0.1)) if pico else 0
    k90 = int(np.argmax(nivel[:pico + 1] >= 0.9)) if pico else 0
    ataque = (k90 - k10) * dt
    tras = db[pico:]
    caida = float(np.argmax(tras < -12) * dt) if (tras < -12).any() else len(tras) * dt
    onset = librosa.onset.onset_strength(S=librosa.db_to_power(M), sr=SR, hop_length=hop)
    picos = librosa.util.peak_pick(onset.astype(np.float64), pre_max=3, post_max=3, pre_avg=5, post_avg=5,
                                   delta=float(0.5 * onset.std() + 1e-6), wait=3)
    ioi = np.diff(picos) * dt
    def modulacion(serie):
        x = serie - np.convolve(serie, np.ones(9) / 9, mode="same")
        if len(x) < 16 or x.std() < 1e-9:
            return 0.0, 0.0
        X = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        f = np.fft.rfftfreq(len(x), dt)
        mk = (f > 0.5) & (f < 20)
        k = int(np.argmax(X * mk))
        return float(f[k]), float(x.std())
    am_hz, am_prof = modulacion(db.clip(-60))
    cm_hz, cm_prof = modulacion(12 * np.log2(cent + 1))
    croma = librosa.feature.chroma_stft(S=S ** 2, sr=SR)
    polif = float(np.mean(np.sum(croma > 0.6, axis=0)[activo[:croma.shape[1]]])) if activo.any() else 0.0
    f0 = librosa.yin(m, fmin=30, fmax=2000, sr=SR, frame_length=2048, hop_length=hop)
    f0a = f0[activo[:len(f0)]] if activo.any() else f0
    frec = librosa.fft_frequencies(sr=SR, n_fft=2048)
    esp = S.mean(1) ** 2
    total = esp.sum() + 1e-12
    bandas = [esp[(frec >= a) & (frec < b)].sum() / total for a, b in ((20, 80), (80, 250), (250, 2000), (2000, 6000), (6000, 12000))]
    L, R = audio[0], audio[1]
    corr = float(np.corrcoef(L, R)[0, 1]) if L.std() > 1e-6 and R.std() > 1e-6 else 1.0
    lado = float(np.sum((L - R) ** 2) / (np.sum((L + R) ** 2) + 1e-12))
    v = np.concatenate([
        M.mean(1), M.std(1), mfcc.mean(1), mfcc.std(1), contraste.mean(1), contraste.std(1),
        [np.log(np.median(cent) + 1), np.std(np.log(cent + 1)), np.median(plan), np.percentile(plan, 90),
         np.log(ataque + 1e-3), np.log(caida + 1e-3), activo.mean(), float(np.median(db[activo])) if activo.any() else -60,
         len(picos) / DUR, np.std(ioi) / (np.mean(ioi) + 1e-6) if len(ioi) > 1 else 1.0,
         am_hz, am_prof, cm_hz, cm_prof, polif,
         np.log(np.median(f0a) + 1), np.std(12 * np.log2(f0a + 1)), *bandas, corr, lado,
         float(np.mean(db[-int(0.5 / dt):])) - float(np.mean(db[:int(0.5 / dt)]))]])
    return np.nan_to_num(v.astype(np.float32))


# ----------------------------------------------------------------------------- dataset, entrenamiento, evaluación
def generar(carpeta: Path, n: int = 150, semilla: int = 0, progreso=None):
    """Genera n ejemplos por clase (rasgos + etiqueta + fuente) en carpeta/sonidos.npz. Reanudable."""
    carpeta = Path(carpeta)
    carpeta.mkdir(parents=True, exist_ok=True)
    salida = carpeta / "sonidos.npz"
    hechos = dict(np.load(salida, allow_pickle=True)) if salida.exists() else {}
    X, y, fuente, grupo = (list(hechos.get(k, [])) for k in ("X", "y", "fuente", "grupo"))
    rng = np.random.default_rng(semilla + len(y))
    total = n * len(CLASES)
    for ci, c in enumerate(CLASES):
        ya = sum(1 for e in y if e == c)
        for k in range(ya, n):
            if c in GM or c == "percusion":
                prueba = k % 4 == 3                  # 1 de cada 4: SoundFont nunca usado al entrenar
                sf2 = str(rng.choice(SF_PRUEBA if prueba else SF_ENTRENO))
                # leads, pads y FX: mitad sintetizador propio, mitad sintes General MIDI (otro motor)
                usa_gm = c in ("piano", "guitarra", "cuerdas", "campanas", "percusion") or prueba or k % 4 == 1
                if usa_gm:
                    a = ejemplo(c, rng, sf2)
                    f = "gm_prueba" if prueba else "gm"
                else:
                    a = ejemplo(c, rng)
                    f = "sinte"
            else:
                a = ejemplo(c, rng)
                f = "sinte"
            X.append(rasgos(aumentar(a, rng)))
            y.append(c)
            fuente.append(f)
            grupo.append(f"{c}-{k}")
            if progreso and len(y) % 20 == 0:
                progreso(len(y) / total, f"{len(y)}/{total} ejemplos")
            if len(y) % 100 == 0:
                np.savez(salida, X=np.array(X), y=np.array(y), fuente=np.array(fuente), grupo=np.array(grupo))
    np.savez(salida, X=np.array(X), y=np.array(y), fuente=np.array(fuente), grupo=np.array(grupo))
    return salida


def crear_modelo():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_leaf_nodes=31, l2_regularization=1.0,
                                          random_state=0)


def añadir_gm_sintes(carpeta: Path, n: int = 60, semilla: int = 99):
    """Añade a un conjunto ya generado ejemplos de lead/pad/fx con los SoundFonts de ENTRENAMIENTO."""
    salida = Path(carpeta) / "sonidos.npz"
    z = dict(np.load(salida, allow_pickle=True))
    X, y, fu, gr = (list(z[k]) for k in ("X", "y", "fuente", "grupo"))
    rng = np.random.default_rng(semilla)
    for c in ("lead", "pad", "fx"):
        for k in range(n):
            X.append(rasgos(aumentar(ejemplo(c, rng, str(rng.choice(SF_ENTRENO))), rng)))
            y.append(c); fu.append("gm"); gr.append(f"{c}-gm-{k}")
    np.savez(salida, X=np.array(X), y=np.array(y), fuente=np.array(fu), grupo=np.array(gr))


SUELTAS = ["lead", "pluck", "pad", "supersaw", "reese", "sub_bass", "wobble", "growl", "dubstep",
           "piano", "guitarra", "cuerdas", "campanas"]


def nota_suelta(clase: str, rng, sf2: str | None = None) -> np.ndarray:
    """Una sola nota de la categoría (como los sonidos recortados de una canción), de 0,3 a 2 s."""
    dur = _r(rng, 0.3, 2.0)
    if clase in ("piano", "guitarra", "cuerdas", "campanas"):
        import pretty_midi
        y = _gm(clase, rng, sf2 or str(rng.choice(SF_ENTRENO)))
        n = int(dur * SR)
        return y[:, :n]
    P, notas = _sinte(clase, rng)
    s, d, m, v = notas[0]
    y = render(P, [(0.0, min(d, dur), m, v)], sr=SR, cola=0.2)
    mx = np.abs(y).max()
    return (y / mx * 0.8).astype(np.float32) if mx > 1e-6 else y


def añadir_sueltas(carpeta: Path, n: int = 40, semilla: int = 123):
    salida = Path(carpeta) / "sonidos.npz"
    z = dict(np.load(salida, allow_pickle=True))
    X, y, fu, gr = (list(z[k]) for k in ("X", "y", "fuente", "grupo"))
    rng = np.random.default_rng(semilla)
    for c in SUELTAS:
        for k in range(n):
            gm = c in ("piano", "guitarra", "cuerdas", "campanas")
            prueba = gm and k % 4 == 3
            a = nota_suelta(c, rng, str(rng.choice(SF_PRUEBA if prueba else SF_ENTRENO)) if gm else None)
            X.append(rasgos(aumentar(a, rng)))
            y.append(c); fu.append("gm_prueba" if prueba else ("gm" if gm else "sinte")); gr.append(f"{c}-suelta-{k}")
    np.savez(salida, X=np.array(X), y=np.array(y), fuente=np.array(fu), grupo=np.array(gr))


def evaluar(carpeta: Path) -> dict:
    """Entrena solo con 'sinte' y 'gm' de entrenamiento (80 %) y evalúa en: ejemplos del sintetizador no vistos
    y SoundFonts nunca usados ('gm_prueba')."""
    z = np.load(Path(carpeta) / "sonidos.npz", allow_pickle=True)
    X, y, fu = z["X"], z["y"], z["fuente"]
    rng = np.random.default_rng(1)
    idx = np.arange(len(y))
    prueba_sinte = np.zeros(len(y), bool)
    for c in CLASES:
        k = idx[(y == c) & (fu != "gm_prueba")]
        prueba_sinte[rng.choice(k, size=max(1, len(k) // 5), replace=False)] = True
    entreno = ~prueba_sinte & (fu != "gm_prueba")
    m = crear_modelo().fit(X[entreno], y[entreno])
    res = {}
    for nombre, mk in (("mismo motor, no vistos", prueba_sinte), ("SoundFonts nunca oídos", fu == "gm_prueba")):
        if not mk.any():
            continue
        pred = m.predict(X[mk])
        res[nombre] = {"acierto": round(float(np.mean(pred == y[mk])), 3), "n": int(mk.sum()),
                       "por_clase": {c: round(float(np.mean(pred[y[mk] == c] == c)), 2) for c in CLASES if (y[mk] == c).any()}}
        conf = {}
        for a, b in zip(y[mk], pred):
            if a != b:
                conf[f"{a}→{b}"] = conf.get(f"{a}→{b}", 0) + 1
        res[nombre]["confusiones"] = dict(sorted(conf.items(), key=lambda x: -x[1])[:8])
    return res


def entrenar(carpeta: Path, metricas: dict | None = None):
    import joblib
    z = np.load(Path(carpeta) / "sonidos.npz", allow_pickle=True)
    m = crear_modelo().fit(z["X"], z["y"])
    joblib.dump({"modelo": m, "clases": list(m.classes_), "version": 1, "n": int(len(z["y"])),
                 "metricas": metricas or {}}, RUTA_MODELO)
    return RUTA_MODELO


# ----------------------------------------------------------------------------- uso
_MOD = None
_USUARIO = None   # modelo reentrenado con tus ejemplos (Centro de aprendizaje), si lo hay y fue aceptado


def usar_modelo_usuario(ruta: Path | None):
    """Desde ahora clasifica con el modelo que aprendió de ti (o vuelve al de fábrica con None)."""
    global _USUARIO, _MOD
    _USUARIO = Path(ruta) if ruta and Path(ruta).exists() else None
    _MOD = None


def ruta_modelo() -> Path:
    return _USUARIO if _USUARIO is not None and _USUARIO.exists() else RUTA_MODELO


def cargar_modelo_actual():
    import joblib
    r = ruta_modelo()
    return joblib.load(r)["modelo"] if r.exists() else None


def disponible() -> bool:
    return ruta_modelo().exists()


def clasificar(audio: np.ndarray, sr: int) -> list:
    """[(categoría, confianza 0-1)] ordenado. Ventanas de 2,5 s; se promedian."""
    global _MOD
    import joblib
    if _MOD is None:
        _MOD = joblib.load(ruta_modelo())
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    n = int(DUR * sr)
    trozos = [audio[:, i:i + n] for i in range(0, max(1, audio.shape[1] - n // 2), n)][:8] or [audio]
    F = np.stack([rasgos(np.pad(t, ((0, 0), (0, max(0, n - t.shape[1])))), sr) for t in trozos])
    pr = _MOD["modelo"].predict_proba(F).mean(0)
    orden = np.argsort(-pr)
    return [(_MOD["clases"][i], round(float(pr[i]), 3)) for i in orden]


if __name__ == "__main__":
    orden, carpeta, *resto = sys.argv[1:]
    if orden == "generar":
        generar(Path(carpeta), int(resto[0]) if resto else 150, progreso=lambda f, m: print(m, flush=True))
    elif orden == "evaluar":
        print(json.dumps(evaluar(Path(carpeta)), ensure_ascii=False, indent=1))
    elif orden == "entrenar":
        r = evaluar(Path(carpeta))
        print(json.dumps(r, ensure_ascii=False, indent=1))
        print(entrenar(Path(carpeta), r))
