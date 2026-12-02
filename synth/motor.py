"""
synth/motor.py - Sintetizador de referencia de AI MIDI Studio.

Un sintetizador sustractivo/virtual-analógico sencillo y DETERMINISTA, controlado por parámetros con
nombre y unidades reales. Sirve para probar la reconstrucción de sonidos sin depender de plugins
comerciales, y sus parámetros se traducen después a Vital (synth/vital.py).

Cadena por voz:
  osciladores: forma continua (seno -> triángulo -> sierra -> cuadrada), unísono con detune y
               apertura estéreo, sub-oscilador (seno una octava abajo), ruido
  filtro:      SVF de 2 polos (paso bajo / banda / alto), cutoff, resonancia, envolvente propia, keytrack
  amplitud:    ADSR
  LFO:         seno a pitch (vibrato), cutoff y volumen (trémolo)
Efectos globales: distorsión (tanh), delay estéreo, reverb (Schroeder), ancho estéreo.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

try:
    from numba import njit
except Exception:  # sin numba funciona igual, más lento
    def njit(*a, **k):
        def deco(f):
            return f
        return deco if not (a and callable(a[0])) else a[0]


# ----------------------------------------------------------------------------- parámetros
@dataclass
class Parametros:
    # osciladores
    forma: float = 2.0            # 0 seno · 1 triángulo · 2 sierra · 3 cuadrada (valores intermedios mezclan)
    voces: int = 1                # unísono 1-9
    detune: float = 0.0           # cents entre voces extremas (0-100)
    ancho_unison: float = 0.8     # apertura estéreo del unísono 0-1
    sub: float = 0.0              # nivel del sub-oscilador (seno -1 octava) 0-1
    ruido: float = 0.0            # nivel de ruido 0-1
    # filtro
    filtro: str = "lp"            # lp · bp · hp
    cutoff: float = 8000.0        # Hz
    resonancia: float = 0.1       # 0-1
    env_filtro: float = 0.0       # semitonos que sube el cutoff al atacar (puede ser negativo)
    decay_filtro: float = 0.3     # segundos que tarda en volver
    keytrack: float = 0.0         # 0-1: el cutoff sigue a la nota
    # amplitud
    attack: float = 0.005
    decay: float = 0.3
    sustain: float = 0.8
    release: float = 0.2
    # LFO
    lfo_hz: float = 5.0
    lfo_pitch: float = 0.0        # cents de vibrato
    lfo_cutoff: float = 0.0       # semitonos
    lfo_amp: float = 0.0          # 0-1
    # efectos
    distorsion: float = 0.0       # 0-1
    reverb: float = 0.0           # mezcla 0-1
    reverb_tam: float = 0.5       # 0-1
    delay: float = 0.0            # mezcla 0-1
    delay_t: float = 0.25         # segundos
    delay_fb: float = 0.3         # 0-0.9
    ancho: float = 1.0            # 0 mono · 1 normal
    volumen: float = 0.8

    def dict(self):
        return asdict(self)

    @classmethod
    def desde(cls, d: dict) -> "Parametros":
        nombres = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in (d or {}).items() if k in nombres})


# rango de cada parámetro numérico (para el editor y el optimizador): (mín, máx, escala)
RANGOS = {
    "forma": (0, 3, "lin"), "voces": (1, 9, "int"), "detune": (0, 100, "lin"), "ancho_unison": (0, 1, "lin"),
    "sub": (0, 1, "lin"), "ruido": (0, 1, "lin"), "cutoff": (40, 18000, "log"), "resonancia": (0, 0.95, "lin"),
    "env_filtro": (-24, 60, "lin"), "decay_filtro": (0.01, 3, "log"), "keytrack": (0, 1, "lin"),
    "attack": (0.001, 3, "log"), "decay": (0.01, 4, "log"), "sustain": (0, 1, "lin"), "release": (0.01, 4, "log"),
    "lfo_hz": (0.05, 20, "log"), "lfo_pitch": (0, 100, "lin"), "lfo_cutoff": (0, 24, "lin"), "lfo_amp": (0, 1, "lin"),
    "distorsion": (0, 1, "lin"), "reverb": (0, 1, "lin"), "reverb_tam": (0, 1, "lin"), "delay": (0, 1, "lin"),
    "delay_t": (0.05, 1, "log"), "delay_fb": (0, 0.9, "lin"), "ancho": (0, 1.5, "lin"), "volumen": (0, 1, "lin"),
}
FILTROS = ["lp", "bp", "hp"]


# ----------------------------------------------------------------------------- núcleo DSP (numba)
@njit(cache=True)
def _osc(fase, forma):
    """Una muestra de la forma continua en fase [0,1)."""
    s = np.sin(2 * np.pi * fase)
    tri = 4 * abs(fase - 0.5) - 1
    saw = 2 * fase - 1
    sq = 1.0 if fase < 0.5 else -1.0
    if forma <= 1:
        return s * (1 - forma) + tri * forma
    if forma <= 2:
        f = forma - 1
        return tri * (1 - f) + saw * f
    f = forma - 2
    return saw * (1 - f) + sq * f


@njit(cache=True)
def _voz(n, sr, f0, forma, voces, detune, ancho_u, sub, ruido, lfo_hz, lfo_pitch, semilla):
    """Osciladores de una nota: devuelve (L, R) sin filtrar."""
    L = np.zeros(n)
    R = np.zeros(n)
    np.random.seed(semilla)
    fases = np.random.random(voces)
    fase_sub = 0.0
    for v in range(voces):
        pos = 0.0 if voces == 1 else (v / (voces - 1)) * 2 - 1      # -1..1
        cents = pos * detune / 2
        pan = 0.5 + 0.5 * pos * ancho_u
        gl = np.sqrt(1 - pan)
        gr = np.sqrt(pan)
        ph = fases[v]
        for i in range(n):
            vib = lfo_pitch * np.sin(2 * np.pi * lfo_hz * i / sr)
            f = f0 * 2 ** ((cents + vib) / 1200)
            ph += f / sr
            ph -= np.floor(ph)
            x = _osc(ph, forma) / np.sqrt(voces)
            L[i] += x * gl * 1.41421356
            R[i] += x * gr * 1.41421356
    if sub > 0:
        for i in range(n):
            vib = lfo_pitch * np.sin(2 * np.pi * lfo_hz * i / sr)
            fase_sub += f0 / 2 * 2 ** (vib / 1200) / sr
            fase_sub -= np.floor(fase_sub)
            x = sub * np.sin(2 * np.pi * fase_sub)
            L[i] += x
            R[i] += x
    if ruido > 0:
        for i in range(n):
            L[i] += ruido * (np.random.random() * 2 - 1) * 0.5
            R[i] += ruido * (np.random.random() * 2 - 1) * 0.5
    return L, R


@njit(cache=True)
def _svf(x, sr, corte, res, tipo):
    """Filtro de estado variable (Chamberlin, estable con 2x sobremuestreo). corte: Hz por muestra."""
    y = np.zeros(len(x))
    lp = 0.0
    bp = 0.0
    q = 1.0 - min(0.97, res)
    for i in range(len(x)):
        fc = min(corte[i], sr * 0.24)
        f = 2 * np.sin(np.pi * fc / (2 * sr))
        for _ in range(2):
            hp = x[i] - lp - q * 2 * bp
            bp += f * hp
            lp += f * bp
        if tipo == 0:
            y[i] = lp
        elif tipo == 1:
            y[i] = bp
        else:
            y[i] = hp
    return y


@njit(cache=True)
def _comb(x, d, fb, amort):
    y = np.zeros(len(x))
    buf = np.zeros(d)
    k = 0
    z = 0.0
    for i in range(len(x)):
        out = buf[k]
        z = out * (1 - amort) + z * amort
        buf[k] = x[i] + z * fb
        k = (k + 1) % d
        y[i] = out
    return y


@njit(cache=True)
def _allpass(x, d, g):
    y = np.zeros(len(x))
    buf = np.zeros(d)
    k = 0
    for i in range(len(x)):
        b = buf[k]
        out = -x[i] + b
        buf[k] = x[i] + b * g
        k = (k + 1) % d
        y[i] = out
    return y


def _reverb(x, sr, tam):
    combs = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617]
    fb = 0.7 + 0.28 * tam
    esc = sr / 44100
    y = np.zeros(len(x))
    for d in combs:
        y += _comb(x, max(1, int(d * esc)), fb, 0.2)
    y /= len(combs)
    for d in (556, 441, 341, 225):
        y = _allpass(y, max(1, int(d * esc)), 0.5)
    return y


# ----------------------------------------------------------------------------- envolventes
def _adsr(n, sr, a, d, s, r, dur):
    t = np.arange(n) / sr
    env = np.where(t < a, t / max(a, 1e-4), s + (1 - s) * np.exp(-(t - a) / max(d / 4, 1e-4)))
    nivel_fin = np.interp(dur, t, env) if n else 0
    tras = t >= dur
    env[tras] = nivel_fin * np.exp(-(t[tras] - dur) / max(r / 4, 1e-4))
    return env


# ----------------------------------------------------------------------------- render
def nota(p: Parametros, midi: float, dur: float, vel: float = 0.8, sr: int = 44100, semilla: int = 1):
    """Una nota (estéreo, sin efectos globales). Devuelve (2, n)."""
    cola = min(4.0, p.release * 1.5 + 0.02)
    n = int((dur + cola) * sr)
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    L, R = _voz(n, sr, f0, float(p.forma), int(max(1, min(9, round(p.voces)))), float(p.detune),
                float(p.ancho_unison), float(p.sub), float(p.ruido), float(p.lfo_hz), float(p.lfo_pitch), semilla)
    t = np.arange(n) / sr
    semis = p.env_filtro * np.exp(-t / max(p.decay_filtro / 3, 1e-3)) + p.lfo_cutoff * np.sin(2 * np.pi * p.lfo_hz * t)
    base = p.cutoff * (f0 / 261.63) ** p.keytrack
    corte = np.clip(base * 2 ** (semis / 12), 20, sr * 0.45)
    tipo = FILTROS.index(p.filtro) if p.filtro in FILTROS else 0
    L = _svf(L, sr, corte, float(p.resonancia), tipo)
    R = _svf(R, sr, corte, float(p.resonancia), tipo)
    env = _adsr(n, sr, p.attack, p.decay, p.sustain, p.release, dur)
    if p.lfo_amp > 0:
        env = env * (1 - p.lfo_amp * 0.5 * (1 + np.sin(2 * np.pi * p.lfo_hz * t)))
    return np.stack([L * env, R * env]) * vel


def efectos(x: np.ndarray, p: Parametros, sr: int) -> np.ndarray:
    if p.distorsion > 0:
        g = 1 + 20 * p.distorsion ** 2
        x = np.tanh(x * g) / np.tanh(g) * (0.6 + 0.4 * (1 - p.distorsion))
    if p.delay > 0:
        d = max(1, int(p.delay_t * sr))
        y = x.copy()
        eco = np.zeros_like(x)
        eco[:, d:] = x[:, :-d] if d < x.shape[1] else 0
        k = 1
        g = 1.0
        while g > 0.02 and d * k < x.shape[1]:
            canal = (k % 2)              # ping-pong
            seg = np.zeros(x.shape[1])
            seg[d * k:] = x.mean(0)[:x.shape[1] - d * k] * g
            y[canal] += seg * p.delay
            g *= p.delay_fb
            k += 1
        x = y
    if p.reverb > 0:
        m = x.mean(0)
        rv = _reverb(m, sr, p.reverb_tam)
        rv2 = np.roll(rv, int(0.011 * sr))
        x = x * (1 - p.reverb * 0.5) + np.stack([rv, rv2]) * p.reverb * 1.5
    if p.ancho != 1.0:
        mid, side = x.mean(0), (x[0] - x[1]) / 2
        side *= p.ancho
        x = np.stack([mid + side, mid - side])
    return x * p.volumen


def render(p: Parametros, notas: list, sr: int = 44100, cola: float = 1.5) -> np.ndarray:
    """notas: [(inicio_s, dur_s, midi, vel 0-1)]. Devuelve audio estéreo (2, n) normalizado a -1 dBFS como máximo."""
    if not notas:
        return np.zeros((2, sr))
    fin = max(s + d for s, d, *_ in notas) + max(cola, p.release * 1.5) + (p.reverb > 0) * 2 + (p.delay > 0) * 1.5
    out = np.zeros((2, int(fin * sr) + 1))
    for k, (s, d, m, *v) in enumerate(notas):
        x = nota(p, m, d, v[0] if v else 0.8, sr, semilla=k + 1)
        i = int(s * sr)
        j = min(out.shape[1], i + x.shape[1])
        out[:, i:j] += x[:, :j - i]
    out = efectos(out, p, sr)
    pico = np.abs(out).max()
    if pico > 0.89:
        out *= 0.89 / pico
    return out


def guardar_wav(ruta: Path, audio: np.ndarray, sr: int = 44100, bits: int = 24):
    import soundfile as sf
    sub = {16: "PCM_16", 24: "PCM_24", 32: "FLOAT"}.get(int(bits), "PCM_24")
    sf.write(str(ruta), audio.T, int(sr), subtype=sub)
    return ruta


def acorde(raiz: int = 60, tipo: str = "menor") -> list:
    iv = {"mayor": (0, 4, 7), "menor": (0, 3, 7), "sus2": (0, 2, 7), "7": (0, 4, 7, 10), "m7": (0, 3, 7, 10)}[tipo]
    return [raiz + i for i in iv]


def guardar_preset(ruta: Path, p: Parametros, info: dict | None = None):
    Path(ruta).write_text(json.dumps({"formato": "ai-midi-studio-synth", "version": 1, "parametros": p.dict(),
                                      **(info or {})}, ensure_ascii=False, indent=1))
