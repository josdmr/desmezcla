"""
synth/emparejar.py - Synth Sound Matcher.

  1. Toma el sonido original (idealmente una nota limpia).
  2. Genera audio con el preset candidato (synth/motor.py).
  3. Compara ambos: espectrograma log-mel en dos resoluciones (timbre y ataque) + envolvente de volumen
     + energía lateral (estéreo). El volumen general se iguala antes de comparar.
  4. Optimiza los parámetros con CMA-ES (estrategia evolutiva estándar, sin gradientes).
  5. Repite hasta que deja de mejorar o se acaba el presupuesto de pruebas.

El resultado es una APROXIMACIÓN que suena parecido: los parámetros no son los del preset original
(que no se puede recuperar), y se informa el parecido medido (0-100 %).
"""
from __future__ import annotations

import numpy as np

from .motor import FILTROS, RANGOS, Parametros, render

SR = 22050          # el emparejado trabaja a 22 kHz (suficiente para el timbre y 2x más rápido)
OPTIMIZABLES = ["forma", "voces", "detune", "ancho_unison", "sub", "ruido", "cutoff", "resonancia", "env_filtro",
                "decay_filtro", "attack", "decay", "sustain", "release", "lfo_hz", "lfo_pitch", "lfo_amp",
                "distorsion", "reverb"]


# ----------------------------------------------------------------------------- normalización de parámetros
def a_vector(p: Parametros, nombres=OPTIMIZABLES) -> np.ndarray:
    v = []
    for k in nombres:
        lo, hi, esc = RANGOS[k]
        x = float(getattr(p, k))
        v.append((np.log(max(x, lo)) - np.log(lo)) / (np.log(hi) - np.log(lo)) if esc == "log" else (x - lo) / (hi - lo))
    return np.clip(np.array(v), 0, 1)


def de_vector(v: np.ndarray, base: Parametros, nombres=OPTIMIZABLES) -> Parametros:
    d = base.dict()
    for k, x in zip(nombres, np.clip(v, 0, 1)):
        lo, hi, esc = RANGOS[k]
        y = float(np.exp(np.log(lo) + x * (np.log(hi) - np.log(lo)))) if esc == "log" else lo + x * (hi - lo)
        d[k] = int(round(y)) if esc == "int" else y
    return Parametros.desde(d)


# ----------------------------------------------------------------------------- comparación
class Objetivo:
    """Rasgos del sonido original, precalculados una vez."""

    def __init__(self, audio: np.ndarray, sr: int):
        import librosa
        if sr != SR:
            audio = np.stack([librosa.resample(c, orig_sr=sr, target_sr=SR) for c in audio])
        self.audio = audio
        self.n = audio.shape[1]
        self.rasgos = rasgos(audio)

    def distancia(self, cand: np.ndarray) -> float:
        if cand.shape[1] < self.n:
            cand = np.pad(cand, ((0, 0), (0, self.n - cand.shape[1])))
        return distancia(self.rasgos, rasgos(cand[:, :self.n]))


def _melspec(m, n_fft, hop):
    import librosa
    M = librosa.feature.melspectrogram(y=m, sr=SR, n_fft=n_fft, hop_length=hop, n_mels=64, fmin=30, power=1.0)
    return np.log(M + 1e-4)


def rasgos(audio: np.ndarray) -> dict:
    m = audio.mean(0)
    g = np.sqrt(np.mean(m ** 2)) + 1e-9
    m = m / g                                      # mismo volumen general
    lado = (audio[0] - audio[1]) / 2 / g
    import librosa
    rms = librosa.feature.rms(y=m, frame_length=1024, hop_length=256)[0]
    return {"mel_largo": _melspec(m, 2048, 512), "mel_corto": _melspec(m, 512, 128),
            "env": 20 * np.log10(rms + 1e-4),
            "lado": float(np.log10(np.mean(lado ** 2) + 1e-6))}


def distancia(a: dict, b: dict) -> float:
    def d(x, y):
        n = min(x.shape[-1], y.shape[-1])
        return float(np.mean(np.abs(x[..., :n] - y[..., :n])))
    return (d(a["mel_largo"], b["mel_largo"]) + 0.6 * d(a["mel_corto"], b["mel_corto"])
            + 0.03 * d(a["env"], b["env"]) + 0.15 * abs(a["lado"] - b["lado"]))


def parecido(a: dict, b: dict) -> float:
    """0-1: coseno entre espectrogramas log-mel (compresión logarítmica, sin volumen)."""
    x, y = a["mel_largo"], b["mel_largo"]
    n = min(x.shape[1], y.shape[1])
    x, y = x[:, :n] - x[:, :n].min(), y[:, :n] - y[:, :n].min()
    return float((x * y).sum() / (np.sqrt((x * x).sum() * (y * y).sum()) + 1e-9))


# ----------------------------------------------------------------------------- CMA-ES
def cma_es(f, x0: np.ndarray, sigma: float = 0.2, evaluaciones: int = 300, semilla: int = 0, progreso=None):
    """Minimiza f en [0,1]^n (CMA-ES estándar, Hansen 2016, con recorte a los límites)."""
    rng = np.random.default_rng(semilla)
    n = len(x0)
    lam = 4 + int(3 * np.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chiN = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m = x0.copy()
    pc = np.zeros(n)
    ps = np.zeros(n)
    C = np.eye(n)
    mejor_x, mejor_f = m.copy(), f(m)
    usadas = 1
    historia = [mejor_f]
    while usadas + lam <= evaluaciones:
        Dv, B = np.linalg.eigh(C)
        Dv = np.sqrt(np.maximum(Dv, 1e-20))
        z = rng.standard_normal((lam, n))
        y = z @ (B * Dv).T
        X = np.clip(m + sigma * y, 0, 1)
        F = np.array([f(x) for x in X])
        usadas += lam
        orden = np.argsort(F)
        if F[orden[0]] < mejor_f:
            mejor_f, mejor_x = float(F[orden[0]]), X[orden[0]].copy()
        historia.append(mejor_f)
        ysel = (X[orden[:mu]] - m) / sigma
        yw = w @ ysel
        m = m + sigma * yw
        Cinvsqrt = B @ np.diag(1 / Dv) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (Cinvsqrt @ yw)
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * usadas / lam)) / chiN < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = (1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C) \
            + cmu * (ysel.T * w) @ ysel
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chiN - 1))
        sigma = float(np.clip(sigma, 1e-4, 0.5))
        if progreso:
            progreso(usadas / evaluaciones, mejor_f)
    return mejor_x, mejor_f, historia


# ----------------------------------------------------------------------------- todo junto
def emparejar(audio: np.ndarray, sr: int, midi: float | None = None, dur_nota: float | None = None,
              inicial: Parametros | None = None, evaluaciones: int = 300, progreso=None) -> dict:
    """Reconstruye el sonido. Devuelve {'parametros', 'parecido', 'parecido_inicial', 'historia', ...}."""
    from . import analisis
    a = analisis.analizar(audio if sr == analisis.SR else audio, sr)
    if midi is None:
        midi = a["nota_midi"] or 60.0
    total = audio.shape[1] / sr
    if dur_nota is None:
        dur_nota = float(np.clip(total - a["envolvente"]["release"], 0.05, total))
    base = inicial or analisis.parametros_iniciales(a)
    obj = Objetivo(audio, sr)

    def sonar(p):
        return render(p, [(0.0, dur_nota, round(midi), 0.8)], sr=SR, cola=0.0)

    # 1. tipo de filtro: el que mejor parte (categórico, no entra en CMA-ES)
    mejores = []
    for tipo in FILTROS:
        q = Parametros.desde({**base.dict(), "filtro": tipo})
        mejores.append((obj.distancia(sonar(q)), tipo))
    base.filtro = min(mejores)[1]
    p0 = base
    d0 = obj.distancia(sonar(p0))
    par0 = parecido(obj.rasgos, rasgos(sonar(p0)[:, :obj.n]))

    # 2. CMA-ES sobre el resto
    def f(v):
        return obj.distancia(sonar(de_vector(v, p0)))
    x, fx, historia = cma_es(f, a_vector(p0), evaluaciones=evaluaciones, progreso=progreso)
    p = de_vector(x, p0) if fx < d0 else p0
    final = sonar(p)
    par = parecido(obj.rasgos, rasgos(final[:, :obj.n]))
    if par < par0:      # nunca se entrega algo que se parece menos que el punto de partida
        p, par, fx = p0, par0, d0
    return {"parametros": p, "analisis": a, "midi": float(midi), "dur_nota": dur_nota,
            "distancia": float(min(fx, d0)), "distancia_inicial": float(d0),
            "parecido": par, "parecido_inicial": par0,
            "historia": [float(h) for h in historia], "evaluaciones": evaluaciones}
