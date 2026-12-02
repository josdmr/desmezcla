"""
tempo.py - Tempo EXACTO para canciones de tempo fijo (lo normal en FL Studio y en la música hecha con IA).

Se pliega la envolvente de ataques de TODA la canción sobre el periodo de cada tempo candidato (pasos de
0,005 BPM): con el tempo correcto los golpes caen siempre en la misma fase y el pliegue tiene picos nítidos;
un error del 1 % los emborrona a lo largo de la canción. Entre candidatos parecidos (70/140, 100/150) gana el
que cae en 85-180 BPM y cuya mitad y doble también marcan el pulso (corcheas y medios compases).
Si sale a menos de 0,15 BPM de un entero se redondea (en FL casi todo el mundo usa tempos enteros).

Medido (tempo dentro de ±0,2 %): 8 canciones reales hechas en FL 0 % -> 100 %; 84 del banco 0-14 % -> 92-100 %.
"""
from __future__ import annotations

import numpy as np

SR, HOP = 22050, 128


def envolvente(y: np.ndarray, sr: int = SR):
    import librosa
    env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP, aggregate=np.median)
    env = env - np.convolve(env, np.ones(64) / 64, mode="same")
    return np.maximum(env, 0), sr / HOP


def nitidez(env: np.ndarray, fps: float, bpm: float, bins: int = 96) -> float:
    periodo = 60.0 / bpm * fps
    fase = (np.arange(len(env)) / periodo) % 1.0
    h = np.bincount((fase * bins).astype(int), weights=env, minlength=bins)
    h = h / (h.sum() + 1e-9)
    return float(np.sum(h ** 2) * bins)


def estimar(y: np.ndarray, sr: int = SR, lo: float = 60, hi: float = 200, rango=(85, 180)) -> float:
    if len(y) < sr * 4:
        return 120.0
    env, fps = envolvente(y, sr)
    gruesa = np.arange(lo, hi, 0.05)
    s = np.array([nitidez(env, fps, b) for b in gruesa])
    cands = {}
    for k in np.argsort(-s)[:40]:
        fina = np.arange(gruesa[k] - 0.06, gruesa[k] + 0.06, 0.005)
        f = [nitidez(env, fps, b) for b in fina]
        b = round(float(fina[int(np.argmax(f))]), 2)
        cands[b] = max(cands.get(b, 0.0), max(f))
    mejor = max(cands.values())
    fuertes = [b for b, v in cands.items() if v >= 0.85 * mejor]
    en_rango = [b for b in fuertes if rango[0] <= b <= rango[1]] or fuertes
    jer = lambda b: nitidez(env, fps, b) + 0.5 * nitidez(env, fps, b / 2) + 0.5 * nitidez(env, fps, b * 2)
    bpm = max(en_rango, key=jer)
    return float(round(bpm)) if abs(bpm - round(bpm)) <= 0.15 else float(bpm)


def de_archivo(ruta, sr: int = SR) -> float:
    import librosa
    y, _ = librosa.load(str(ruta), sr=sr, mono=True)
    return estimar(y, sr)
