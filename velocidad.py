"""
velocidad.py - Motor de velocity: cuánta fuerza tiene cada nota, mirando el audio de su instrumento.

Una nota más fuerte no es solo más alta: en casi todos los instrumentos (y en los SoundFont, por el filtro de
velocity) también es más BRILLANTE, cambia la relación entre armónicos y el ataque es más brusco. Además el nivel
absoluto del stem depende de la mezcla, así que se mide RELATIVO a la propia pista. Medidas por nota:
  amplitud : pico en su altura (con armónicos), subida en el ataque, nivel relativo a la pista
  timbre   : brillo (centroide), armónicos 2, 3 y 5 frente al fundamental, energía por encima de 2 kHz
  ataque   : tiempo hasta el pico, pendiente
  contexto : notas que suenan a la vez (se reparten la energía), altura, duración, tipo de instrumento
Modelo: gradient boosting entrenado con notas de partitura y su stem (velocity real); ver README (dataset con
entrenamiento / validación / prueba separados por canción).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 22050
HOP = 256
FMIN_MIDI = 24
NB = 96
CATEGORIAS = ("piano", "bass", "guitar", "lead", "pad", "vocals", "other")
RUTA = Path(__file__).resolve().parent / "modelos" / "velocidad.joblib"
_MODELO = None


def modo() -> str:
    """«acustica» (3.14, por defecto): las decisiones sobre qué notas existen usan la velocity de decisión (la medida
    acústica con la que se entrenaron los modelos de notas) y la velocity musical se escribe solo al final, así que no
    puede quitar ni añadir notas. «musical»: como la 3.13 (la velocity musical entra en las decisiones)."""
    import os
    return "musical" if os.environ.get("DESMEZCLA_VEL_DECISION") == "musical" else "acustica"


def decision(p: dict, j: int) -> int:
    """Velocity con la que se DECIDE sobre la nota j de la pista p (no la musical, si se guardó aparte)."""
    vd = p.get("v_decision")
    return int(vd[j]) if vd and len(vd) == len(p["notas"]) else int(p["notas"][j][3])


def aplicar_musical(salida: Path, pistas: list, solo_stems=None) -> int:
    """Pone en cada nota (no batería) la velocity musical del motor y guarda la anterior como `v_decision`.
    Las notas se agrupan por el stem del que salieron. Devuelve cuántas notas cambió."""
    if not disponible():
        return 0
    import librosa
    salida = Path(salida)
    origen = lambda p: (p["origen"] if p.get("origen") and len(p["origen"]) == len(p["notas"])
                        else [p.get("fuente") or p.get("stem")] * len(p["notas"]))
    por_stem: dict = {}
    for i, p in enumerate(pistas):
        if p.get("bateria"):
            continue
        p["v_decision"] = [decision(p, j) for j in range(len(p["notas"]))]
        for j, o in enumerate(origen(p)):
            if solo_stems is None or o in solo_stems:
                por_stem.setdefault(o, []).append((i, j))
    hechas = 0
    for st, pos in por_stem.items():
        ruta = salida / "stems" / f"{st}.wav"
        if not ruta.exists():
            continue
        y, _ = librosa.load(str(ruta), sr=SR, mono=True)
        vs = predecir([pistas[i]["notas"][j][:3] for i, j in pos], y, SR, _cat(st)) or []
        for (i, j), v in zip(pos, vs):
            n = list(pistas[i]["notas"][j]); n[3] = int(v); pistas[i]["notas"][j] = n
            hechas += 1
    return hechas


def _cat(st: str) -> str:
    b = (st or "other").split("_")[0]
    return b if b in CATEGORIAS else "other"


def analisis(y: np.ndarray, sr: int = SR) -> dict:
    import librosa
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(FMIN_MIDI), n_bins=NB))
    D = 20 * np.log10(C + 1e-6)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=HOP))
    f = librosa.fft_frequencies(sr=SR, n_fft=1024)
    pot = S ** 2 + 1e-12
    cent = (pot * f[:, None]).sum(0) / pot.sum(0)
    agudo = 10 * np.log10(pot[f > 2000].sum(0) / pot.sum(0))
    rms = 20 * np.log10(np.sqrt(pot.mean(0)) + 1e-9)
    return {"D": D, "cent": cent, "agudo": agudo, "rms": rms, "n": D.shape[1]}


def rasgos(notas: list, an: dict, categoria: str = "other") -> np.ndarray:
    """notas: [[inicio, fin, altura, ...], ...] -> matriz de medidas (una fila por nota)."""
    D, n = an["D"], an["n"]
    fps = SR / HOP
    filas = []
    picos = []
    on = np.array([x[0] for x in notas]) if notas else np.zeros(0)
    for s, e, p, *_ in notas:
        p = int(p)
        b = p - FMIN_MIDI
        a0, a1 = int(s * fps), int((s + 0.08) * fps) + 1
        pre0, pre1 = max(0, int((s - 0.06) * fps)), max(1, int(s * fps))
        a0, a1 = min(a0, n - 1), min(max(a1, a0 + 1), n)
        def banda(k):
            return D[k, a0:a1].max() if 0 <= k < NB else -120.0
        h1 = banda(b)
        h2, h3, h5 = banda(b + 12), banda(b + 19), banda(b + 28)
        pre = D[b, pre0:pre1].max() if 0 <= b < NB and pre1 > pre0 else -120.0
        tramo = D[b, a0:min(n, a0 + int(0.3 * fps))] if 0 <= b < NB else np.zeros(1)
        t_pico = float(np.argmax(tramo)) / fps if len(tramo) else 0.0
        cent = float(an["cent"][a0:a1].mean()) if a1 > a0 else 0.0
        agudo = float(an["agudo"][a0:a1].mean()) if a1 > a0 else -60.0
        rms = float(an["rms"][a0:a1].max()) if a1 > a0 else -80.0
        simult = int(((on > s - 0.03) & (on < s + 0.03)).sum()) - 1
        picos.append(max(h1, h2 - 3))
        filas.append([h1, max(h1, h2 - 3), h1 - pre, h2 - h1, h3 - h1, h5 - h1, np.log(cent + 1), agudo, rms, t_pico,
                      simult, p, np.log(max(0.02, e - s))])
    if not filas:
        return np.zeros((0, 13 + 2 + len(CATEGORIAS)))
    X = np.array(filas, float)
    med_p, med_r = np.median(np.array(picos)), np.median(X[:, 8])
    rel = np.stack([X[:, 1] - med_p, X[:, 8] - med_r], axis=1)           # nivel RELATIVO a la pista
    cat = np.zeros((len(X), len(CATEGORIAS)))
    cat[:, CATEGORIAS.index(_cat(categoria))] = 1
    return np.nan_to_num(np.hstack([X, rel, cat]), nan=-60.0, neginf=-120.0, posinf=0.0)


def disponible() -> bool:
    return RUTA.exists()


def predecir(notas: list, y: np.ndarray, sr: int = SR, categoria: str = "other", an: dict | None = None) -> list | None:
    global _MODELO
    if not notas:
        return []
    if _MODELO is None:
        if not RUTA.exists():
            return None
        import joblib
        _MODELO = joblib.load(RUTA)
    an = an or analisis(y, sr)
    X = rasgos(notas, an, categoria)
    return [int(v) for v in np.clip(np.round(_MODELO["modelo"].predict(X)), 1, 127)]
