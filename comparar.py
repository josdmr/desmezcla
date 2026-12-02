"""
comparar.py - Validación audio original vs MIDI renderizado: ¿en qué se parece y en qué no?

Medidas (0..1, 1 = idéntico salvo las pérdidas, donde 0 = idéntico):
  Sensibles al TIMBRE (bajan si el instrumento suena distinto aunque las notas estén bien):
    - mel            forma del espectrograma Mel (log): correlación cuadro a cuadro
    - mrstft         pérdida STFT multirresolución (convergencia espectral + log-magnitud, 3 tamaños; 0 = igual)
  Robustas al timbre (bajan cuando las NOTAS están mal):
    - croma          armonía: croma CQT de la parte armónica, coseno cuadro a cuadro
    - alturas        saliencia de altura (CQT con suma de armónicos, normalizada por cuadro): qué notas suenan
    - ataques        F de los ataques detectados en ambos (±50 ms)
    - dinamica       correlación de la envolvente de volumen (dB) a 10 Hz
Diagnóstico por ventanas (por defecto 4 s): «notas» si las robustas (croma + alturas) fallan; «sonido» si las
robustas están bien pero la de timbre (mel) no; «bien» si ambas están bien.

  python comparar.py original.wav reconstruido.wav
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512


def cargar(ruta, sr: int = SR) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(ruta), sr=sr, mono=True)
    return y.astype(np.float32)


def _cos(A, B):
    n = min(A.shape[1], B.shape[1])
    A, B = A[:, :n], B[:, :n]
    num = (A * B).sum(0)
    den = np.linalg.norm(A, axis=0) * np.linalg.norm(B, axis=0)
    act = den > 1e-9
    if not act.any():
        return np.zeros(1), act
    return num[act] / den[act], act


def mel(y):
    import librosa
    M = librosa.feature.melspectrogram(y=y, sr=SR, hop_length=HOP, n_mels=96)
    return librosa.power_to_db(M + 1e-10, ref=1.0, top_db=None)


def mrstft(a, b) -> float:
    import librosa
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    a = a / (np.sqrt(np.mean(a ** 2)) + 1e-9)          # igual volumen global: aquí cuenta la forma, no el nivel
    b = b / (np.sqrt(np.mean(b ** 2)) + 1e-9)
    total = 0.0
    for nfft in (512, 1024, 2048):
        A = np.abs(librosa.stft(a, n_fft=nfft, hop_length=nfft // 4))
        B = np.abs(librosa.stft(b, n_fft=nfft, hop_length=nfft // 4))
        sc = np.linalg.norm(A - B) / (np.linalg.norm(A) + 1e-9)
        lm = np.mean(np.abs(np.log(A + 1e-5) - np.log(B + 1e-5)))
        total += sc + lm
    return float(total / 3)


def croma(y):
    import librosa
    h = librosa.effects.harmonic(y)
    return librosa.feature.chroma_cqt(y=h, sr=SR, hop_length=HOP)


def alturas(y):
    """Saliencia de altura (Do1-Si6): CQT de 1 bin por semitono con suma ponderada de 4 armónicos."""
    import librosa
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(24), n_bins=72 + 24))
    C = np.log1p(30 * C / (C.max() + 1e-9))
    S = np.zeros((72, C.shape[1]))
    for d, w in ((0, 1.0), (12, 0.6), (19, 0.4), (24, 0.3)):
        S += w * C[d:d + 72]
    return S


def ataques(y):
    import librosa
    return librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP, units="time", backtrack=False)


def f_ataques(a, b, tol=0.05) -> float:
    if not len(a) and not len(b):
        return 1.0
    if not len(a) or not len(b):
        return 0.0
    import mir_eval
    return float(mir_eval.onset.f_measure(np.asarray(a), np.asarray(b), window=tol)[0])


def envolvente_db(y, fps=10):
    paso = SR // fps
    n = len(y) // paso
    r = np.sqrt(np.mean(y[:n * paso].reshape(n, paso) ** 2, axis=1) + 1e-10)
    return 20 * np.log10(r)


def comparar(original, reconstruido, ventana: float = 4.0, cache: dict | None = None) -> dict:
    """Compara dos audios (rutas o arrays a 22050 Hz). `cache`: diccionario donde se guardan las medidas del
    ORIGINAL (no cambia entre vueltas de la autocorrección: así solo se calculan una vez)."""
    a = original if isinstance(original, np.ndarray) else cargar(original)
    b = reconstruido if isinstance(reconstruido, np.ndarray) else cargar(reconstruido)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    if n < SR or np.abs(a).max() < 1e-6 or np.abs(b).max() < 1e-6:
        raise ValueError("uno de los dos audios está vacío o en silencio")
    if cache is not None and cache.get("n") == n:
        Ma, ca, sa, oa, ea = cache["Ma"], cache["ca"], cache["sa"], cache["oa"], cache["ea"]
    else:
        Ma, ca, sa, oa, ea = mel(a), croma(a), alturas(a), ataques(a), envolvente_db(a)
        if cache is not None:
            cache.update(n=n, Ma=Ma, ca=ca, sa=sa, oa=oa, ea=ea)
    Mb, cb, sb, ob, eb = mel(b), croma(b), alturas(b), ataques(b), envolvente_db(b)
    cos_mel, act_mel = _cos(Ma - Ma.mean(0), Mb - Mb.mean(0))          # forma del espectro en cada cuadro
    cos_cr, _ = _cos(ca, cb)
    cos_al, _ = _cos(sa, sb)
    viva = ea > ea.max() - 50
    din = float(np.corrcoef(ea[viva], eb[viva])[0, 1]) if viva.sum() > 3 and np.std(eb[viva]) > 0 else 0.0
    out = {"mel": float(np.mean(cos_mel)), "mrstft": mrstft(a, b), "croma": float(np.mean(cos_cr)),
           "alturas": float(np.mean(cos_al)), "ataques": f_ataques(oa, ob), "dinamica": din}
    # diagnóstico por ventanas
    fps = SR / HOP
    ventanas = []
    t = 0.0
    while t < n / SR - 0.5:
        f0, f1 = int(t * fps), int(min(n / SR, t + ventana) * fps)
        if f1 - f0 > 4 and np.abs(a[int(t * SR):int((t + ventana) * SR)]).max() > 1e-3:
            cr = float(np.mean(_cos(ca[:, f0:f1], cb[:, f0:f1])[0] if f1 > f0 else 0))
            al = float(np.mean(_cos(sa[:, f0:f1], sb[:, f0:f1])[0] if f1 > f0 else 0))
            me = float(np.mean(_cos(Ma[:, f0:f1] - Ma[:, f0:f1].mean(0), Mb[:, f0:f1] - Mb[:, f0:f1].mean(0))[0]))
            at = f_ataques(oa[(oa >= t) & (oa < t + ventana)], ob[(ob >= t) & (ob < t + ventana)])
            robusta = 0.5 * al + 0.5 * cr
            diag = "notas" if robusta < UMBRAL_NOTAS else ("sonido" if me < UMBRAL_SONIDO else "bien")
            ventanas.append({"inicio": round(t, 2), "fin": round(min(n / SR, t + ventana), 2), "croma": round(cr, 3),
                             "alturas": round(al, 3), "ataques": round(at, 3), "mel": round(me, 3),
                             "robusta": round(robusta, 3), "diagnostico": diag})
        t += ventana
    out["robusta"] = 0.5 * out["alturas"] + 0.5 * out["croma"]
    out["ventanas"] = ventanas
    out["resumen"] = {k: sum(1 for v in ventanas if v["diagnostico"] == k) for k in ("bien", "sonido", "notas")}
    return out


# Calibrados con las notas reales de 8 canciones del usuario tocadas con un sonido, comparadas con: el mismo MIDI con
# otro instrumento, el MIDI con errores (30 % perdidas, 20 % octava, 20 % falsas) y el mismo audio con ruido.
# Diagnóstico por ventana bien / sonido / notas correcto en el 81 % (dejando cada canción fuera; al azar 33 %).
# Los ataques NO entran en la medida robusta: dependen del timbre (un pad de ataque lento «llega tarde»).
UMBRAL_NOTAS = 0.935
UMBRAL_SONIDO = 0.82


if __name__ == "__main__":
    r = comparar(sys.argv[1], sys.argv[2])
    r.pop("ventanas")
    print(json.dumps(r, indent=1))
