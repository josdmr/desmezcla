"""
piano.py - Finales de nota del piano: cuándo se SOLTÓ la tecla, no cuándo dejó de sonar.

Medido con 2.178 notas de piano de partitura (canciones de entrenamiento): mientras la tecla está pulsada la energía
de la nota cae unos 9 dB/s (decaimiento natural de la cuerda); al soltarla el apagador la corta a unos 120 dB/s.
La transcripción ponía el final cuando ya se había apagado el sonido: +63 ms de media (+99 ms en notas cortas).

Detector del apagador: en la energía de la nota (fundamental y 2.º armónico, CQT a 11,6 ms) se busca, desde poco
después del ataque hasta un poco más allá del final transcrito (o hasta que vuelve a sonar la misma tecla), el primer
punto en que la caída se vuelve brusca (pendiente < UMBRAL dB/s mantenida); el final se pone ahí. Si no aparece un
corte claro (pedal, resonancia, nota tapada por otras) se conserva el final transcrito: no se inventa.
No alarga notas nunca: el final solo puede adelantarse (la cola de la muestra no es la duración de la nota).
"""
from __future__ import annotations

import numpy as np

SR = 22050
HOP = 256
UMBRAL = -100.0      # dB/s: elegido con 24 pianos de entrenamiento (rango -30 a -200)
ADELANTO = 0.02      # s que se restan al punto detectado (elegido igual)
MIN_DUR = 0.04
# parámetros por instrumento (umbral dB/s, adelanto s). Piano: elegidos con 24 pianos de entrenamiento; bajo y
# guitarra: ajustados en b2test. Prueba independiente (banco, 12 canciones nunca usadas), nota+final correctos:
# piano 0,503 -> 0,872 (7 de 7), bajo 0,638 -> 0,941 (12 de 12), guitarra 0,405 -> 0,704 (8 mejor, 0 peor).
POR_INSTRUMENTO = {"piano": (-100.0, 0.02), "bass": (-100.0, 0.02), "guitar": (-150.0, 0.02)}


def energia(y: np.ndarray):
    import librosa
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(24), n_bins=96))
    return 20 * np.log10(C + 1e-6)


def finales(notas: list, D: np.ndarray, umbral: float = UMBRAL, adelanto: float = ADELANTO) -> list:
    """notas: [[inicio, fin, altura, vel, ...]] -> mismas notas con el final corregido (solo adelanta)."""
    fps = SR / HOP
    out = []
    por_altura: dict = {}
    for n in notas:
        por_altura.setdefault(int(n[2]), []).append(n[0])
    for n in notas:
        s, e, p = n[0], n[1], int(n[2])
        b = p - 24
        nuevo = e
        if 0 <= b < 96:
            curva = D[b] if b + 12 >= 96 else np.maximum(D[b], D[b + 12] - 6)
            sig = min((t for t in por_altura[p] if t > s + 0.01), default=1e9)
            k0 = int((s + MIN_DUR) * fps)
            k1 = min(len(curva) - 3, int((min(e + 0.15, sig) ) * fps))
            if k1 > k0 + 2:
                tramo = np.convolve(curva[k0:k1 + 3], np.ones(3) / 3, mode="same")
                pend = np.diff(tramo) * fps                     # dB/s
                for k in range(len(pend) - 2):
                    if pend[k] < umbral and pend[k + 1] < umbral / 2:
                        t = (k0 + k) / fps - adelanto
                        if s + MIN_DUR <= t < e:
                            nuevo = t
                        break
        m = list(n)
        m[1] = round(float(nuevo), 4)
        out.append(m)
    return out
