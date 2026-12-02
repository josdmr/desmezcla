"""Tempo exacto y rejilla de compases (tempo.py + estructura.compases) con canciones sintéticas de compás conocido."""
import numpy as np
import pytest

import estructura as E
import tempo as T

SR = 22050


def _cancion(bpm, segundos=60.0, inicio=0.0, semilla=0):
    """Bombo en cada pulso, hi-hat a contratiempo y un acorde distinto en cada compás (cambia en el tiempo 1)."""
    rng = np.random.default_rng(semilla)
    n = int(segundos * SR)
    y = np.zeros(n)
    beat = 60 / bpm
    t = np.arange(int(0.12 * SR)) / SR
    bombo = np.sin(2 * np.pi * (55 + 90 * np.exp(-t * 30)) * t) * np.exp(-t * 18)
    hat = rng.standard_normal(int(0.03 * SR)) * np.exp(-np.arange(int(0.03 * SR)) / SR * 120) * 0.25
    k = 0
    while inicio + k * beat < segundos - 0.2:
        a = int((inicio + k * beat) * SR)
        y[a:a + len(bombo)] += bombo[:n - a]
        b = int((inicio + (k + 0.5) * beat) * SR)
        if b < n:
            y[b:b + len(hat)] += hat[:n - b]
        k += 1
    acordes = [(57, 60, 64), (53, 57, 60), (48, 52, 55), (55, 59, 62)]
    c = 0
    while inicio + c * 4 * beat < segundos:
        a = int((inicio + c * 4 * beat) * SR)
        b = min(n, int((inicio + (c + 1) * 4 * beat) * SR))
        tt = np.arange(b - a) / SR
        for h in acordes[c % 4]:
            y[a:b] += 0.08 * np.sin(2 * np.pi * 440 * 2 ** ((h - 69) / 12) * tt) * np.exp(-tt * 0.4)
        c += 1
    return (y / np.abs(y).max()).astype(np.float32)


@pytest.mark.parametrize("bpm", [95.0, 128.0, 140.0, 150.0, 172.0])
def test_tempo_exacto(bpm):
    assert T.estimar(_cancion(bpm), SR) == pytest.approx(bpm, abs=0.05)


def test_tempo_no_entero():
    assert T.estimar(_cancion(123.4), SR) == pytest.approx(123.4, abs=0.05)


@pytest.mark.parametrize("bpm,inicio", [(140.0, 0.0), (115.0, 0.35), (150.0, 1.2)])
def test_rejilla_cae_en_los_compases(bpm, inicio):
    y = _cancion(bpm, inicio=inicio)
    bordes, dur = E.compases(y, 120, [])
    compas = 240 / bpm
    assert dur == pytest.approx(compas, rel=0.002)
    r = ((np.array(bordes[1:-1]) - inicio) / compas + 0.5) % 1 - 0.5
    # a menos de 30 ms del compás real y en el tiempo 1 (la corrección de -19 ms está calibrada con bombos reales,
    # que tardan más en atacar que este sintético)
    assert np.median(np.abs(r)) * compas < 0.03


def test_medidas_ritmo_reataques():
    """Re-ataques de una nota sostenida (sidechain): hueco 0 y muchos ataques seguidos; fase en el pulso."""
    import modelo_notas as MN
    beat = 60 / 120
    notas = [{"s": k * beat, "e": (k + 1) * beat, "p": 48, "v": 90, "stem": "other"} for k in range(6)]
    notas.append({"s": 0.25, "e": 0.5, "p": 60, "v": 90, "stem": "other"})
    F = MN.medidas_ritmo(notas, 120)
    assert F.shape == (7, 6)
    assert F[0, 0] == 2.0 and F[1, 0] == pytest.approx(0) and F[1, 1] == pytest.approx(beat)
    assert F[5, 2] == 3                                   # ataques de la misma nota en los 2 s anteriores (1,0 1,5 2,0)
    assert F[0, 4] == pytest.approx(1) and F[6, 4] == pytest.approx(-1, abs=1e-6)   # en el pulso / a contratiempo
    assert MN.RUTA_ESTILO.exists()
