"""Validación audio vs MIDI (comparar.py) y métricas finas (pruebas/metricas.py)."""
import sys
from pathlib import Path

import numpy as np
import pytest

import comparar as C

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pruebas"))
import metricas as M  # noqa: E402

SR = C.SR


def _tocar(notas, timbre="A", dur=12.0):
    y = np.zeros(int(dur * SR), np.float32)
    for s, e, h in notas:
        f = 440 * 2 ** ((h - 69) / 12)
        t = np.arange(int((e - s) * SR)) / SR
        x = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 7)) if timbre == "A" else \
            np.sin(2 * np.pi * f * t + 0.3 * np.sin(2 * np.pi * 5 * t))
        env = np.minimum(1, t / (0.005 if timbre == "A" else 0.04)) * np.exp(-t * (2 if timbre == "A" else 0.6))
        i = int(s * SR)
        y[i:i + len(t)] += (x * env * 0.1).astype(np.float32)[: len(y) - i]
    return y


NOTAS = [[k * 0.5, k * 0.5 + 0.45, [60, 64, 67, 72, 65, 69, 62, 67][k % 8]] for k in range(22)]


def test_distingue_sonido_de_notas():
    ref = _tocar(NOTAS)
    otro_sonido = C.comparar(ref, _tocar(NOTAS, "B"))
    rng = np.random.default_rng(1)
    malas = [[s, e, h + int(rng.choice([0, 0, 12, -5, 3]))] for s, e, h in NOTAS if rng.random() > 0.25]
    otras_notas = C.comparar(ref, _tocar(malas))
    assert otro_sonido["robusta"] > otras_notas["robusta"]          # las notas mal bajan la medida robusta
    assert otro_sonido["mel"] < otras_notas["mel"] + 0.05            # el otro instrumento baja la de timbre
    igual = C.comparar(ref, ref * 0.5)
    assert igual["robusta"] > 0.99 and igual["mrstft"] < 0.05 and igual["ataques"] == 1.0


def test_audio_en_silencio_no_da_nan():
    with pytest.raises(ValueError):
        C.comparar(_tocar(NOTAS), np.zeros(SR * 5, np.float32))


def test_metricas_finas():
    ref = [[0.0, 0.5, 60, 100], [1.0, 1.2, 62, 60], [2.0, 3.0, 64, 80], [3.0, 3.5, 65, 90], [4.0, 4.4, 67, 70],
           [5.0, 5.5, 69, 110], [6.0, 6.1, 71, 50]]
    est = [[n[0] + 0.01, n[1] + 0.1, n[2], n[3] // 2] for n in ref] + [[7.0, 7.5, 40, 80]]
    f = M.errores_finos(est, ref)
    assert f["acertadas"] == 7 and f["note_recall"] == 1.0 and f["note_precision"] == pytest.approx(7 / 8)
    assert f["onset_err_med_ms"] == pytest.approx(10, abs=0.5) and f["offset_err_med_ms"] == pytest.approx(100, abs=0.5)
    assert f["velocity_corr"] == pytest.approx(1.0, abs=0.01) and f["velocity_err"] < 1
