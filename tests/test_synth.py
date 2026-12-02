import numpy as np

from synth import analisis, motor, texto


def test_formas_de_onda_y_armonicos():
    x = motor.render(motor.Parametros(forma=2.0, cutoff=18000), [(0, 0.5, 57, 0.8)], sr=44100)
    X = np.abs(np.fft.rfft(x[0][:22050])); f = np.fft.rfftfreq(22050, 1 / 44100)
    h = [X[np.argmin(abs(f - 220 * k))] for k in (1, 2, 3)]
    assert abs(h[1] / h[0] - 0.5) < 0.1 and abs(h[2] / h[0] - 0.33) < 0.1      # sierra: 1/n


def test_analisis_mide_lo_que_se_genero():
    p = motor.Parametros(forma=2.0, attack=0.3, sustain=0.8, cutoff=6000)
    a = analisis.analizar(motor.render(p, [(0, 1.2, 45, 0.8)], sr=44100), 44100)
    assert abs(a["nota_midi"] - 45) < 0.6
    assert 0.1 < a["envolvente"]["attack"] < 0.6


def test_texto_reconoce_tipos():
    assert texto.interpretar("Create a deep riddim bass")["plantilla"] == "riddim bass"
    assert texto.interpretar("pad oscuro y ancho")["plantilla"] == "pad"
    assert texto.interpretar("Reconstruct this synth sound")["reconstruir"]
