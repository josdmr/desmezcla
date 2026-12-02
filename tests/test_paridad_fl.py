"""La app (render de la escucha, misma ley que el reproductor del navegador) suena igual que el SoundFont que se
exporta a FL Studio: misma curva de volumen por velocity, mismo release, sin filtro por velocity."""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import escucha
import exportar
import sonidos

pytestmark = pytest.mark.skipif(not shutil.which("fluidsynth"), reason="sin FluidSynth")


def _muestra(carpeta: Path) -> dict:
    sr = 44100
    t = np.arange(int(0.6 * sr)) / sr
    x = (0.6 * np.sin(2 * np.pi * 220 * t) + 0.3 * np.sin(2 * np.pi * 440 * t)) * np.minimum(1, t * 200)
    (carpeta / "inst").mkdir()
    sf.write(str(carpeta / "inst" / "A3.wav"), x.astype(np.float32), sr, subtype="PCM_16")
    return {"archivo": "inst/A3.wav", "raiz": 57, "cents": 0, "lo": 0, "hi": 127, "bucle": None}


def test_misma_dinamica_y_release_que_fluidsynth(tmp_path):
    m = _muestra(tmp_path)
    datos = (sf.read(str(tmp_path / m["archivo"]))[0] * 32767).astype(np.int16)
    sonidos.escribir_sf2(tmp_path / "i.sf2", "prueba", [({"nombre": "inst", "bateria": False}, [(m, datos)])])
    notas = [[0.2 + k * 0.8, 0.2 + k * 0.8 + 0.3, 57 + (k % 3) * 2, v] for k, v in enumerate([30, 60, 90, 127, 45, 110])]
    exportar.escribir([{"nombre": "inst", "notas": notas, "programa": 0}], 120.0, tmp_path / "x.mid")
    SR = escucha.SR
    subprocess.run(["fluidsynth", "-ni", "-q", "-R", "0", "-C", "0", "-g", "1.0", "-r", str(SR), "-F",
                    str(tmp_path / "fl.wav"), str(tmp_path / "i.sf2"), str(tmp_path / "x.mid")], check=True,
                   capture_output=True)
    fl = sf.read(str(tmp_path / "fl.wav"), always_2d=True)[0].mean(1)
    mu = escucha.Muestrario([m], tmp_path)
    app = escucha.tocar(mu, notas, len(fl))
    niv = lambda y, a, b: 20 * np.log10(y[int(a * SR):int(b * SR)].std() + 1e-9)
    da = np.array([niv(app, n[0] + 0.05, n[1]) for n in notas])
    db = np.array([niv(fl, n[0] + 0.05, n[1]) for n in notas])
    # dinámica relativa nota a nota igual (±1 dB)
    assert np.max(np.abs((da - da.mean()) - (db - db.mean()))) < 1.0
    # la cola tras soltar decae igual (0,53 dB/ms en ambos). FluidSynth empieza la caída ~8 ms más tarde (procesa
    # en bloques), lo que da hasta ~4,5 dB de diferencia en los primeros 80 ms: inaudible, por eso ±5 dB
    ca = np.array([niv(app, n[1] + 0.04, n[1] + 0.08) - niv(app, n[1] - 0.1, n[1]) for n in notas])
    cb = np.array([niv(fl, n[1] + 0.04, n[1] + 0.08) - niv(fl, n[1] - 0.1, n[1]) for n in notas])
    assert np.max(np.abs(ca - cb)) < 5.0
