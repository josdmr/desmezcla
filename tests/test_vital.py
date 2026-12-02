"""Formato de presets de Vital y su inyección en el estado del plugin."""
import json
import struct
from pathlib import Path

import pytest

from synth import texto, vital
from synth.vital_render import localizar_json, sustituir_json

FUENTE = Path("/tmp/claude-0/-home-user/186086cb-cd46-57e5-8d31-a4af0c3be98f/scratchpad/vital_src/synth_parameters.cpp")


def preset(frase="Create a warm analog pluck"):
    return vital.exportar(texto.interpretar(frase)["parametros"], frase)[0]


def test_preset_es_json_con_estructura_de_vital():
    d = preset()
    for k in ("synth_version", "preset_name", "author", "settings"):
        assert k in d
    s = d["settings"]
    assert len(s["modulations"]) == 64 and isinstance(s["wavetables"], list) and len(s["lfos"]) == 8
    assert all(w["num_points"] == len(w["powers"]) == len(w["points"]) // 2 for w in s["wavetables"])


@pytest.mark.skipif(not FUENTE.exists(), reason="sin el código fuente de Vital")
@pytest.mark.parametrize("frase", ["Create a deep riddim bass", "Create an atmospheric future garage pad",
                                   "Create a melodic future bass lead", "pad oscuro y ancho"])
def test_parametros_existen_y_en_rango(frase):
    assert vital.validar_con_fuente(preset(frase), FUENTE) == []


def _envoltorios(js: bytes):
    """Formas plausibles en que un host guarda el estado: cabecera con tamaño, 0 final, datos privados."""
    yield js + b"\0"
    yield struct.pack("<I", len(js) + 1) + js + b"\0"
    yield b"VC2!" + struct.pack("<Q", len(js)) + js + b"\0JUCEPrivateData\x01\x02"
    cuerpo = struct.pack(">I", len(js)) + js + b"\0"
    yield struct.pack("<Q", len(cuerpo)) + cuerpo


def test_sustituir_json_en_varios_envoltorios():
    viejo = json.dumps({"preset_name": "Init", "settings": {"volume": 1.0}}).encode()
    nuevo = preset()
    for estado in _envoltorios(viejo):
        r = sustituir_json(estado, nuevo)
        a, b = localizar_json(r)
        assert json.loads(r[a:b])["preset_name"] == nuevo["preset_name"]
        assert r[:estado.find(b"{")][:4] == estado[:4] or len(r) != len(estado)   # cabecera conservada/ajustada
        assert r.endswith(estado[estado.rfind(b"}") + 1:])                      # cola intacta


def test_tamanos_actualizados():
    viejo = json.dumps({"settings": {}}).encode()
    est = struct.pack("<I", len(viejo) + 1) + viejo + b"\0"
    r = sustituir_json(est, {"settings": {"a": 1}, "preset_name": "x" * 50})
    a, b = localizar_json(r)
    assert struct.unpack("<I", r[:4])[0] == (b - a) + 1


def test_sin_json_falla_claramente():
    with pytest.raises(ValueError):
        sustituir_json(b"\x00\x01binario", {"settings": {}})


def test_preset_con_sample_original():
    """El audio original va dentro del preset (formato de sample_source.cpp) y afinado a MIDI 60."""
    import numpy as np
    sr = 44100
    t = np.arange(int(0.5 * sr)) / sr
    a = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 220 * t + 0.4)]) * np.exp(-t * 4)
    d, _ = vital.exportar_sample(a, sr, raiz=57, cents=10, nombre="Prueba")
    s = d["settings"]
    assert set(s["sample"]) >= {"name", "length", "sample_rate", "samples", "samples_stereo"}
    assert s["sample_on"] == 1.0 and s["sample_keytrack"] == 1.0
    assert s["sample_transpose"] == 3.0 and abs(s["sample_tune"] + 0.1) < 1e-9
    b, sr2 = vital.leer_sample(d)
    assert sr2 == sr and b.shape == a.shape
    assert np.abs(b / np.abs(b).max() - a / np.abs(a).max()).max() < 1e-3
    if FUENTE.exists():
        assert vital.validar_con_fuente(d, FUENTE) == []
