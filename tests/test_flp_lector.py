"""Lector de proyectos de FL (flp_lector.py) y aprendizaje con el .flp de una canción."""
import json
from pathlib import Path

import numpy as np
import pytest

import flp_lector as F
from test_partes import BPM, _cancion

USUARIO = Path("/tmp/claude-0/-home-user/186086cb-cd46-57e5-8d31-a4af0c3be98f/scratchpad/fl_usuario")


def _flp(tmp_path):
    """Un .flp escrito por la app (formato FL 20) con la canción de prueba de test_partes."""
    import flp
    import soundfile as sf
    sal = _cancion(tmp_path)
    (sal / "sonidos").mkdir()
    sf.write(sal / "sonidos" / "m.wav", (0.1 * np.sin(np.arange(4410) / 10)).astype("float32"), 44100)
    idx = {"pistas": [{"pista": 0, "bateria": False, "muestras": [{"archivo": "m.wav", "raiz": 60}]},
                      {"pista": 1, "bateria": True, "muestras": [{"archivo": "m.wav", "raiz": 36, "pieza": "bombo", "lo": 0, "hi": 127}]}]}
    (sal / "sonidos" / "sonidos.json").write_text(json.dumps(idx))
    datos = json.loads((sal / "correccion.json").read_text())
    sj = json.loads((sal / "secciones.json").read_text())
    return sal, flp.escribir(sal, "Prueba", datos, sj["secciones"], BPM), datos


def test_lee_lo_que_escribe_la_app(tmp_path):
    sal, ruta, datos = _flp(tmp_path)
    p = F.leer(ruta)
    assert p["completo"] and p["tempo"] == pytest.approx(BPM) and p["ppq"] == 96
    assert len(p["canales"]) == p["canales_cab"]
    nc = F.notas_cancion(p)
    todas = sorted(n[:3] for v in nc.values() for n in v)
    esperadas = sorted([round(n[0], 2), round(n[1], 2), n[2]] for pi in datos["pistas"] for n in pi["notas"])
    assert len(todas) == len(esperadas)
    for a, b in zip(todas, esperadas):                    # mismas alturas y tiempos (rejilla de 96 PPQ)
        assert a[2] == b[2] and abs(a[0] - b[0]) < 0.01


@pytest.mark.skipif(not USUARIO.exists(), reason="sin los proyectos reales de prueba")
@pytest.mark.parametrize("nombre,version,tempo", [("eee", "20.7", 95.0), ("uyyn", "25.1", 150.0), ("syw", "26.1", 115.0)])
def test_proyectos_reales_fl20_25_26(nombre, version, tempo):
    v = F.verdad(USUARIO / nombre / f"{nombre}.flp")
    assert v["version"].startswith(version) and v["tempo"] == tempo and v["notas"] > 500
    fin = max(n[1] for x in v["melodicas"].values() for n in x)
    assert fin < 200                                       # los clips «aparcados» de FL no cuentan


def test_api_aprende_del_flp(tmp_path, monkeypatch):
    import importlib
    import os
    monkeypatch.setenv("DESMEZCLA_PROYECTOS", str(tmp_path / "proy"))
    carpeta = tmp_path / "proy" / "p1"
    sal, ruta, _ = _flp(carpeta)
    datos = json.loads((sal / "correccion.json").read_text())
    for p in datos["pistas"]:
        p["stem"] = "other"
    (sal / "correccion.json").write_text(json.dumps(datos))
    (carpeta / "proyecto.json").write_text(json.dumps({"id": "p1", "nombre": "Prueba", "audio": "no.wav", "estado": "listo"}))
    import app as A
    importlib.reload(A)
    c = A.app.test_client()
    with open(ruta, "rb") as f:
        r = c.post("/api/aprendizaje/flp/p1", data={"archivo": (f, "prueba.flp")}, content_type="multipart/form-data")
    j = r.get_json()
    assert r.status_code == 200, j
    assert j["tempo"] == pytest.approx(BPM) and j["coinciden"] > 0.9
    assert j["aprendizaje"]["notas"] == 65 and j["aprendizaje"]["mantener"] == 65
    r = c.post("/api/aprendizaje/flp/p1", data={"archivo": (open(__file__, "rb"), "x.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400
    os.environ.pop("DESMEZCLA_PROYECTOS", None)
