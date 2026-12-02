"""Centro de aprendizaje: ejemplos del usuario, regla de aceptación y aprendizaje de ediciones."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import aprendizaje
from synth import inteligencia as I

NEON = Path("/tmp/claude-0/-home-user/186086cb-cd46-57e5-8d31-a4af0c3be98f/scratchpad/esc/proy/20261126-neon")


def test_etiquetar_ediciones():
    orig = [[0.0, 0.5, 60, 90], [1.0, 1.5, 72, 80], [2.0, 2.5, 64, 70], [3.0, 3.4, 67, 70], [20.0, 21, 50, 60]]
    nuevas = [[0.0, 0.5, 60, 90], [1.01, 1.5, 60, 80], [3.0, 3.4, 68, 70], [5.0, 5.5, 62, 70], [20.0, 21, 50, 60]]
    et, cambios = aprendizaje._etiquetar(orig, nuevas)
    assert et == [0, 2, 1, None, 0]          # mantener, bajar octava, borrada, movida a otro tono (no se usa)
    assert 5.0 in cambios and 2.0 in cambios


@pytest.fixture
def rapido(monkeypatch):
    from sklearn.ensemble import HistGradientBoostingClassifier
    monkeypatch.setattr(I, "crear_modelo", lambda: HistGradientBoostingClassifier(max_iter=15, random_state=0))
    yield
    I.usar_modelo_usuario(None)


def test_enseñar_sonidos_y_reentrenar(tmp_path, rapido):
    a = aprendizaje.Aprendizaje(tmp_path / "apr")
    a.poner_ajustes(auto=False)
    rng = np.random.default_rng(0)
    for k in range(8):
        a.añadir_sonido(I.ejemplo("pluck", rng), I.SR, "pluck", origen=f"mio{k}")
    a.añadir_sonido(I.ejemplo("pad", rng), I.SR, "pad", origen="mio0")    # corregido: manda la última etiqueta
    e = a.estado()
    assert e["sonidos"]["sonidos"] == 8 and e["sonidos"]["por_clase"]["pad"] == 1
    r = a.entrenar_sonidos()
    for k in ("base_actual", "base_nuevo", "tuyos_actual", "tuyos_nuevo", "aceptado"):
        assert k in r
    if r["aceptado"]:
        assert I.ruta_modelo() == a.raiz / "sonidos_usuario.joblib"
        a.restaurar("sonidos")
        assert I.ruta_modelo() == I.RUTA_MODELO
    with pytest.raises(ValueError):
        a.añadir_sonido(np.zeros(1000), I.SR, "no-existe")


@pytest.mark.skipif(not NEON.exists(), reason="sin proyecto de ejemplo")
def test_aprender_de_ediciones(tmp_path):
    import modelo_notas
    a = aprendizaje.Aprendizaje(tmp_path / "apr")
    a.poner_ajustes(auto=False)
    sal = NEON / "salida"
    prop = json.loads((sal / "correccion.json").read_text())
    rng = np.random.default_rng(1)
    editadas = []
    for p in prop["pistas"]:
        ns = [list(n) for n in p["notas"]]
        if not p["bateria"]:
            borrar = set(rng.choice(len(ns), size=len(ns) // 6, replace=False)) if ns else set()
            ns = [n for i, n in enumerate(ns) if i not in borrar]
        editadas.append({"notas": ns})
    r = a.añadir_edicion("neon", sal, editadas)
    assert r["notas"] > 100 and r["borrar"] > 10 and r["mantener"] > 10
    res = a.entrenar_notas()
    assert {"acierto_base", "acierto_nuevo", "aceptado"} <= set(res)
    # una segunda edición del mismo proyecto reemplaza sus ejemplos (no se duplican)
    a.añadir_edicion("neon", sal, editadas)
    assert a.estado()["notas"]["notas"] == r["notas"]
    if res["aceptado"]:
        modelo_notas.RUTA_PERSONAL = a.raiz / "notas_usuario.joblib"
        try:
            m = modelo_notas.cargar_modelo()
            assert "personal" in m
            X = np.zeros((3, m["modelo"].n_features_in_))
            P = modelo_notas.predecir(m, X)
            assert P.shape == (3, 4) and np.allclose(P.sum(1), 1)
        finally:
            modelo_notas.RUTA_PERSONAL = None
