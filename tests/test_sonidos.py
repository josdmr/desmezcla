"""AI Sound Intelligence y AI Sound Search."""
import numpy as np
import pytest
import soundfile as sf

from synth import busqueda, inteligencia as I


@pytest.mark.skipif(not I.disponible(), reason="sin modelo entrenado")
@pytest.mark.parametrize("clase", ["riddim", "reese", "riser", "impacto", "sub_bass", "future_bass"])
def test_reconoce_categorias_del_sintetizador(clase):
    rng = np.random.default_rng(2024)          # semilla distinta de la del entrenamiento
    aciertos = sum(clase in [c for c, _ in I.clasificar(I.ejemplo(clase, rng), I.SR)[:3]] for _ in range(4))
    assert aciertos >= 3


@pytest.mark.skipif(not I.disponible(), reason="sin modelo entrenado")
def test_confianzas_suman_uno():
    p = I.clasificar(I.ejemplo("pad", np.random.default_rng(1)), I.SR)
    assert abs(sum(x for _, x in p) - 1) < 1e-3 and p == sorted(p, key=lambda x: -x[1])


def test_rasgos_sonidos_cortos_y_mono():
    v = I.rasgos(np.zeros(800, np.float32) + 0.1 * np.sin(np.arange(800) / 5), I.SR)
    assert v.shape[0] > 100 and np.all(np.isfinite(v))


def test_biblioteca_busca_por_audio_texto_y_favoritos(tmp_path):
    carpeta = tmp_path / "samples"
    carpeta.mkdir()
    rng = np.random.default_rng(7)
    for c in ("riddim", "pad", "pluck", "sub_bass"):
        sf.write(str(carpeta / f"mi {c}.wav"), I.ejemplo(c, rng).T, I.SR)
    b = busqueda.Biblioteca(tmp_path / "bib", tmp_path / "proyectos")
    b.guardar_ajustes(carpetas=[str(carpeta)], vital=[])
    b.indexar()
    assert len(b.items) == 4 and all(it["sonido"] for it in b.items)
    y, _ = sf.read(str(carpeta / "mi pad.wav"), always_2d=True)
    r = b.buscar(y.T.astype(np.float32), I.SR)["resultados"]
    assert r[0]["nombre"] == "mi pad"                        # el propio sonido, primero
    assert b.buscar(texto="sub")["resultados"][0]["nombre"] == "mi sub_bass"
    iid = r[0]["id"]
    b.marcar_favorito(iid)
    assert b.buscar(texto="pad")["resultados"][0]["favorito"]
    b2 = busqueda.Biblioteca(tmp_path / "bib", tmp_path / "proyectos")   # persiste al reabrir
    assert len(b2.items) == 4 and iid in b2.favoritos()
