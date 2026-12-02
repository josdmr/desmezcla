"""3.13: caché y paralelo del motor (mismo resultado), apagador del piano, motor de velocity, relevancia."""
import json

import numpy as np
import pytest

import autocorreccion as A
import comparar
import piano
import velocidad

SR = A.SR if hasattr(A, "SR") else 22050


# ------------------------------------------------------------------ apagador (finales del piano)
def _cuerda(notas, dur, sr=piano.SR, caida_pulsada=9.0, caida_soltada=120.0):
    """Señal sintética: cada nota decae ~9 dB/s mientras se pulsa y ~120 dB/s al soltarla (como un piano)."""
    t = np.arange(int(dur * sr)) / sr
    y = np.zeros_like(t)
    for s, e, p in notas:
        f = 440 * 2 ** ((p - 69) / 12)
        env = np.zeros_like(t)
        on = (t >= s) & (t < e)
        env[on] = 10 ** (-caida_pulsada * (t[on] - s) / 20)
        off = t >= e
        nivel_e = 10 ** (-caida_pulsada * (e - s) / 20)
        env[off] = nivel_e * 10 ** (-caida_soltada * (t[off] - e) / 20)
        y += env * (np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t))
    return (0.2 * y).astype(np.float32)


def test_apagador_adelanta_finales_tardios():
    reales = [[0.2, 0.6, 60], [0.9, 1.2, 64], [1.5, 2.3, 67]]
    D = piano.energia(_cuerda(reales, 3.2))
    tarde = [[s, e + 0.12, p, 80] for s, e, p in reales]          # la transcripción alarga ~120 ms (la cola)
    nuevas = piano.finales(tarde, D)
    for n, r in zip(nuevas, reales):
        assert abs(n[1] - r[1]) < 0.05                               # vuelve a menos de 50 ms del final real
        assert n[1] <= r[1] + 0.12                                   # nunca alarga


def test_apagador_nunca_alarga_y_conserva_campos():
    reales = [[0.2, 1.0, 60]]
    D = piano.energia(_cuerda(reales, 2.0))
    corta = [[0.2, 0.5, 60, 90, "extra"]]                            # final ANTES del real: no hay corte que buscar
    out = piano.finales(corta, D)
    assert out[0][1] <= 0.5 and out[0][2:] == [60, 90, "extra"]


def test_apagador_sin_corte_claro_conserva_el_final():
    t = np.arange(int(2.0 * piano.SR)) / piano.SR
    y = (0.2 * np.sin(2 * np.pi * 261.63 * t)).astype(np.float32)   # nota sostenida sin apagador (pedal)
    out = piano.finales([[0.2, 1.5, 60, 80]], piano.energia(y))
    assert out[0][1] == pytest.approx(1.5, abs=1e-3)


# ------------------------------------------------------------------ motor de velocity
def test_velocity_rasgos_forma_y_sin_nan():
    reales = [[0.2, 0.6, 60], [0.9, 1.2, 64]]
    an = velocidad.analisis(_cuerda(reales, 1.8))
    X = velocidad.rasgos([[s, e, p, 80] for s, e, p in reales], an, "piano")
    assert X.shape == (2, 13 + 2 + len(velocidad.CATEGORIAS)) and np.isfinite(X).all()
    assert X[0, 13 + 2 + velocidad.CATEGORIAS.index("piano")] == 1
    assert velocidad.rasgos([], an).shape[0] == 0


@pytest.mark.skipif(not velocidad.disponible(), reason="modelo de velocity no instalado")
def test_velocity_mas_fuerte_da_mas_velocity():
    sr = velocidad.SR
    t = np.arange(int(0.6 * sr)) / sr
    nota = lambda a: a * sum(np.sin(2 * np.pi * 261.63 * k * t) * a ** (0.3 * (k - 1)) / k for k in range(1, 8)) * np.exp(-3 * t)
    y = np.concatenate([nota(a) for a in (0.05, 0.15, 0.45)] + [np.zeros(sr // 2)]).astype(np.float32)
    notas = [[0.6 * i, 0.6 * i + 0.5, 60] for i in range(3)]
    v = velocidad.predecir(notas, y, sr, "piano")
    assert len(v) == 3 and all(1 <= x <= 127 for x in v)
    assert v[0] < v[2]                                               # la más fuerte (y más brillante) gana


# ------------------------------------------------------------------ caché del comparador
def test_comparar_cache_da_lo_mismo():
    rng = np.random.default_rng(0)
    a = rng.standard_normal(SR * 3).astype(np.float32) * 0.1
    b = a + rng.standard_normal(SR * 3).astype(np.float32) * 0.02
    c = {}
    r1 = comparar.comparar(a, b)
    r2 = comparar.comparar(a, b, cache=c)
    r3 = comparar.comparar(a, b * 0.9, cache=c)                     # segunda llamada usa lo guardado del original
    assert json.dumps(r1, sort_keys=True, default=str) == json.dumps(r2, sort_keys=True, default=str)
    assert c and r3 != r2


# ------------------------------------------------------------------ relevancia por instrumento
def test_estadisticas_de_relevancia(tmp_path):
    informe = {"_total": {"segundos": 1.0},
               "Piano": {"perfil": "piano", "registro": [
                   {"parametro": "final", "aceptada": True, "perdida_antes": 1.0, "perdida_despues": 0.9},
                   {"parametro": "final", "aceptada": False, "perdida_antes": 1.0, "perdida_despues": 1.0},
                   {"parametro": "velocity", "aceptada": False, "perdida_antes": 1.0, "perdida_despues": 1.1}]}}
    est = A.estadisticas(informe, "sonido")
    fin = est["perfiles"]["piano"]["final"]
    assert fin["propuestas"] == 2 and fin["aceptadas"] == 1 and fin["tasa"] == 0.5 and fin["mejora_media"] == pytest.approx(0.1)
    ruta = tmp_path / "rel.json"
    A.acumular(ruta, est)
    total = A.acumular(ruta, est)
    assert total["sonido"]["piano"]["final"]["propuestas"] == 4
    assert A.PODA_VALIDADA == {}                                     # nada se poda sin validación


# ------------------------------------------------------------------ cachés del motor 2.0: mismo resultado que sin ellas
def test_motor2_con_cache_igual_que_motor_base():
    from test_autocorreccion import Muestras
    mu = Muestras()
    reales = [[0.2 + k * 0.6, 0.2 + k * 0.6 + 0.35, [60, 64, 67, 72][k % 4], 90] for k in range(6)]
    ref = A.tocar_con(mu, reales, int(4.2 * SR), ataque=0.0, release=0.3)
    m = A.Motor2(ref, mu, reales, "sinte", "sonido")
    m.ataque, m.release, m.ganancia = 0.0, 0.3, 1.0
    ia, ib = 0.0, 4.2
    directo = A.tocar_con(mu, [list(n) for n in reales], int(ib * SR), 0.0, 0.3)   # render sin caché
    cache = m._render(m.notas, ia, ib)
    assert np.max(np.abs(cache[:len(directo)] - directo[:len(cache)])) < 1e-4
    sin = A.perdida(A._espectros(ref), directo)
    con = m._error(m.notas, ia, ib, m._ref_specs(ia, ib))
    otra = m._error(m.notas, ia, ib, m._ref_specs(ia, ib))          # segunda vez: desde la memoria
    assert con == pytest.approx(sin, rel=1e-3) and otra == con


# ------------------------------------------------------------------ la escucha conserva la velocity musical
@pytest.mark.skipif(not velocidad.disponible(), reason="modelo de velocity no instalado")
def test_escucha_pone_velocity_del_motor(tmp_path):
    import soundfile as sf
    import escucha
    reales = [[0.2, 0.6, 60], [0.9, 1.2, 64], [1.5, 2.3, 67]]
    (tmp_path / "stems").mkdir()
    sf.write(tmp_path / "stems" / "piano.wav", _cuerda(reales, 3.0, sr=escucha.SR), escucha.SR)
    pistas = [{"bateria": False, "stem": "piano", "notas": [[s, e, p, 5] for s, e, p in reales]},
              {"bateria": True, "stem": "drums", "notas": [[0.1, 0.2, 36, 5]]}]
    escucha._velocity_musical(tmp_path, pistas, {"piano": {}})
    esperado = velocidad.predecir([n[:3] for n in pistas[0]["notas"]], escucha.cargar(tmp_path / "stems" / "piano.wav"), escucha.SR, "piano")
    assert [n[3] for n in pistas[0]["notas"]] == esperado
    assert pistas[1]["notas"][0][3] == 5                                  # la batería no se toca


# ------------------------------------------------------------------ 3.14: la velocity musical no decide qué notas hay
def test_modo_por_defecto_es_acustico(monkeypatch):
    monkeypatch.delenv("DESMEZCLA_VEL_DECISION", raising=False)
    assert velocidad.modo() == "acustica"
    monkeypatch.setenv("DESMEZCLA_VEL_DECISION", "musical")
    assert velocidad.modo() == "musical"


def test_decision_usa_la_velocity_guardada():
    p = {"notas": [[0, 1, 60, 100], [1, 2, 62, 90]], "v_decision": [40, 50]}
    assert [velocidad.decision(p, j) for j in range(2)] == [40, 50]
    p["v_decision"] = [40]                                           # desalineada: no se usa
    assert velocidad.decision(p, 1) == 90


@pytest.mark.skipif(not velocidad.disponible(), reason="modelo de velocity no instalado")
def test_aplicar_musical_solo_cambia_la_velocity(tmp_path):
    import soundfile as sf
    reales = [[0.2, 0.6, 60], [0.9, 1.2, 64], [1.5, 2.3, 67]]
    (tmp_path / "stems").mkdir()
    sf.write(tmp_path / "stems" / "piano.wav", _cuerda(reales, 3.0), velocidad.SR)
    pistas = [{"bateria": False, "stem": "piano", "notas": [[s, e, p, 33] for s, e, p in reales]},
              {"bateria": True, "stem": "drums", "notas": [[0.1, 0.2, 36, 5]]}]
    antes = [list(n[:3]) for n in pistas[0]["notas"]]
    velocidad.aplicar_musical(tmp_path, pistas)
    assert [list(n[:3]) for n in pistas[0]["notas"]] == antes           # mismas notas, mismos tiempos y alturas
    assert pistas[0]["v_decision"] == [33, 33, 33]                       # la de decisión queda guardada
    assert "v_decision" not in pistas[1] and pistas[1]["notas"][0][3] == 5
    velocidad.aplicar_musical(tmp_path, pistas)                          # aplicarlo dos veces no pierde la de decisión
    assert pistas[0]["v_decision"] == [33, 33, 33]


# ------------------------------------------------------------------ 3.14: modelo de notas con velocity musical
def test_modelo_de_notas_usa_columnas_de_velocity(tmp_path):
    import modelo_notas as MN
    notas = [{"s": 0.1, "e": 0.5, "p": 60, "v": 80, "stem": "piano"}, {"s": 0.6, "e": 0.9, "p": 64, "v": 40, "stem": "piano"}]
    base = MN.caracteristicas(notas, {}, None)
    assert MN.medidas_modelo({"vel_musical": False}, notas, {}, None, tmp_path).shape == base.shape
    X = MN.medidas_modelo({"vel_musical": True}, notas, {}, None, tmp_path)      # sin audio: usa la de decisión
    assert X.shape == (2, base.shape[1] + 2)
    assert np.allclose(X[:, -2], [80 / 127, 40 / 127]) and np.allclose(X[:, -1], [20 / 127, -20 / 127])
    m = MN.cargar_modelo(personal=False)
    if m is not None and m.get("vel_musical"):
        assert m["modelo"].n_features_in_ == base.shape[1] + 2


def test_modelo_personal_sigue_con_las_medidas_de_siempre():
    import modelo_notas as MN
    from sklearn.dummy import DummyClassifier
    X = np.random.default_rng(0).normal(size=(6, 42))
    P = np.tile([0.7, 0.1, 0.1, 0.1], (6, 1))

    class Base:
        def predict_proba(self, X_):
            return P
    per = DummyClassifier(strategy="prior").fit(np.hstack([X[:, :40], P]), [0, 1, 0, 1, 0, 0])
    Q = MN.predecir({"modelo": Base(), "personal": {"modelo": per, "clases": [0, 1]}}, X)
    assert Q.shape == (6, 4)
