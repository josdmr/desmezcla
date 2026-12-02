"""expresion.py (3.15): versión Expresiva con glide y vibrato MEDIDOS como pitch bend. Verdad conocida por síntesis."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pruebas"))

import expresion as X  # noqa: E402
import midi_lector as L  # noqa: E402
from test_articulacion import SR, sierra  # noqa: E402

TROCEADAS = [[0.3, 0.75, 62, 90], [0.8, 1.45, 60, 90], [1.46, 1.5, 63, 70], [1.5, 1.55, 65, 70], [1.55, 2.4, 67, 90]]


def frase_glide(sobrepaso=60.0):
    """62 atacada, 60 atacada y glide de 150 ms de 60 a 67 que se pasa `sobrepaso` cents y vuelve."""
    t = np.arange(int(2.6 * SR)) / SR
    c = np.full(len(t), 6200.0)
    c[t >= 0.8] = 6000.0
    c[t >= 1.4] = 6700.0
    g = (t >= 1.4) & (t < 1.55)
    c[g] = 6000 + 700 * (0.5 - 0.5 * np.cos(np.pi * (t[g] - 1.4) / 0.15))
    d = t >= 1.55
    c[d] += sobrepaso * np.exp(-(t[d] - 1.55) / 0.04) * np.sin(np.pi * np.clip((t[d] - 1.55) / 0.02, 0, 0.5))
    env = np.where(t < 0.3, 0, np.minimum(1, (t - 0.3) / 0.01)) * np.where((t > 0.72) & (t < 0.8), 0.02, 1)
    env = env * np.where(t >= 0.8, np.minimum(1, (t - 0.8) / 0.01) + (t < 0.8), 1)
    env = env * np.where(t > 2.4, np.maximum(0, 1 - (t - 2.4) / 0.05), 1)
    return sierra(c, env), c, t


def frase_vibrato(hz=5.5, cents=40.0):
    t = np.arange(int(1.6 * SR)) / SR
    c = 6900 + cents * np.sin(2 * np.pi * hz * t) * np.clip((t - 0.2) / 0.2, 0, 1)
    env = np.minimum(1, t / 0.01) * np.where(t > 1.5, np.maximum(0, 1 - (t - 1.5) / 0.05), 1)
    return sierra(c, env), c, t


def _cents(q):
    return [(t, v / 8192 * 100 * q["rango_bend"]) for t, v in q["bends"]]


# ------------------------------------------------------------------ curvas medidas
def test_glide_medido_sigue_la_altura_y_conserva_el_sobrepaso():
    y, c, t = frase_glide(60.0)
    q = X.expresar_pista({"nombre": "Lead", "stem": "other", "notas": TROCEADAS}, y, SR)
    assert q is not None and [int(n[2]) for n in q["notas"]] == [62, 60, 67]
    assert q["rango_bend"] == 12 and q["compatibilidad_bend"] == X.COMPAT_RPN and q["curvas_medidas"] == 1
    cv = _cents(q)
    # en mitad del deslizamiento la curva medida coincide con la verdad (±40 cents)
    for tt in (1.44, 1.47, 1.5):
        est = min(cv, key=lambda x: abs(x[0] - tt))
        verdad = np.interp(est[0], t, c) - 6700
        assert abs(est[1] - verdad) < 40, (tt, est, verdad)
    assert max(v for _, v in cv) > 20              # sobrepaso conservado (no se recorta a 0)
    assert cv[0][1] < -600                         # empieza a la altura de origen
    assert cv[-1][1] == 0                          # vuelve al centro
    assert cv[-1][0] < 1.9                         # y acaba cuando se asienta, no al final de la nota


def test_glide_sin_sobrepaso_no_lo_inventa():
    y, _, _ = frase_glide(0.0)
    q = X.expresar_pista({"nombre": "Lead", "stem": "other", "notas": TROCEADAS}, y, SR)
    assert max(v for _, v in _cents(q)) < 15


def test_vibrato_medido_empieza_y_acaba_en_cero():
    y, c, t = frase_vibrato()
    q = X.expresar_pista({"nombre": "Lead", "stem": "other", "notas": [[0.0, 1.5, 69, 90], [1.5, 1.55, 69, 60]]}, y, SR)
    assert q is not None and q["rango_bend"] == 2 and q["compatibilidad_bend"] == X.COMPAT_ESTANDAR
    cv = _cents(q)
    vals = np.array([v for _, v in cv])
    assert abs(vals[0]) < 8 and vals[-1] == 0
    assert 28 < np.percentile(np.abs(vals), 98) < 55               # profundidad medida ≈ 40 cents
    # misma fase que el audio: correlación alta con la verdad en la parte sostenida
    ts = np.array([x for x, _ in cv])
    m = (ts > 0.5) & (ts < 1.3)
    verdad = np.interp(ts[m], t, c) - 6900
    assert np.corrcoef(vals[m], verdad)[0, 1] > 0.9


def test_vibrato_limpio_cruces_y_rampa():
    x = 30 * np.sin(np.linspace(0.3, 6 * np.pi + 0.3, 200))
    v = X.vibrato_limpio(x)
    assert abs(v[0]) < 1e-9 and abs(v[-1]) < 1e-9
    nz = np.flatnonzero(v)
    assert abs(v[nz[0]]) < 3 and abs(v[nz[-1]]) < 3            # corta en un cruce: sin salto
    sin_cruces = X.vibrato_limpio(np.full(40, 20.0))
    assert sin_cruces[0] == 0 and sin_cruces[-1] == 0 and sin_cruces[20] == 20.0
    assert np.all(np.diff(sin_cruces[:4]) > 0)                   # rampa de coseno, no escalón


def test_resolver_glide_gana_y_vibrato_se_corta_con_envolvente():
    ts_v = np.arange(0, 201) * X.PASO                              # 0..1 s
    vib = {"tipo": "vibrato", "t0": 0.0, "t1": 1.0, "ts": ts_v, "cs": 30 * np.ones(len(ts_v)), "medida": True}
    ts_g = np.arange(100, 141) * X.PASO                            # 0.5..0.7 s
    gl = {"tipo": "glide", "t0": 0.5, "t1": 0.7, "ts": ts_g, "cs": np.linspace(-500, 0, len(ts_g)), "medida": True}
    cv = dict(X.resolver([vib, gl]))
    assert cv[0.5] == -500 and cv[0.6] == pytest.approx(-250, abs=1)      # el glide manda
    assert cv[0.3] == 30
    assert abs(cv[0.495]) < 5 and abs(cv[0.705]) < 5                      # el vibrato llega a 0 en el borde
    assert 0 < cv[0.48] < 30                                               # con envolvente, no cortado en seco
    assert cv[max(cv)] == 0                                                # vuelve al centro
    assert X.resolver([]) == []


def test_rango_y_bends():
    assert X.rango_necesario([(0, 199.0)]) == 2
    assert X.rango_necesario([(0, -700.0)]) == 12
    assert X.rango_necesario([(0, 1300.0)]) == 24
    b = X.a_bends([(0.0, 0.0), (0.005, 0.0), (0.01, 100.0), (0.015, 200.0), (0.02, 0.0)], 2)
    assert b == [[0.0, 0], [0.01, 4096], [0.015, 8191], [0.02, 0]]


def test_sin_audio_util_no_hay_expresion():
    notas = [[0.0, 0.5, 60, 90], [0.5, 1.0, 62, 90]]
    assert X.expresar_pista({"nombre": "x", "notas": notas}, np.zeros(SR, np.float32), SR) is None
    assert X.expresar_pista({"nombre": "b", "bateria": True, "notas": notas}, np.zeros(SR, np.float32), SR) is None


# ------------------------------------------------------------------ canción completa
def _proyecto(d: Path):
    import soundfile as sf

    import exportar
    sal = d / "salida"
    (sal / "stems").mkdir(parents=True)
    y, _, _ = frase_glide(60.0)
    sf.write(sal / "stems" / "other.wav", y, SR)
    sf.write(sal / "stems" / "piano.wav", y, SR)
    pistas = [{"nombre": "Lead", "stem": "other", "programa": 81, "bateria": False, "notas": TROCEADAS},
              {"nombre": "Piano", "stem": "piano", "programa": 0, "bateria": False, "notas": TROCEADAS},
              {"nombre": "Drums", "stem": "drums", "programa": 0, "bateria": True, "notas": [[0.0, 0.1, 36, 100]]}]
    (sal / "correccion.json").write_text(json.dumps({"pistas": pistas, "tonalidad": None}))
    (sal / "resumen.json").write_text(json.dumps({"tempo": 120.0, "midi": str(sal / "cancion.mid"), "stems": {},
                                                  "pistas": pistas, "duracion": 2.6}))
    exportar.escribir(pistas, 120.0, sal / "corregido" / "cancion (corregido).mid")
    return sal


def _huella(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def test_crear_no_toca_la_corregida_y_audita_el_midi(tmp_path):
    sal = _proyecto(tmp_path)
    antes = {p: _huella(p) for p in (sal / "correccion.json", next((sal / "corregido").glob("*.mid")))}
    d = X.crear(sal, "cancion")
    assert all(_huella(p) == h for p, h in antes.items())                 # la corregida no cambia
    assert (sal / "expresion.json").exists() and Path(d["midi"]).exists()
    assert list(d["resumen"]) == ["Lead"]                                  # ni piano ni batería
    pistas = {p["nombre"]: p for p in d["pistas"]}
    assert pistas["Lead"]["expresion"] and len(pistas["Lead"]["notas"]) == 3
    assert pistas["Piano"]["notas"] == TROCEADAS and not pistas["Piano"].get("expresion")
    assert "FL Studio" in d["aviso"]

    m = L.leer(d["midi"])
    au = L.auditar(m)
    assert au["ok"], au
    rs = L.rangos(m)
    lead = 0                                                               # primer canal libre
    assert rs[lead][0] == (0.0, 12.0)                                      # declarado antes de la primera nota
    assert rs[1] == [(0.0, 2.0)]                                           # el piano: GM ±2
    desv = L.desviacion_canal(m, lead)
    q = pistas["Lead"]
    esperado = [(t, v / 8192 * 1200) for t, v in q["bends"]]
    assert len(desv) == len(esperado)
    assert all(abs(a[0] - b[0]) < 0.002 and abs(a[1] - b[1]) < 0.01 for a, b in zip(desv, esperado))
    # el primer bend del glide suena con la nota de destino: va antes del note_on en el mismo tick
    evs = [e for e in L.eventos(m) if e.get("canal") == lead and e["tipo"] in ("on", "bend")]
    k_on = next(i for i, e in enumerate(evs) if e["tipo"] == "on" and e["nota"] == 67)
    assert evs[k_on - 1]["tipo"] == "bend" and evs[k_on - 1]["valor"] < -4000


def test_crear_es_determinista(tmp_path):
    sal = _proyecto(tmp_path)
    a = Path(X.crear(sal, "cancion")["midi"]).read_bytes()
    b = Path(X.crear(sal, "cancion")["midi"]).read_bytes()
    assert a == b


def test_exportar_version_expresion_conserva_sus_bends(tmp_path):
    import exportar
    sal = _proyecto(tmp_path)
    X.crear(sal, "cancion")
    pistas, *_ , archivo = exportar.datos_proyecto(sal, "expresion")
    assert archivo == "expresion.json"
    lead = next(p for p in pistas if p["nombre"] == "Lead")
    assert lead["bends"] == json.loads((sal / "expresion.json").read_text())["pistas"][0]["bends"]


def test_corrector_ya_no_aplica_articulaciones_por_defecto():
    import corrector
    assert corrector.OPCIONES_POR_DEFECTO["articulaciones"] is False


def test_api_expresion(tmp_path):
    d = tmp_path / "proy"
    sal = _proyecto(d / "p1")
    (d / "p1" / "proyecto.json").write_text(json.dumps({"nombre": "cancion", "audio": "cancion.wav"}))
    (sal / "secciones.json").write_text(json.dumps({"secciones": [], "tempo": 120.0}))
    os.environ["DESMEZCLA_PROYECTOS"] = str(d)
    import importlib

    import app as A
    importlib.reload(A)
    c = A.app.test_client()
    assert c.post("/api/expresion/no-existe").status_code == 404
    r = c.post("/api/expresion/p1")
    assert r.status_code == 200
    v = r.get_json()["versiones"]["expresion"]
    assert v["midi_url"].endswith("(expresiva).mid") and v["resumen"]["Lead"]["glides"] == 1
    assert "FL Studio" in v["aviso"]


def test_medicion_banco_corre_y_los_midis_pasan_la_auditoria():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "herramientas"))
    import medir_expresion as M
    r = M.medir(4, semilla=7)
    for conj in r["resumen"].values():
        for var in ("sin_bend", "modelo", "medida"):
            assert conj[var]["midi_ok"]
