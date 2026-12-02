"""Pruebas de comun_316.py, verificar_bancos.py, analisis_final.py y rendimiento.py (datos sintéticos mínimos)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(AQUI.parents[1])); sys.path.insert(0, str(AQUI.parents[1] / "pruebas"))
import analisis_final as AF  # noqa: E402
import comun_316 as CO  # noqa: E402
import rendimiento as RE  # noqa: E402
import verificar_bancos as VB  # noqa: E402

SR = 22050


def seno(dur=1.0, f=440.0, amp=0.1):
    t = np.arange(int(dur * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def cancion(banco: Path, nombre, semilla=None, uid=None, stems=None, lb=True, verdad=None):
    d = banco / nombre; (d / "salida" / "stems").mkdir(parents=True)
    v = verdad if verdad is not None else {"verdad": {"piano": [[0.1, 0.5, 69]]}}
    if semilla is not None: v["semilla"] = semilla
    if uid is not None: v["uid"] = uid
    (d / "verdad.json").write_text(json.dumps(v))
    stems = stems if stems is not None else {"piano": seno()}
    for st, y in stems.items():
        sf.write(str(d / "salida" / "stems" / f"{st}.wav"), y, SR)
    if lb:
        (d / "salida" / "linea_base.json").write_text(json.dumps({st: {"cat": "piano", "bp": [[0.1, 0.5, 69, 90]], "propio": []}
                                                                  for st in stems if not CO.es_bateria(st)}))
    return d


def verificar(*args):
    return subprocess.run([sys.executable, str(AQUI / "verificar_bancos.py"), *map(str, args)], capture_output=True, text=True)


# ----------------------------------------------------------------------------- comun_316
def test_notas_y_verdad_validas_e_invalidas():
    assert CO.error_nota([0.1, 0.5, 69]) is None and CO.error_nota([0.1, 0.5, 69, 90]) is None
    for mala in ([0.1, 0.5], [0.1, 0.5, 69, 90, 1], [-0.1, 0.5, 69], [0.5, 0.5, 69], [0.1, 0.5, 69.5], [0.1, 0.5, 128],
                 [0.1, float("inf"), 69], [True, 0.5, 69], "x", [0.1, 0.5, 69, 200]):
        assert CO.error_nota(mala) is not None, mala
    assert CO.error_nota([0.1, 0.5, 69], con_velocity=True) is not None
    assert CO.validar_verdad({"verdad": {"piano": [[0.1, 0.5, 69]]}}) == []
    for mala in ([], {"verdad": []}, {"verdad": {"drums_1": [[0.1, 0.5, 36]]}}, {"verdad": {"piano": 5}},
                 {"verdad": {"drums": [[0.1, 0.5, 36]]}}, {"verdad": {"piano": [[0.1, 0.5, 69]]}, "uid": ""}):
        assert CO.validar_verdad(mala), mala
    assert CO.es_bateria("drums") and CO.es_bateria("Drums") and not CO.es_bateria("drums_1")


def test_inicio_negativo_minimo_de_la_verdad_se_tolera_y_se_cuenta():
    v = {"verdad": {"piano": [[-0.0028, 0.85, 60], [0.1, 0.5, 64]]}}
    assert CO.validar_verdad(v) == [] and CO.inicios_negativos_tolerados(v) == 1
    assert CO.validar_verdad({"verdad": {"piano": [[-0.02, 0.85, 60]]}})            # más de 5 ms: error
    assert CO.error_nota([-0.0028, 0.85, 60]) is not None                             # fuera de la verdad no se tolera


# ----------------------------------------------------------------------------- verificar_bancos
def test_audio_silencioso_corto_o_no_finito(tmp_path):
    sf.write(str(tmp_path / "ok.wav"), seno(), SR)
    assert VB.revisar_audio(tmp_path / "ok.wav") is None
    sf.write(str(tmp_path / "cero.wav"), np.zeros(SR, np.float32), SR)
    assert "cero" in VB.revisar_audio(tmp_path / "cero.wav")
    y = seno(); y[100] = np.nan
    sf.write(str(tmp_path / "nan.wav"), y, SR, subtype="FLOAT")
    assert "no finitas" in VB.revisar_audio(tmp_path / "nan.wav")
    sf.write(str(tmp_path / "corto.wav"), seno(0.01), SR)
    assert "corto" in VB.revisar_audio(tmp_path / "corto.wav")
    sf.write(str(tmp_path / "flojo.wav"), seno(amp=1e-4), SR)
    assert VB.revisar_audio(tmp_path / "flojo.wav") is None
    sf.write(str(tmp_path / "estereo.wav"), np.stack([seno(), seno()], 1), SR)        # mono o estéreo: ambos válidos
    assert VB.revisar_audio(tmp_path / "estereo.wav") is None
    (tmp_path / "roto.wav").write_bytes(b"RIFF0000WAVEbasura")
    assert "no se puede leer" in VB.revisar_audio(tmp_path / "roto.wav")


def test_identidades_entre_bancos_dentro_del_banco_y_vacias(tmp_path):
    cancion(tmp_path / "a", "cancion_1", semilla=7, uid="x")
    cancion(tmp_path / "b", "cancion_1", semilla=8, uid="x")
    r = verificar(tmp_path / "a", tmp_path / "b")
    assert r.returncode == 1 and "uid x repetido" in r.stdout
    assert verificar(tmp_path / "a", tmp_path / "b", "--misma-particion").returncode == 0     # mismo material, otra verdad
    cancion(tmp_path / "c", "cancion_1", semilla=5); cancion(tmp_path / "c", "cancion_2", semilla=5)
    assert "semilla 5 repetido" in verificar(tmp_path / "c", "--misma-particion").stdout         # repetida en el MISMO banco
    cancion(tmp_path / "e", "cancion_1", uid="")
    assert verificar(tmp_path / "e").returncode == 1
    cancion(tmp_path / "f", "cancion_9", semilla=1); cancion(tmp_path / "g", "cancion_9", semilla=2)
    assert verificar(tmp_path / "f", tmp_path / "g").returncode == 0


def test_verdad_con_categoria_no_valida(tmp_path):
    cancion(tmp_path / "a", "cancion_1", semilla=1, verdad={"verdad": {"piano": [[0.1, 0.5, 69]], "drums_1": [[0.1, 0.2, 36]]}})
    r = verificar(tmp_path / "a")
    assert r.returncode == 1 and "drums_1" in r.stdout


def test_linea_base_estructura_silencio_y_notas(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    f = d / "salida" / "linea_base.json"
    def con(x):
        f.write_text(json.dumps(x)); return VB.revisar_linea_base(f, {"piano"})
    assert any("sobran" in e for e in con({"piano": {"cat": "piano", "bp": [], "propio": []}, "fantasma": {"cat": "x", "bp": [], "propio": []}}))
    assert any("no válidas" in e for e in con({"piano": {"cat": "piano", "bp": [[0.5, 0.1, 69, 90]], "propio": []}}))
    assert any("no es booleano" in e for e in con({"piano": {"cat": "piano", "bp": [], "propio": [], "silencio": "false"}}))
    assert any("silencio pero con notas" in e for e in con({"piano": {"cat": "piano", "bp": [[0.1, 0.5, 69, 90]], "propio": [], "silencio": True}}))
    assert con({"piano": {"cat": "piano", "bp": [], "propio": [], "silencio": False}}) == []
    f.write_text('{"piano": 1, "piano": 2}')
    assert "ilegible" in VB.revisar_linea_base(f, {"piano"})[0]


def _npz(d, HB, **k):
    base = dict(X=np.zeros((1, HB.n_rasgos())), cands=np.array([[0.1, 0.5, 69, 1, 0]], float), stems=np.asarray(["piano"]),
                esquema="E", huellas=json.dumps(HB.huellas_datos(d)))
    base.update(k)
    np.savez(d / "salida" / "h316.npz", **base)
    return VB.revisar_npz(d, HB, "E")


def test_npz_completo_y_casos_invalidos(tmp_path):
    import hibrido as HB
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    assert _npz(d, HB) == []
    (d / "salida" / "h316.npz").write_bytes(b"esto no es un npz")
    assert "ilegible" in VB.revisar_npz(d, HB, "E")[0]
    assert "sin claves" in (np.savez(d / "salida" / "h316.npz", X=np.zeros((2, HB.n_rasgos()))) or VB.revisar_npz(d, HB, "E")[0])
    assert "mismas filas" in _npz(d, HB, cands=np.zeros((3, 5)), stems=np.asarray(["piano"] * 3))[0]
    assert "no finitos" in _npz(d, HB, X=np.full((1, HB.n_rasgos()), np.inf))[0]
    assert "no existen" in _npz(d, HB, stems=np.asarray(["bajo_inexistente"]))[0]
    assert "vacíos" in _npz(d, HB, stems=np.asarray([" "]))[0]
    assert "no válidos" in _npz(d, HB, cands=np.array([[0.5, 0.1, 69, 1, 0]], float))[0]
    assert "obsoleto" in _npz(d, HB, esquema="OTRO")[0]


def test_banco_vacio_esperadas_y_fallo_de_escritura(tmp_path):
    (tmp_path / "vacio").mkdir()
    assert "sin canciones" in verificar(tmp_path / "vacio").stdout
    cancion(tmp_path / "ajuste", "cancion_1", semilla=1)
    r = verificar(tmp_path / "ajuste", "--esperadas", "ajuste=24")
    assert r.returncode == 1 and "se esperaban 24" in r.stdout
    assert verificar(tmp_path / "ajuste", "--esperadas", "ajuste=-1").returncode == 2
    assert verificar(tmp_path / "ajuste", "--esperadas", "ajuste=1", "ajuste=1").returncode == 2
    assert verificar(tmp_path / "ajuste", "--esperadas", "otro=1").returncode == 1
    r = verificar(tmp_path / "ajuste", "--json", tmp_path / "no_existe" / "informe.json")
    assert r.returncode == 1 and "no se pudo escribir" in r.stdout


def test_stems_con_extension_en_mayusculas(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    sf.write(str(d / "salida" / "stems" / "guitar.WAV"), seno(), SR, format="WAV")
    r = verificar(tmp_path / "a")
    assert r.returncode == 1 and "mayúsculas" in r.stdout


# ----------------------------------------------------------------------------- analisis_final
def _m(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "errores_octava": 0, "duplicados": 0}


BLOQUE = {"propuestas": {"n": 0, "referencias_nuevas": 0, "referencias_perdidas": 0}, "latencia_s": {"lecturas_bp_y_propio": 1.0, "validador": 0.1}}


def _banco_analisis(tmp_path, canciones):
    """canciones: {nombre: (ref_notas, notas_por_sistema, metricas_por_sistema, propuestas)}"""
    b = tmp_path / "test"; nd = tmp_path / "notas" / "test"; nd.mkdir(parents=True)
    res = {}
    for i, (nombre, (ref, notas, met, prop)) in enumerate(canciones.items()):
        cancion(b, nombre, semilla=i + 1, verdad={"verdad": {"piano": ref}})
        (nd / f"{nombre}.json").write_text(json.dumps({"sistemas": notas}))
        res[f"test/{nombre}"] = json.loads(json.dumps(dict(met, **BLOQUE) | ({"propuestas": prop} if prop else {})))   # copia profunda
    return b, res


def test_macro_y_micro_son_distintas_con_tamanos_distintos(tmp_path):
    # A: 90 aciertos y 10 falsas (P 0.90); B: 1 acierto y 9 falsas (P 0.10) -> macro 0.50, micro 91/110
    refA = [[i * 1.0, i + 0.5, 60] for i in range(90)]
    estA = refA + [[i * 1.0 + 0.2, i + 0.5, 70] for i in range(10)]
    refB = [[0.0, 0.5, 60]]
    estB = refB + [[i * 1.0 + 1, i + 1.5, 70] for i in range(9)]
    b, res = _banco_analisis(tmp_path, {
        "cancion_A": (refA, {s: estA for s in AF.SISTEMAS}, {s: _m(90, 10, 0) for s in AF.SISTEMAS}, None),
        "cancion_B": (refB, {s: estB for s in AF.SISTEMAS}, {s: _m(1, 9, 0) for s in AF.SISTEMAS}, None)})
    h = AF.analizar_banco(b, res, tmp_path / "notas", None)["sistemas"]["hibrido"]
    assert h["macro_precision"] == pytest.approx(0.5) and h["micro_precision"] == pytest.approx(91 / 110, abs=1e-4)


def test_propuestas_con_intercambio_no_se_ocultan(tmp_path):
    ref = [[0.1, 0.5, 69]]
    b, res = _banco_analisis(tmp_path, {"cancion_1": (ref, {s: ref for s in AF.SISTEMAS}, {s: _m(1, 0, 0) for s in AF.SISTEMAS},
                                                      {"n": 2, "referencias_nuevas": 1, "referencias_perdidas": 1})})
    p = AF.analizar_banco(b, res, tmp_path / "notas", None)["propuestas"]
    assert (p["que_recuperan_referencias_nuevas"], p["referencias_perdidas_por_desplazamiento"], p["recuperacion_neta"]) == (1, 1, 0)
    assert p["canciones_con_perdidas"] == 1 and p["precision_de_propuestas"] == 0.5


def test_rechaza_resultados_incompletos_o_mal_formados(tmp_path):
    ref = [[0.1, 0.5, 69]]
    ok = (ref, {s: ref for s in AF.SISTEMAS}, {s: _m(1, 0, 0) for s in AF.SISTEMAS}, None)
    b, res = _banco_analisis(tmp_path, {"cancion_1": ok})
    cancion(b, "cancion_2", semilla=99)
    with pytest.raises(AF.ErrorAnalisis, match="sin resultado"):
        AF.analizar_banco(b, res, tmp_path / "notas", None)


@pytest.mark.parametrize("estropear,mensaje", [
    (lambda r, n: r["test/cancion_1"]["propio"].update(fp=-1), "contadores"),
    (lambda r, n: r["test/cancion_1"]["propio"].update(tp=True), "contadores"),
    (lambda r, n: r["test/cancion_1"]["latencia_s"].update(validador=True), "latencia"),
    (lambda r, n: r["test/cancion_1"]["hibrido"].update(fp=1), "no reproducen"),
    (lambda r, n: n.write_text(json.dumps({"sistemas": {**{s: [[0.1, 0.5, 69]] for s in AF.SISTEMAS}, "extra": []}})), "exactamente"),
    (lambda r, n: n.write_text(json.dumps({"sistemas": {s: [[0.5, 0.1, 69]] for s in AF.SISTEMAS}})), "no válida"),
    (lambda r, n: n.write_text(json.dumps([1, 2])), "sistemas"),
])
def test_validaciones_del_analisis(tmp_path, estropear, mensaje):
    ref = [[0.1, 0.5, 69]]
    b, res = _banco_analisis(tmp_path, {"cancion_1": (ref, {s: ref for s in AF.SISTEMAS}, {s: _m(1, 0, 0) for s in AF.SISTEMAS}, None)})
    estropear(res, tmp_path / "notas" / "test" / "cancion_1.json")
    with pytest.raises(AF.ErrorAnalisis, match=mensaje):
        AF.analizar_banco(b, res, tmp_path / "notas", None)


def test_indices_de_emparejar_se_validan():
    assert AF.indices_validos([(0, 1)], 1, 2, "k") == [(0, 1)]
    for malo in ([(1.8, 0)], [(True, 0)], [(5, 0)], [(0, -1)], [(0, 0), (0, 1)]):
        with pytest.raises(AF.ErrorAnalisis):
            AF.indices_validos(malo, 2, 2, "k")


def test_banco_vacio_y_piloto_por_uid(tmp_path):
    (tmp_path / "vacio").mkdir()
    with pytest.raises(AF.ErrorAnalisis, match="no tiene canciones"):
        AF.analizar_banco(tmp_path / "vacio", {}, tmp_path, None)
    b = tmp_path / "principal"; cancion(b, "cancion_vital__Pad_X", uid="vital__Pad_X")
    nd = tmp_path / "notas" / "principal"; nd.mkdir(parents=True)
    (nd / "cancion_vital__Pad_X.json").write_text(json.dumps({"sistemas": {s: [[0.1, 0.5, 69]] for s in AF.SISTEMAS}}))
    res = {"principal/cancion_vital__Pad_X": {s: _m(1, 0, 0) for s in AF.SISTEMAS} | json.loads(json.dumps(BLOQUE))}
    s = AF.analizar_banco(b, res, tmp_path / "notas", {"vital__Pad_X": "Pad"})
    assert s["recall_por_familia"]["Pad"]["hibrido"] == 1.0
    with pytest.raises(AF.ErrorAnalisis, match="mismos clips"):
        AF.analizar_banco(b, res, tmp_path / "notas", {"vital__Pad_X": "Pad", "vital__otro": "Lead"})
    ind = tmp_path / "indice.json"; ind.write_text('{"clips": {"a": {"familia": "Pad"}, "a": {"familia": "Lead"}}}')
    with pytest.raises(AF.ErrorAnalisis, match="ilegible"):
        AF.leer_familias(ind)
    ind.write_text('{"clips": {"a": {"familia": ""}}}')
    with pytest.raises(AF.ErrorAnalisis, match="familia"):
        AF.leer_familias(ind)


def test_informe_no_queda_parcial_si_falla(tmp_path):
    r = subprocess.run([sys.executable, str(AQUI / "analisis_final.py"), "--res", str(tmp_path / "no.json"), "--notas", str(tmp_path),
                        "--bancos", str(tmp_path), "--json", str(tmp_path / "salida.json")], capture_output=True, text=True)
    assert r.returncode == 1 and "DETENIDO" in r.stdout and not (tmp_path / "salida.json").exists()


# ----------------------------------------------------------------------------- rendimiento
def test_minutos_de_audio_contrato(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1, stems={"piano": seno(2.0), "drums": seno(10.0), "bass": np.zeros(SR * 6, np.float32)})
    m, fuente = RE.minutos_audio(d)
    assert "piano" in fuente and m == pytest.approx(2.0 / 60, abs=1e-3)       # ni la batería ni el stem en silencio
    sf.write(str(d / "cancion_1.wav"), seno(4.0), SR)
    assert RE.minutos_audio(d)[1] == "cancion_1.wav"
    sf.write(str(d / "cancion_1.mp3"), seno(4.0), SR, format="MP3") if "MP3" in sf.available_formats() else (d / "cancion_1.mp3").write_bytes(b"x")
    with pytest.raises(ValueError, match="ambiguo"):
        RE.minutos_audio(d)
    sf.write(str(d / "mezcla.wav"), seno(3.0), SR)
    assert RE.minutos_audio(d) == (pytest.approx(3.0 / 60, abs=1e-3), "mezcla.wav")


def test_orden_reproducible_y_resumen_de_mediciones():
    assert RE.ordenes(3, 316) == RE.ordenes(3, 316) and all(sorted(o) == sorted(RE.SISTEMAS) for o in RE.ordenes(3, 316))
    assert RE.ordenes(5, 1) != RE.ordenes(5, 2)
    f = RE.resumir_mediciones([{"inferencia_s": 3.0}, {"inferencia_s": 1.0}, {"inferencia_s": 2.0}])
    assert f["inferencia_s"] == {"mediana": 2.0, "min": 1.0, "max": 3.0, "n": 3}


def test_stems_distintos_entre_sistemas_detiene():
    assert RE.comprobar_mismos_stems({"a#0": ["x.wav"], "b#0": ["x.wav"]}) == ["x.wav"]
    with pytest.raises(ValueError, match="mismos stems"):
        RE.comprobar_mismos_stems({"a#0": ["x.wav"], "b#0": ["x.wav", "y.wav"]})


def test_memoria_es_pico_o_none_nunca_la_actual(monkeypatch):
    v, metodo = RE.memoria_pico_mb("Linux")
    assert v > 0 and "ru_maxrss" in metodo
    import builtins
    real = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", lambda n, *a, **k: (_ for _ in ()).throw(ImportError()) if n == "psutil" else real(n, *a, **k))
    assert RE.memoria_pico_mb("Windows") == (None, "psutil no instalado (necesario en Windows)")


def test_repeticiones_cero_y_modelo_inexistente_se_rechazan(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    base = [sys.executable, str(AQUI / "rendimiento.py"), str(d), "--json", str(tmp_path / "r.json")]
    m = tmp_path / "m.joblib"; m.write_bytes(b"x")
    assert subprocess.run(base + ["--modelo", str(m), "--repeticiones", "0"], capture_output=True).returncode == 2
    assert subprocess.run(base + ["--modelo", str(tmp_path / "no.joblib")], capture_output=True).returncode == 2


def test_carpeta_temporal_se_borra_si_falla_el_hibrido(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    (d / "verdad.json").unlink()                                          # el híbrido fallará al copiar la verdad
    tmpdir = tmp_path / "tmp"; tmpdir.mkdir()
    codigo = RE.HIJO % {"raiz": str(RE.RAIZ), "aqui": str(RE.AQUI)}
    r = subprocess.run([sys.executable, "-c", codigo, "hibrido", str(d), "nada"], capture_output=True, text=True,
                       env=dict(os.environ, TMPDIR=str(tmpdir)))
    assert r.returncode != 0 and list(tmpdir.iterdir()) == []


def test_vram_figura_como_no_disponible():
    assert "no disponible" in RE.__doc__ and "nunca 0" in RE.__doc__
