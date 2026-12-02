"""Pruebas de comun_316.py, verificar_bancos.py, analisis_final.py y rendimiento.py (datos sintéticos mínimos)."""
import json
import os
import platform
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
    """Canción mínima. Con semilla (contrato de pruebas/generar*.py) o uid (contrato del piloto)."""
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
                                                                  for st in stems if not st.lower().startswith("drums")}))
    return d


def verificar(*args):
    return subprocess.run([sys.executable, str(AQUI / "verificar_bancos.py"), *map(str, args)], capture_output=True, text=True)


# ----------------------------------------------------------------------------- comun_316
def test_notas_validas_e_invalidas():
    assert CO.error_nota([0.1, 0.5, 69]) is None and CO.error_nota([0.1, 0.5, 69, 90]) is None
    for mala in ([0.1, 0.5], [0.1, 0.5, 69, 90, 1], [-0.1, 0.5, 69], [0.5, 0.5, 69], [0.1, 0.5, 69.5], [0.1, 0.5, 128],
                 [0.1, float("inf"), 69], [True, 0.5, 69], "x", [0.1, 0.5, 69, 200]):
        assert CO.error_nota(mala) is not None, mala
    assert CO.error_nota([0.1, 0.5, 69], con_velocity=True) is not None
    assert CO.error_nota([0.1, 0.5, 69, 90], con_velocity=False) is not None
    assert CO.error_nota([0.1, 0.5, 69], tolerancia_inicio=-0.1) == "tolerancia de inicio no válida"
    assert CO.error_nota([0.1, 0.5, 69], con_velocity="sí") == "modo con_velocity no válido"


def test_identidad_contrato_real():
    base = {"verdad": {"piano": [[0.1, 0.5, 69]]}}
    assert CO.validar_verdad(dict(base, semilla=7300)) == [] and CO.validar_verdad(dict(base, uid="vital__x")) == []
    assert any("sin identidad" in e for e in CO.validar_verdad(base))
    for campo, malo in (("semilla", []), ("semilla", {}), ("semilla", True), ("semilla", "7300"), ("semilla", 7.5),
                        ("uid", []), ("uid", {"a": 1}), ("uid", True), ("uid", ""), ("uid", 5)):
        assert CO.validar_verdad(dict(base, **{campo: malo})), (campo, malo)


def test_verdad_estructura_categorias_y_avisos(tmp_path):
    for mala in ([], {"verdad": []}, {"verdad": {"drums_1": [[0.1, 0.5, 36]]}, "semilla": 1}, {"verdad": {"piano": 5}, "semilla": 1},
                 {"verdad": {"drums": [[0.1, 0.5, 36]]}, "semilla": 1}):
        assert CO.validar_verdad(mala), mala
    v = {"verdad": {"piano": [], "guitar": [[0.1, 0.5, 60]]}, "semilla": 1}
    assert CO.validar_verdad(v) == [] and CO.categorias_vacias(v) == ["piano"]
    assert CO.es_bateria("drums") and CO.es_bateria("Drums") and not CO.es_bateria("drums_1")
    f = tmp_path / "v.json"; f.write_text('{"verdad": {"piano": [[0.1, 0.5, 69]]}, "semilla": 1, "semilla": 2}')
    with pytest.raises(ValueError, match="repetida"):
        CO.leer_json(f)


def test_inicio_negativo_minimo_se_tolera_y_se_cuenta_solo_en_verdad_valida():
    v = {"verdad": {"piano": [[-0.0028, 0.85, 60], [0.1, 0.5, 64]]}, "semilla": 1}
    assert CO.validar_verdad(v) == [] and CO.inicios_negativos_tolerados(v) == 1
    assert CO.validar_verdad({"verdad": {"piano": [[-0.02, 0.85, 60]]}, "semilla": 1})
    assert CO.error_nota([-0.0028, 0.85, 60]) is not None
    with pytest.raises(ValueError):
        CO.inicios_negativos_tolerados({"verdad": {"piano": "roto"}, "semilla": 1})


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
    sf.write(str(tmp_path / "estereo.wav"), np.stack([seno(), seno()], 1), SR)
    assert VB.revisar_audio(tmp_path / "estereo.wav") is None
    (tmp_path / "roto.wav").write_bytes(b"RIFF0000WAVEbasura")
    assert "no se puede leer" in VB.revisar_audio(tmp_path / "roto.wav")


def test_identidades_repetidas(tmp_path):
    cancion(tmp_path / "a", "cancion_1", semilla=7)
    cancion(tmp_path / "b", "cancion_1", semilla=7)
    assert verificar(tmp_path / "a", tmp_path / "b").returncode == 1
    cancion(tmp_path / "u", "cancion_1", uid="x"); cancion(tmp_path / "u", "cancion_2", uid="x")
    assert "uid 'x' repetido" in verificar(tmp_path / "u").stdout
    cancion(tmp_path / "s", "cancion_1", semilla=5); cancion(tmp_path / "s", "cancion_2", semilla=5)
    assert "semilla 5 repetido" in verificar(tmp_path / "s").stdout
    cancion(tmp_path / "f", "cancion_9", semilla=1); cancion(tmp_path / "g", "cancion_9", semilla=2)
    assert verificar(tmp_path / "f", tmp_path / "g").returncode == 0
    cancion(tmp_path / "n", "cancion_1", verdad={"verdad": {"piano": [[0.1, 0.5, 69]]}})
    assert "sin identidad" in verificar(tmp_path / "n").stdout


def test_misma_particion_solo_bancos_autorizados_y_mismo_material(tmp_path):
    cancion(tmp_path / "principal", "cancion_vital__x", uid="vital__x")
    cancion(tmp_path / "principal+octavas", "cancion_vital__x", uid="vital__x")
    cancion(tmp_path / "otro", "cancion_vital__x", uid="vital__x", stems={"piano": seno(f=500)})
    p, o, x = tmp_path / "principal", tmp_path / "principal+octavas", tmp_path / "otro"
    assert verificar(p, o).returncode == 1
    assert verificar(p, o, "--misma-particion", "principal", "principal+octavas").returncode == 0
    r = verificar(p, x, "--misma-particion", "principal", "otro")
    assert r.returncode == 1 and "repetido" in r.stdout
    assert verificar(p, o, x, "--misma-particion", "principal", "principal+octavas").returncode == 1
    assert verificar(p, o, "--misma-particion", "principal").returncode == 2
    assert verificar(p, "--misma-particion", "principal", "inexistente").returncode == 2


def test_stems_de_bateria_no_estandar_y_extensiones(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1, stems={"piano": seno(), "drums_1": seno(f=100)})
    mel, bat, err = VB.clasificar_stems(d / "salida" / "stems")
    assert [p.name for p in mel] == ["piano.wav"] and bat == [] and any("drums_1.wav" in e for e in err)
    r = verificar(tmp_path / "a")
    assert r.returncode == 1 and "no estándar" in r.stdout and "sobran" not in r.stdout
    d2 = cancion(tmp_path / "b", "cancion_1", semilla=2)
    for ext in ("WAV", "Wav"):
        sf.write(str(d2 / "salida" / "stems" / f"guitar_{ext}.{ext}"), seno(), SR, format="WAV")
    _, _, err = VB.clasificar_stems(d2 / "salida" / "stems")
    assert len(err) == 2 and all("solo lee «.wav»" in e for e in err)


def test_linea_base_estructura_categoria_silencio_y_notas(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    f = d / "salida" / "linea_base.json"
    def con(x):
        f.write_text(json.dumps(x)); return VB.revisar_linea_base(f, {"piano"})
    ok = {"cat": "piano", "bp": [], "propio": []}
    assert con({"piano": ok}) == [] and con({"piano": dict(ok, silencio=False)}) == []
    assert any("sobran" in e for e in con({"piano": ok, "fantasma": ok}))
    assert any("categoría" in e for e in con({"piano": dict(ok, cat="drums")}))
    assert any("categoría" in e for e in con({"piano": dict(ok, cat="sintetizador")}))
    assert any("no válidas" in e for e in con({"piano": dict(ok, bp=[[0.5, 0.1, 69, 90]])}))
    assert any("no válidas" in e for e in con({"piano": dict(ok, bp=[[0.1, 0.5, 69]])}))
    assert any("no es booleano" in e for e in con({"piano": dict(ok, silencio="false")}))
    assert any("silencio pero con notas" in e for e in con({"piano": dict(ok, bp=[[0.1, 0.5, 69, 90]], silencio=True)}))
    f.write_text('{"piano": 1, "piano": 2}')
    assert "ilegible" in VB.revisar_linea_base(f, {"piano"})[0]


def test_sin_verdad_se_siguen_revisando_stems_y_linea_base(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1, stems={"piano": np.zeros(SR, np.float32)})
    (d / "verdad.json").unlink(); (d / "salida" / "linea_base.json").unlink()
    r = verificar(tmp_path / "a")
    assert "verdad.json" in r.stdout and "todas las muestras son cero" in r.stdout and "falta linea_base.json" in r.stdout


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
    errores = VB.revisar_npz(d, HB, "E")
    assert errores and "ilegible" in errores[0]
    np.savez(d / "salida" / "h316.npz", X=np.zeros((2, HB.n_rasgos())))
    errores = VB.revisar_npz(d, HB, "E")
    assert errores and "sin claves" in errores[0]
    for k, esperado in ((dict(cands=np.zeros((3, 5)), stems=np.asarray(["piano"] * 3)), "mismas filas"),
                        (dict(X=np.zeros((0, HB.n_rasgos())), cands=np.zeros((0, 5)), stems=np.asarray([], dtype=str)), "sin candidatas"),
                        (dict(X=np.full((1, HB.n_rasgos()), np.inf)), "no finitos"),
                        (dict(stems=np.asarray(["bajo_inexistente"])), "no existen"),
                        (dict(stems=np.asarray([" "])), "vacíos"),
                        (dict(cands=np.array([[0.5, 0.1, 69, 1, 0]], float)), "no válidos"),
                        (dict(esquema="OTRO"), "obsoleto")):
        errores = _npz(d, HB, **k)
        assert errores and esperado in errores[0], (esperado, errores)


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


def test_sin_rasgos_no_importa_hibrido(tmp_path):
    cancion(tmp_path / "a", "cancion_1", semilla=1)
    codigo = (f"import sys, runpy; sys.argv=['v', {str(tmp_path / 'a')!r}]\n"
              f"try:\n    runpy.run_path({str(AQUI / 'verificar_bancos.py')!r}, run_name='__main__')\n"
              f"except SystemExit:\n    pass\nprint('HIBRIDO_CARGADO', 'hibrido' in sys.modules)")
    r = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert "HIBRIDO_CARGADO False" in r.stdout


# ----------------------------------------------------------------------------- analisis_final
def _m(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "errores_octava": 0, "duplicados": 0}


BLOQUE = {"propuestas": {"n": 0, "referencias_nuevas": 0, "referencias_perdidas": 0}, "latencia_s": {"lecturas_bp_y_propio": 1.0, "validador": 0.1}}


def _banco_analisis(tmp_path, canciones):
    b = tmp_path / "test"; nd = tmp_path / "notas" / "test"; nd.mkdir(parents=True)
    res = {}
    for i, (nombre, (ref, notas, met, prop)) in enumerate(canciones.items()):
        cancion(b, nombre, semilla=i + 1, verdad={"verdad": {"piano": ref}})
        (nd / f"{nombre}.json").write_text(json.dumps({"sistemas": notas}))
        res[f"test/{nombre}"] = json.loads(json.dumps(dict(met, **BLOQUE) | ({"propuestas": prop} if prop else {})))
    return b, res


def test_macro_y_micro_son_distintas_con_tamanos_distintos(tmp_path):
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


def test_rechaza_resultados_incompletos(tmp_path):
    ref = [[0.1, 0.5, 69]]
    b, res = _banco_analisis(tmp_path, {"cancion_1": (ref, {s: ref for s in AF.SISTEMAS}, {s: _m(1, 0, 0) for s in AF.SISTEMAS}, None)})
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
    (lambda r, n: n.write_text(json.dumps({"sistemas": {s: [[0.1, 0.5, 69, 90]] for s in AF.SISTEMAS}})), "no válida"),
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
    assert AF.indices_validos([(np.int64(0), np.int64(1))], 1, 2, "k") == [(0, 1)]
    for malo in ([(1.8, 0)], [(True, 0)], [(5, 0)], [(0, -1)], [(0, 0), (0, 1)], [(0,)]):
        with pytest.raises(AF.ErrorAnalisis):
            AF.indices_validos(malo, 2, 2, "k")


def test_identidades_entre_bancos_en_el_analisis(tmp_path):
    cancion(tmp_path / "a", "cancion_1", semilla=7); cancion(tmp_path / "b", "cancion_2", semilla=7)
    with pytest.raises(AF.ErrorAnalisis, match="repetido"):
        AF.comprobar_identidades([tmp_path / "a", tmp_path / "b"])
    cancion(tmp_path / "p", "cancion_x", uid="x"); cancion(tmp_path / "q", "cancion_x", uid="x")
    AF.comprobar_identidades([tmp_path / "p", tmp_path / "q"], ("p", "q"))
    with pytest.raises(AF.ErrorAnalisis):
        AF.comprobar_identidades([tmp_path / "p", tmp_path / "q"])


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
    m, fuente, aprox = RE.minutos_audio(d)
    assert "piano" in fuente and aprox and m == pytest.approx(2.0 / 60, abs=1e-3)
    sf.write(str(d / "cancion_1.wav"), seno(4.0), SR)
    assert RE.minutos_audio(d)[1:] == ("cancion_1.wav", False)


def test_minutos_detecta_contrato_ambiguo_sin_leer_mp3(tmp_path):
    """Solo comprueba la detección de ambigüedad (.wav y .mp3 con el nombre de la carpeta); NO prueba leer MP3 reales."""
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    sf.write(str(d / "cancion_1.wav"), seno(4.0), SR); (d / "cancion_1.mp3").write_bytes(b"x")
    with pytest.raises(ValueError, match="ambiguo"):
        RE.minutos_audio(d)
    sf.write(str(d / "mezcla.wav"), seno(3.0), SR)
    assert RE.minutos_audio(d) == (pytest.approx(3.0 / 60, abs=1e-3), "mezcla.wav", False)


def test_orden_reproducible_y_resumen_de_mediciones():
    assert RE.ordenes(3, 316) == RE.ordenes(3, 316) and all(sorted(o) == sorted(RE.SISTEMAS) for o in RE.ordenes(3, 316))
    assert RE.ordenes(5, 1) != RE.ordenes(5, 2)
    f = RE.resumir_mediciones([{"inferencia_s": 3.0}, {"inferencia_s": 1.0}, {"inferencia_s": 2.0}])
    assert f["inferencia_s"] == {"mediana": 2.0, "min": 1.0, "max": 3.0, "n": 3}


def test_fila_de_sistema_pipeline_vram_y_metodo_de_memoria():
    ms = [{"inferencia_s": 2.0, "decision_total_s": 1.0, "pipeline_total_s": 3.0, "memoria_pico_MB": None, "memoria_metodo": "x"}] * 3
    f = RE.fila_sistema("hibrido", ms, 0.5, True)
    assert f["pipeline_total_s"]["mediana"] == 3.0 and f["pipeline_s_por_minuto_audio"] == 6.0 and f["por_minuto_es_aproximado"]
    assert f["vram"].startswith("no disponible") and f["memoria_pico_MB"] is None
    assert "incluye" in RE.fila_sistema("propio", ms, 0.5, False)["alcance"].lower()
    with pytest.raises(ValueError, match="métodos distintos"):
        RE.metodo_unico([{"memoria_metodo": "a"}, {"memoria_metodo": "b"}])


def test_extraer_resultado_exige_exactamente_uno():
    assert RE.extraer_resultado('ruido\n@@RESULTADO@@{"a": 1}\n') == {"a": 1}
    for salida in ("nada", '@@RESULTADO@@{"a": 1}\n@@RESULTADO@@{"a": 2}'):
        with pytest.raises(RuntimeError):
            RE.extraer_resultado(salida)


def test_stems_distintos_y_cancion_sin_stems_procesables(tmp_path):
    assert RE.comprobar_mismos_stems({"a#0": ["x.wav"], "b#0": ["x.wav"]}) == ["x.wav"]
    with pytest.raises(ValueError, match="mismos stems"):
        RE.comprobar_mismos_stems({"a#0": ["x.wav"], "b#0": ["x.wav", "y.wav"]})
    d = cancion(tmp_path / "a", "cancion_1", semilla=1, stems={"piano": np.zeros(SR, np.float32), "drums": seno()})
    with pytest.raises(ValueError, match="ningún stem procesable"):
        RE.medir_cancion(d, "m", 1, 316, "")


def test_huella_del_modelo(tmp_path):
    import joblib
    f = tmp_path / "m.joblib"; joblib.dump({"esquema": "E", "u_alta": 0.5, "u_baja": 0.3}, f)
    h = RE.huella_modelo(f)
    assert len(h["sha256"]) == 64 and (h["esquema"], h["u_alta"], h["u_baja"]) == ("E", 0.5, 0.3)
    joblib.dump({"esquema": "E", "u_alta": 0.6, "u_baja": 0.3}, f)
    assert RE.huella_modelo(f)["sha256"] != h["sha256"]


def test_categoria_igual_que_hibrido():
    import hibrido as HB
    for st in ("bass", "bass_2", "other_1", "vocals", "piano", "guitar_3", "raro"):
        assert RE.categoria_de(st) == HB.cat_de(st)


@pytest.mark.skipif(platform.system() != "Linux", reason="ru_maxrss en KB solo en Linux")
def test_memoria_pico_linux():
    v, metodo = RE.memoria_pico_mb("Linux")
    assert v > 0 and "ru_maxrss" in metodo


def test_memoria_windows_sin_psutil_es_none(monkeypatch):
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
    (d / "verdad.json").unlink()
    tmpdir = tmp_path / "tmp"; tmpdir.mkdir()
    codigo = RE.HIJO % {"raiz": str(RE.RAIZ), "aqui": str(RE.AQUI)}
    r = subprocess.run([sys.executable, "-c", codigo, "hibrido", str(d), "nada"], capture_output=True, text=True,
                       env=dict(os.environ, TMPDIR=str(tmpdir)))
    assert r.returncode != 0 and list(tmpdir.iterdir()) == []


def test_basic_pitch_no_carga_los_modulos_de_los_otros_sistemas(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1, stems={"piano": seno(1.5)})
    codigo = RE.HIJO % {"raiz": str(RE.RAIZ), "aqui": str(RE.AQUI)}
    r = subprocess.run([sys.executable, "-c", codigo, "basic_pitch", str(d), "nada"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-500:]
    m = RE.extraer_resultado(r.stdout)
    assert m["modulos_otros_sistemas_cargados"] == [] and m["pipeline_total_s"] == m["inferencia_s"]
