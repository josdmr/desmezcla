"""Pruebas de verificar_bancos.py, analisis_final.py y rendimiento.py (datos sintéticos mínimos)."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(AQUI.parents[1])); sys.path.insert(0, str(AQUI.parents[1] / "pruebas"))
import analisis_final as AF  # noqa: E402
import rendimiento as RE  # noqa: E402
import verificar_bancos as VB  # noqa: E402

SR = 22050


def seno(dur=1.0, f=440.0, amp=0.1):
    t = np.arange(int(dur * SR)) / SR
    return (amp * np.sin(2 * np.pi * f * t)).astype(np.float32)


def cancion(banco: Path, nombre, semilla=None, uid=None, stems=None, lb=True):
    d = banco / nombre; (d / "salida" / "stems").mkdir(parents=True)
    v = {"verdad": {"piano": [[0.1, 0.5, 69]]}}
    if semilla is not None: v["semilla"] = semilla
    if uid is not None: v["uid"] = uid
    (d / "verdad.json").write_text(json.dumps(v))
    for st, y in (stems or {"piano": seno()}).items():
        sf.write(str(d / "salida" / "stems" / f"{st}.wav"), y, SR)
    if lb:
        (d / "salida" / "linea_base.json").write_text(json.dumps({st: {"cat": "piano", "bp": [[0.1, 0.5, 69, 90]], "propio": []}
                                                                  for st in (stems or {"piano": 0})}))
    return d


def verificar(*args):
    return subprocess.run([sys.executable, str(AQUI / "verificar_bancos.py"), *map(str, args)], capture_output=True, text=True)


# ----------------------------------------------------------------------------- verificar_bancos
def test_stem_en_silencio_total_o_no_finito_no_pasa(tmp_path):
    assert VB.revisar_audio(Path(sf.write(str(tmp_path / "ok.wav"), seno(), SR) or tmp_path / "ok.wav")) is None
    sf.write(str(tmp_path / "cero.wav"), np.zeros(SR, np.float32), SR)
    assert "cero" in VB.revisar_audio(tmp_path / "cero.wav")
    y = seno(); y[100] = np.nan
    sf.write(str(tmp_path / "nan.wav"), y, SR, subtype="FLOAT")
    assert "no finitas" in VB.revisar_audio(tmp_path / "nan.wav")
    sf.write(str(tmp_path / "flojo.wav"), seno(amp=1e-4), SR)          # muy flojo pero legítimo: pasa
    assert VB.revisar_audio(tmp_path / "flojo.wav") is None


def test_semilla_y_uid_se_comprueban_por_separado(tmp_path):
    cancion(tmp_path / "a", "cancion_1", semilla=7, uid="x")
    cancion(tmp_path / "b", "cancion_1", semilla=8, uid="x")            # misma uid, distinta semilla: fuga
    r = verificar(tmp_path / "a", tmp_path / "b")
    assert r.returncode == 1 and "uid x" in r.stdout
    cancion(tmp_path / "c", "cancion_9", semilla=1)
    cancion(tmp_path / "d", "cancion_9", semilla=2)                     # mismo nombre de carpeta, partituras distintas: bien
    assert verificar(tmp_path / "c", tmp_path / "d").returncode == 0


def test_linea_base_con_entradas_de_mas_o_notas_malas(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    lb = json.loads((d / "salida" / "linea_base.json").read_text()); lb["fantasma"] = {"cat": "x", "bp": [], "propio": []}
    (d / "salida" / "linea_base.json").write_text(json.dumps(lb))
    assert any("sobran" in x for x in VB.revisar_linea_base(d / "salida" / "linea_base.json", {"piano"}))
    lb = {"piano": {"cat": "piano", "bp": [[0.5, 0.1, 69, 90]], "propio": []}}       # fin antes que inicio
    (d / "salida" / "linea_base.json").write_text(json.dumps(lb))
    assert any("no válidas" in x for x in VB.revisar_linea_base(d / "salida" / "linea_base.json", {"piano"}))


def test_npz_dañado_o_incompleto_se_registra_sin_detener(tmp_path):
    import hibrido as HB
    d = cancion(tmp_path / "a", "cancion_1", semilla=1)
    (d / "salida" / "h316.npz").write_bytes(b"esto no es un npz")
    assert "ilegible" in VB.revisar_npz(d, HB, "E")[0]
    np.savez(d / "salida" / "h316.npz", X=np.zeros((2, HB.n_rasgos())))
    assert "sin claves" in VB.revisar_npz(d, HB, "E")[0]
    np.savez(d / "salida" / "h316.npz", X=np.zeros((2, HB.n_rasgos())), cands=np.zeros((3, 5)), stems=np.asarray(["piano"] * 3),
             esquema="E", huellas="{}")
    assert "mismas filas" in VB.revisar_npz(d, HB, "E")[0]


def test_numero_de_canciones_esperado(tmp_path):
    cancion(tmp_path / "ajuste", "cancion_1", semilla=1)
    r = verificar(tmp_path / "ajuste", "--esperadas", "ajuste=24")
    assert r.returncode == 1 and "se esperaban 24" in r.stdout


# ----------------------------------------------------------------------------- analisis_final
def _m(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "errores_octava": 0, "duplicados": 0}


def _preparar(tmp_path, notas_hib):
    b = tmp_path / "test"; d = cancion(b, "cancion_1", semilla=1)
    notas = {"basic_pitch": [[0.1, 0.5, 69]], "propio": [[0.1, 0.5, 69]], "hibrido": notas_hib}
    nd = tmp_path / "notas" / "test"; nd.mkdir(parents=True)
    (nd / "cancion_1.json").write_text(json.dumps({"sistemas": notas}))
    return b, d


def test_analisis_rechaza_canciones_sin_resultado(tmp_path):
    b, _ = _preparar(tmp_path, [[0.1, 0.5, 69]])
    cancion(b, "cancion_2", semilla=2)
    res = {"test/cancion_1": {s: _m(1, 0, 0) for s in AF.SISTEMAS} | {"propuestas": {"n": 0, "referencias_nuevas": 0, "referencias_perdidas": 0},
                                                                       "latencia_s": {"lecturas_bp_y_propio": 1.0, "validador": 0.1}}}
    with pytest.raises(AF.ErrorAnalisis, match="sin resultado"):
        AF.analizar_banco(b, res, tmp_path / "notas", None)


def test_analisis_comprueba_que_las_notas_reproducen_las_metricas(tmp_path):
    b, _ = _preparar(tmp_path, [[0.1, 0.5, 69], [1.0, 1.5, 70]])         # el híbrido tiene 1 falsa
    base = {"propuestas": {"n": 1, "referencias_nuevas": 0, "referencias_perdidas": 0}, "latencia_s": {"lecturas_bp_y_propio": 1.0, "validador": 0.1}}
    res = {"test/cancion_1": {"basic_pitch": _m(1, 0, 0), "propio": _m(1, 0, 0), "hibrido": _m(1, 0, 0)} | base}   # dice 0 falsas
    with pytest.raises(AF.ErrorAnalisis, match="no reproducen"):
        AF.analizar_banco(b, res, tmp_path / "notas", None)
    res["test/cancion_1"]["hibrido"] = _m(1, 1, 0)
    s = AF.analizar_banco(b, res, tmp_path / "notas", None)
    assert s["sistemas"]["hibrido"]["macro_precision"] == 0.5 and s["sistemas"]["hibrido"]["macro_recall"] == 1.0
    assert s["propuestas"]["precision_de_propuestas"] == 0.0 and s["propuestas"]["recuperacion_neta"] == 0


def test_analisis_rechaza_contadores_negativos_y_clip_sin_indice(tmp_path):
    b, _ = _preparar(tmp_path, [[0.1, 0.5, 69]])
    base = {"propuestas": {"n": 0, "referencias_nuevas": 0, "referencias_perdidas": 0}, "latencia_s": {"lecturas_bp_y_propio": 1.0, "validador": 0.1}}
    res = {"test/cancion_1": {s: _m(1, 0, 0) for s in AF.SISTEMAS} | base}
    res["test/cancion_1"]["propio"]["fp"] = -1
    with pytest.raises(AF.ErrorAnalisis, match="contadores"):
        AF.analizar_banco(b, res, tmp_path / "notas", None)
    res["test/cancion_1"]["propio"]["fp"] = 0
    with pytest.raises(AF.ErrorAnalisis, match="índice del piloto"):
        AF.analizar_banco(b, res, tmp_path / "notas", {"otro_clip": "Pad"})


def test_familia_del_piloto_se_relaciona_por_uid(tmp_path):
    b = tmp_path / "principal"; cancion(b, "cancion_vital__Pad_X", uid="vital__Pad_X")
    nd = tmp_path / "notas" / "principal"; nd.mkdir(parents=True)
    (nd / "cancion_vital__Pad_X.json").write_text(json.dumps({"sistemas": {s: [[0.1, 0.5, 69]] for s in AF.SISTEMAS}}))
    res = {"principal/cancion_vital__Pad_X": {s: _m(1, 0, 0) for s in AF.SISTEMAS} | {
        "propuestas": {"n": 0, "referencias_nuevas": 0, "referencias_perdidas": 0}, "latencia_s": {"lecturas_bp_y_propio": 1.0, "validador": 0.1}}}
    s = AF.analizar_banco(b, res, tmp_path / "notas", {"vital__Pad_X": "Pad"})
    assert s["recall_por_familia"]["Pad"]["hibrido"] == 1.0


# ----------------------------------------------------------------------------- rendimiento
def test_minutos_de_audio_usan_la_mezcla_si_existe(tmp_path):
    d = cancion(tmp_path / "a", "cancion_1", semilla=1, stems={"piano": seno(2.0), "drums": seno(10.0)})
    m, fuente = RE.minutos_audio(d)
    assert fuente.startswith("stem piano") and m == pytest.approx(2.0 / 60, abs=1e-3)   # la batería larga no cuenta
    sf.write(str(d / "mezcla.wav"), seno(3.0), SR)
    m, fuente = RE.minutos_audio(d)
    assert fuente == "mezcla.wav" and m == pytest.approx(3.0 / 60, abs=1e-3)
