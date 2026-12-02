"""Pruebas de las herramientas experimentales 3.16 (experimentos_piloto.py e hibrido.py), con datos sintéticos mínimos."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

AQUI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(AQUI.parents[1])); sys.path.insert(0, str(AQUI.parents[1] / "pruebas"))
import experimentos_piloto as EP  # noqa: E402
import hibrido as HB  # noqa: E402

SR = 44100


def tono(notas, dur=3.0, sr=SR, ataque=0.005, amp=0.2):
    """Senos con envolvente de ataque lineal: notas = [(inicio, fin, midi)]."""
    t = np.arange(int(dur * sr)) / sr
    y = np.zeros_like(t)
    for s, e, p in notas:
        f = 440 * 2 ** ((p - 69) / 12)
        m = (t >= s) & (t < e)
        env = np.clip((t[m] - s) / max(ataque, 1e-4), 0, 1)
        y[m] += amp * env * np.sin(2 * np.pi * f * (t[m] - s))
    return np.stack([y, y], 1).astype(np.float32)


def banco(tmp, nombre, clips, indice_programas=None):
    """clips: {clip: (notas_principal, capas_por_nota, familia, preset, escenario, audio_notas[, preset_capas])}."""
    b = tmp / nombre
    (b / "audio").mkdir(parents=True); (b / "etiquetas").mkdir()
    for clip, datos in clips.items():
        notas, capas, familia, preset, esc, audio_notas = datos[:6]
        pc = datos[6] if len(datos) > 6 else {"capas": []}
        sf.write(str(b / "audio" / f"{clip}.wav"), tono(audio_notas), SR)
        et = {"clip": clip, "escenario": esc, "familia": familia, "preset": preset, "preset_capas": pc,
              "notas": [{"inicio": s, "fin": e, "altura_principal": p, "nota_midi": p,
                         "capas": [{"altura": p, "clase": "A_principal"}] + capas.get(i, [])} for i, (s, e, p) in enumerate(notas)]}
        (b / "etiquetas" / f"{clip}.json").write_text(json.dumps(et), encoding="utf-8")
    if indice_programas:
        (b / "indice.json").write_text(json.dumps({"clips": [{"clip": c, "programa": p} for c, p in indice_programas.items()]}))
    return b


UNA = [(0.2, 1.0, 60)]


# ----------------------------------------------------------------------------- experimentos_piloto: integridad
def test_colision_de_nombres_entre_bancos(tmp_path):
    v = banco(tmp_path, "v", {"mismo": (UNA, {}, "Lead", "a.vital", "melodia", UNA)})
    f = banco(tmp_path, "f", {"mismo": ([(0.2, 1.0, 67)], {}, "Piano", "GM 0", "melodia", [(0.2, 1.0, 67)])})
    indice = EP.preparar({"vital": v, "fluidsynth": f}, tmp_path / "out")
    assert set(indice) == {"vital__mismo", "fluidsynth__mismo"}
    o1 = json.loads((tmp_path / "out/principal/cancion_vital__mismo/origen.json").read_text())
    o2 = json.loads((tmp_path / "out/principal/cancion_fluidsynth__mismo/origen.json").read_text())
    assert o1["md5_audio"] != o2["md5_audio"] and (o1["banco"], o2["banco"]) == ("vital", "fluidsynth")
    v1 = json.loads((tmp_path / "out/principal/cancion_vital__mismo/verdad.json").read_text())
    assert v1["verdad"]["other"][0][2] == 60


def test_no_reutiliza_si_cambia_el_audio(tmp_path):
    v = banco(tmp_path, "v", {"c": (UNA, {}, "Lead", "a.vital", "melodia", UNA)})
    EP.preparar({"vital": v}, tmp_path / "out")
    sf.write(str(v / "audio" / "c.wav"), tono([(0.2, 1.0, 72)]), SR)
    with pytest.raises(ValueError, match="otro origen"):
        EP.preparar({"vital": v}, tmp_path / "out")


def test_no_reutiliza_si_cambian_las_etiquetas_con_el_mismo_audio(tmp_path):
    v = banco(tmp_path, "v", {"c": (UNA, {}, "Lead", "a.vital", "melodia", UNA)})
    EP.preparar({"vital": v}, tmp_path / "out")
    et = json.loads((v / "etiquetas" / "c.json").read_text()); et["notas"][0]["fin"] = 0.9
    (v / "etiquetas" / "c.json").write_text(json.dumps(et))
    with pytest.raises(ValueError, match="otro origen"):
        EP.preparar({"vital": v}, tmp_path / "out")


def test_falta_un_audio_detiene_la_preparacion(tmp_path):
    v = banco(tmp_path, "v", {"c": (UNA, {}, "Lead", "a.vital", "melodia", UNA)})
    (v / "audio" / "c.wav").unlink()
    with pytest.raises(ValueError, match="sin audio"):
        EP.preparar({"vital": v}, tmp_path / "out")


def test_banco_sin_carpetas_o_etiqueta_mal_nombrada(tmp_path):
    with pytest.raises(ValueError, match="no tiene la carpeta"):
        EP.preparar({"vital": tmp_path / "no_existe"}, tmp_path / "out")
    v = banco(tmp_path, "v", {"c": (UNA, {}, "Lead", "a.vital", "melodia", UNA)})
    (v / "etiquetas" / "c.json").rename(v / "etiquetas" / "otro.json")
    with pytest.raises(ValueError, match="no se llama como su clip"):
        EP.preparar({"vital": v}, tmp_path / "out2")


def test_identificador_con_caracteres_peligrosos(tmp_path):
    v = banco(tmp_path, "v", {"c": (UNA, {}, "Lead", "a.vital", "melodia", UNA)})
    et = json.loads((v / "etiquetas" / "c.json").read_text()); et["clip"] = "../c"
    (v / "etiquetas" / "c.json").write_text(json.dumps(et))
    with pytest.raises(ValueError):
        EP.preparar({"vital": v}, tmp_path / "out")


# ----------------------------------------------------------------------------- experimentos_piloto: grupos
def test_acordes_3_5_6_por_alturas_simultaneas():
    tri = [(0, 1, 60), (0, 1, 64), (0, 1, 67)]
    cinco = tri + [(0, 1, 71), (0, 1, 74)]
    seis = cinco + [(0, 1, 77)]
    assert EP.max_simultaneas(tri) == 3 and EP.max_simultaneas(cinco) == 5 and EP.max_simultaneas(seis) == 6
    assert EP.max_simultaneas([(0, 1, 60), (0, 1, 60), (0, 1, 64)]) == 2
    assert EP.max_simultaneas([(0, 1, p) for p in (60, 62)] + [(1, 2, p) for p in (64, 65, 67)]) == 3


def test_barrido_detecta_solapes_breves_que_no_coinciden_con_inicios():
    # 64 empieza a 0.5 y la 60 termina a 0.505: 5 ms de solape, invisible para «inicio + 10 ms»
    notas = [(0.0, 0.505, 60), (0.5, 1.0, 64), (0.0, 1.0, 40)]
    assert EP.max_simultaneas(notas) == 3
    assert EP.intervalo_simultaneo_max([(0.0, 0.505, 36), (0.5, 1.0, 64)]) == 28


def test_grupos_de_acordes_en_preparar(tmp_path):
    seis = [(0.2, 1.2, p) for p in (48, 52, 55, 59, 62, 69)]
    tri = [(0.2, 1.2, p) for p in (60, 64, 67)]
    b = banco(tmp_path, "v", {"seis": (seis, {}, "Pad", "p.vital", "acordes", seis), "tri": (tri, {}, "Pad", "p.vital", "acordes", tri)})
    idx = EP.preparar({"vital": b}, tmp_path / "out")
    assert {"acordes_6", "acordes_5_6"} <= set(idx["vital__seis"]["grupos"]) and "acordes_5" not in idx["vital__seis"]["grupos"]
    assert "acordes_3_4" in idx["vital__tri"]["grupos"] and "acordes_5_6" not in idx["vital__tri"]["grupos"]


def test_intervalos_simultaneos_y_sucesivos_separados():
    sim = [(0, 1, 36), (0, 1, 64)]
    suc = [(0, 0.5, 36), (0.6, 1.0, 64)]
    assert EP.intervalo_simultaneo_max(sim) == 28 and EP.intervalo_sucesivo_max(sim) == 0
    assert EP.intervalo_simultaneo_max(suc) == 0 and EP.intervalo_sucesivo_max(suc) == 28
    pares = [(0, 1, 36), (0, 1, 64), (2, 3, 38), (2, 3, 67)]
    assert EP.intervalo_simultaneo_max(pares) == 29 and EP.intervalo_sucesivo_max(pares) == 0


def test_capas_de_octava_sin_duplicados_relativas_a_su_nota(tmp_path):
    notas = [(0.2, 1.5, 48)]
    capa = {"altura": 60, "clase": "C_capa_de_octava"}
    # «baja»: la capa suena 20 dB por debajo de su nota (audible respecto a su nota aunque lejos del máximo del clip)
    b = tmp_path / "v"; (b / "audio").mkdir(parents=True); (b / "etiquetas").mkdir()
    sf.write(str(b / "audio" / "baja.wav"), tono([(0.2, 1.5, 48)], amp=0.5) + tono([(0.2, 1.5, 60)], amp=0.05), SR)
    sf.write(str(b / "audio" / "muda.wav"), tono(notas), SR)
    for clip, capas in (("baja", [capa, dict(capa)]), ("muda", [capa])):
        et = {"clip": clip, "escenario": "melodia", "familia": "Lead", "preset": "x", "preset_capas": {"capas": []},
              "notas": [{"inicio": 0.2, "fin": 1.5, "altura_principal": 48, "capas": [{"altura": 48, "clase": "A_principal"}] + capas}]}
        (b / "etiquetas" / f"{clip}.json").write_text(json.dumps(et))
    idx = EP.preparar({"vital": b}, tmp_path / "out")
    v = json.loads((tmp_path / "out/principal+octavas/cancion_vital__baja/verdad.json").read_text())
    assert sorted(n[2] for n in v["verdad"]["other"]) == [48, 60]                 # una sola capa aunque venga dos veces
    assert idx["vital__muda"]["capas_octava_incluidas"] == 0 and idx["vital__muda"]["capas_medidas"][0]["audible"] is False
    assert "rel_principal_db" in idx["vital__baja"]["capas_medidas"][0]


def test_segmento_vacio_no_da_nan():
    db = np.zeros((88, 10))
    assert EP.nivel_segmento(db, 60, 5.0, 6.0) is None                            # empieza después del final
    assert EP.nivel_segmento(db, 200, 0.0, 1.0) is None                           # tecla fuera de rango
    assert EP.medir_capa(db, 5.0, 6.0, 72, 60)["audible"] is False


def test_unison_solo_en_vital_y_programa_gm_estructurado(tmp_path):
    pc = {"capas": [{"unison_voces": 7}]}
    v = banco(tmp_path, "v", {"c": (UNA, {}, "Pad", "p.vital", "melodia", UNA, pc)})
    f = banco(tmp_path, "f", {"c": (UNA, {}, "Cuerdas", "texto libre sin número", "melodia", UNA, pc)}, indice_programas={"c": 48})
    idx = EP.preparar({"vital": v, "fluidsynth": f}, tmp_path / "out")
    assert "unison" in idx["vital__c"]["grupos"] and "unison" not in idx["fluidsynth__c"]["grupos"]
    assert "instrumentos_gm_cuerdas_pads" in idx["fluidsynth__c"]["grupos"] and idx["fluidsynth__c"]["programa_gm"] == 48


def test_ataque_medido_distingue_lento_y_rapido_y_guarda_cada_nota():
    import librosa
    r = librosa.resample(tono([(0.2, 1.5, 60)], ataque=0.005)[:, 0], orig_sr=SR, target_sr=22050)
    l = librosa.resample(tono([(0.2, 1.5, 60)], ataque=0.6)[:, 0], orig_sr=SR, target_sr=22050)
    assert EP.ataque_medido(r, [(0.2, 1.5, 60)]) < 0.05 and EP.ataque_medido(l, [(0.2, 1.5, 60)]) > 0.3
    por_nota = EP.ataques_medidos(l, [(0.2, 1.5, 60)])
    assert len(por_nota) == 1 and "subida_s" in por_nota[0]


def test_ataque_no_descarta_una_nota_tras_silencio_aunque_su_ataque_sea_instantaneo():
    import librosa
    y = librosa.resample(tono([(0.3, 1.2, 44)], ataque=0.0001, amp=0.5)[:, 0], orig_sr=SR, target_sr=22050)
    m = EP.ataques_medidos(y, [(0.3, 1.2, 44)])
    assert m and "subida_s" in m[0] and "descartada" not in m[0]


def test_ataque_descarta_notas_con_cola_previa():
    import librosa
    y = librosa.resample(tono([(0.0, 1.2, 50)], ataque=0.005, amp=0.3)[:, 0] + tono([(1.0, 2.0, 62)], ataque=0.3)[:, 0],
                         orig_sr=SR, target_sr=22050)
    # la nota de 1.0 s está aislada en la partitura (la anterior «termina» a 0.8), pero en el audio aún suena la cola
    m = EP.ataques_medidos(y, [(0.0, 0.8, 50), (1.0, 2.0, 62)])
    assert any(x.get("descartada") for x in m if x["inicio"] == 1.0)


# ----------------------------------------------------------------------------- experimentos_piloto: resumir
def _m(tp, fp, fn):
    return {"tp": tp, "fp": fp, "fn": fn, "n_ref": tp + fn, "n_est": tp + fp, "f1": 0.123, "errores_octava": 0, "duplicados": 0}


def _resultado_completo(uids, sistemas, m):
    return {f"{v}/cancion_{u}": {s: m(u) for s in sistemas} for v in EP.VERDADES for u in uids}


def test_resumir_micro_macro_desde_tp_fp_fn(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    (out / "indice.json").write_text(json.dumps({"clips": {"vital__a": {"grupos": ["g"]}, "vital__b": {"grupos": ["g"]}}}))
    res = _resultado_completo(["vital__a", "vital__b"], ["s"], lambda u: _m(90, 10, 10) if u == "vital__a" else _m(1, 1, 1))
    (tmp_path / "r.json").write_text(json.dumps(res))
    o = EP.resumir(out, tmp_path / "r.json", ("s",))["principal"]["g"]["s"]
    assert o["micro_f1"] == pytest.approx(91 / 102, abs=1e-3)
    assert o["macro_f1"] == pytest.approx((0.9 + 0.5) / 2, abs=1e-3)       # calculado desde TP/FP/FN, no desde «f1» (0.123)


def test_resumir_rechaza_incoherentes_e_incompletos(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    (out / "indice.json").write_text(json.dumps({"clips": {"vital__a": {"grupos": ["g"]}, "vital__b": {"grupos": ["g"]}}}))
    res = _resultado_completo(["vital__a", "vital__b"], ["s", "t"], lambda u: _m(5, 1, 1))
    res["principal/cancion_vital__a"]["s"]["n_ref"] = 999
    (tmp_path / "r.json").write_text(json.dumps(res))
    with pytest.raises(ValueError, match="incoherentes"):
        EP.resumir(out, tmp_path / "r.json", ("s", "t"))
    res = _resultado_completo(["vital__a"], ["s", "t"], lambda u: _m(5, 1, 1))          # falta el clip b
    (tmp_path / "r.json").write_text(json.dumps(res))
    with pytest.raises(ValueError, match="incompletos"):
        EP.resumir(out, tmp_path / "r.json", ("s", "t"))
    res = _resultado_completo(["vital__a", "vital__b"], ["s"], lambda u: _m(5, 1, 1))   # falta el sistema t
    (tmp_path / "r.json").write_text(json.dumps(res))
    with pytest.raises(ValueError, match="ausentes"):
        EP.resumir(out, tmp_path / "r.json", ("s", "t"))


# ----------------------------------------------------------------------------- hibrido
def carpeta(tmp, notas, stems):
    d = tmp / "cancion_x"; (d / "salida" / "stems").mkdir(parents=True)
    (d / "verdad.json").write_text(json.dumps({"verdad": {"piano": [list(n) for n in notas]}}))
    for st, audio in stems.items():
        sf.write(str(d / "salida" / "stems" / f"{st}.wav"), audio[:, 0], SR)
    return d


def test_emparejar_devuelve_referencia_y_estimacion():
    from metricas import emparejar
    pares = emparejar([[3.01, 3.4, 67], [9.0, 9.5, 50]], [[1.0, 1.5, 60], [2.0, 2.5, 64], [3.0, 3.5, 67]])
    assert [(int(i), int(j)) for i, j in pares] == [(2, 0)]


def test_metricas_tp_fp_fn_y_conservadas_por_referencia(tmp_path):
    d = carpeta(tmp_path, [(1.0, 1.5, 60), (2.0, 2.5, 64), (3.0, 3.5, 67)], {})
    a = HB.metricas([[1.0, 1.5, 60], [2.0, 2.5, 64], [5.0, 5.5, 40]], d)
    b = HB.metricas([[2.0, 2.5, 64], [1.0, 1.5, 60], [3.0, 3.5, 79]], d)
    assert (a["tp"], a["fp"], a["fn"]) == (2, 1, 1) and (b["tp"], b["fp"], b["fn"]) == (2, 1, 1)
    assert set(a["ref_emparejadas"]) == set(b["ref_emparejadas"]) == {0, 1}
    assert b["errores_octava"] == 1 and a["errores_octava"] == 0


def test_error_de_octava_no_reutiliza_referencias_ya_emparejadas(tmp_path):
    d = carpeta(tmp_path, [(1.0, 1.5, 60), (2.0, 2.5, 64)], {})
    # el Do4 ya está acertado: el Do5 a la vez NO es un error de octava de esa referencia
    assert HB.metricas([[1.0, 1.5, 60], [1.0, 1.5, 72]], d)["errores_octava"] == 0
    # dos estimaciones a octava de la MISMA referencia libre: solo una cuenta como error de octava
    assert HB.metricas([[2.0, 2.5, 76], [2.0, 2.5, 52]], d)["errores_octava"] == 1


def test_metricas_duplicados(tmp_path):
    d = carpeta(tmp_path, [(1.0, 1.5, 60)], {})
    r = HB.metricas([[1.0, 1.5, 60], [1.01, 1.5, 60], [1.6, 2.0, 60]], d)
    assert r["duplicados"] == 1 and (r["tp"], r["fp"]) == (1, 2)


def test_decidir_solo_quita_el_mismo_evento_en_otro_stem():
    C = np.array([[1.0, 2.0, 60, 1, 1], [1.02, 2.0, 60, 1, 0], [1.0, 2.0, 60, 0, 1], [1.4, 2.0, 60, 1, 0]], float)
    ac, _ = HB.decidir(C, np.array(["piano", "other", "piano", "piano"]), np.array([0.9, 0.8, 0.85, 0.7]), 0.5, 0.5)
    stems = sorted((x[3], x[0]) for x in ac)
    assert ("other", 1.02) not in stems and stems.count(("piano", 1.0)) == 2 and ("piano", 1.4) in stems


def test_decidir_valida_entradas():
    C = np.array([[1.0, 2.0, 60, 1, 1]], float); st = np.array(["piano"])
    for p, ua, ub in ((np.array([1.2]), 0.5, 0.3), (np.array([np.nan]), 0.5, 0.3), (np.array([0.5]), 0.3, 0.5), (np.array([0.5]), 1.5, 0.3)):
        with pytest.raises(ValueError):
            HB.decidir(C, st, p, ua, ub)
    with pytest.raises(ValueError, match="dimensiones"):
        HB.decidir(C, st, np.array([0.5, 0.6]), 0.5, 0.3)


def test_etiquetas_por_stem_y_uno_a_uno(tmp_path):
    d = carpeta(tmp_path, [(1.0, 1.5, 60)], {"piano": tono([(1.0, 1.5, 60)])})
    C = np.array([[1.0, 1.5, 60, 1, 1], [1.02, 1.5, 60, 1, 0], [1.0, 1.5, 62, 1, 0]], float)
    assert HB.etiquetas(d, C, np.array(["piano"] * 3)).tolist() == [1, 0, 0]


def test_etiquetas_rechaza_el_stem_equivocado(tmp_path):
    d = carpeta(tmp_path, [(1.0, 1.5, 60)], {"bass": tono([(1.0, 1.5, 60)], amp=0.4), "guitar": tono([(1.0, 1.5, 72)], amp=0.4)})
    C = np.array([[1.0, 1.5, 60, 1, 0], [1.01, 1.5, 60, 1, 0]], float)
    assert HB.etiquetas(d, C, np.array(["guitar", "bass"])).tolist() == [0, 1]


def test_nota_real_en_un_stem_sin_candidatas(tmp_path):
    """La nota suena en el bajo; el bajo NO genera candidatas; la guitarra propone esa altura: debe ser negativa."""
    d = carpeta(tmp_path, [(1.0, 1.5, 60)], {"bass": tono([(1.0, 1.5, 60)], amp=0.4), "guitar": tono([(1.0, 1.5, 72)], amp=0.4)})
    C = np.array([[1.01, 1.5, 60, 1, 0]], float)
    assert HB.etiquetas(d, C, np.array(["guitar"])).tolist() == [0]


def test_emparejamiento_optimo_supera_al_voraz():
    # voraz: c0-r0 (0.02) y c1 se queda sin pareja -> 1 par. Óptimo: c0-r1 (0.03) y c1-r0 (0.04) -> 2 pares
    pares = HB.emparejar_optimo([1.00, 1.06], [60, 60], [1.02, 0.97], [60, 60])
    assert sorted(pares) == [(0, 1), (1, 0)]


def test_etiquetas_usan_el_emparejamiento_optimo(tmp_path):
    d = carpeta(tmp_path, [(1.02, 1.5, 60), (0.97, 1.5, 60)], {"piano": tono([(0.97, 1.5, 60)])})
    C = np.array([[1.00, 1.5, 60, 1, 0], [1.06, 1.5, 60, 0, 1]], float)
    assert HB.etiquetas(d, C, np.array(["piano", "piano"])).tolist() == [1, 1]


def test_capa_de_octava_exige_solape():
    S, E, P = [1.0, 1.0], [1.5, 1.02], [60, 72]          # la 72 termina antes de que suene la 60 de verdad (2 ms)
    r = HB.relaciones(S, E, P, [0.5, 0.5])
    assert r[0, 2] == 1.0                                 # hay solape (> 0): sí cuenta
    S2, E2 = [1.0, 0.96], [1.5, 0.99]                    # la 72 termina ANTES de que empiece la 60: no hay solape
    assert HB.relaciones(S2, E2, P, [0.5, 0.5])[0, 2] == 0.0


def test_duplicados_sin_duplicada_son_cero():
    C = np.array([[1.0, 1.5, 60], [1.0, 1.5, 64], [1.0, 1.5, 60]], float)
    dup, fuerte = HB.duplicados_entre_stems(C, np.array(["piano", "piano", "other"]), np.array([0.3, 0.9, 0.5]))
    assert dup.tolist() == [1, 0, 1] and fuerte.tolist() == [0, 0, 1]


def test_sanear_infinitos_y_nan():
    X = HB.sanear(np.array([[np.nan, np.inf, -np.inf, 1.0]]))
    assert X.tolist() == [[0.0, 0.0, 0.0, 1.0]]


def test_energia_nunca_es_nan():
    en = np.zeros((10, 88), np.float32)
    assert HB.energia_nota(en, -1.0, 5.0, 60, 86.13, 21, 88) == 0.0
    assert HB.energia_nota(en, 99.0, 100.0, 60, 86.13, 21, 88) == 0.0
    assert HB.energia_nota(en, 0.0, 0.1, 200, 86.13, 21, 88) == 0.0


def test_reparto_sin_stem_medible_da_none(tmp_path):
    d = carpeta(tmp_path, [(99.0, 99.5, 60)], {"bass": tono([(1.0, 1.5, 40)]), "guitar": tono([(1.0, 1.5, 72)])})
    assert HB.reparto_verdad(d)[0][3] is None            # la nota está fuera del audio: no se asigna a ningún stem


def test_particiones_detectan_fuga(tmp_path):
    a = tmp_path / "a"; b = tmp_path / "b"
    for x in (a, b):
        x.mkdir(); (x / "verdad.json").write_text(json.dumps({"semilla": 7200, "verdad": {}}))
    with pytest.raises(ValueError, match="fuga"):
        HB.comprobar_particiones(entreno=[(a,)], validacion=[(b,)])


def test_esquema_incluye_huella_del_combinador():
    e = HB.esquema()
    assert e.startswith("h316-v3-") and len(e.split("-")[-1]) == 10
