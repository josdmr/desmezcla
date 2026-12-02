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


def tono(notas, dur=3.0, sr=SR, ataque=0.005, amp=None):
    """Senos con envolvente de ataque lineal: notas = [(inicio, fin, midi)]."""
    t = np.arange(int(dur * sr)) / sr
    y = np.zeros_like(t)
    for s, e, p in notas:
        f = 440 * 2 ** ((p - 69) / 12)
        m = (t >= s) & (t < e)
        env = np.clip((t[m] - s) / max(ataque, 1e-4), 0, 1)
        y[m] += (amp or 0.2) * env * np.sin(2 * np.pi * f * (t[m] - s))
    return np.stack([y, y], 1).astype(np.float32)


def banco(tmp, nombre, clips):
    """clips: {clip: (notas_principal, capas_por_nota, familia, preset, escenario, audio_notas)}."""
    b = tmp / nombre
    (b / "audio").mkdir(parents=True); (b / "etiquetas").mkdir()
    for clip, (notas, capas, familia, preset, esc, audio_notas) in clips.items():
        sf.write(str(b / "audio" / f"{clip}.wav"), tono(audio_notas), SR)
        et = {"clip": clip, "escenario": esc, "familia": familia, "preset": preset, "preset_capas": {"capas": []},
              "notas": [{"inicio": s, "fin": e, "altura_principal": p, "nota_midi": p,
                         "capas": [{"altura": p, "clase": "A_principal"}] + capas.get(i, [])} for i, (s, e, p) in enumerate(notas)]}
        (b / "etiquetas" / f"{clip}.json").write_text(json.dumps(et), encoding="utf-8")
    return b


# ----------------------------------------------------------------------------- experimentos_piloto
def test_colision_de_nombres_entre_bancos(tmp_path):
    n1 = [(0.2, 1.0, 60)]; n2 = [(0.2, 1.0, 67)]
    v = banco(tmp_path, "v", {"mismo": (n1, {}, "Lead", "a.vital", "melodia", n1)})
    f = banco(tmp_path, "f", {"mismo": (n2, {}, "Piano", "GM 0 (piano)", "melodia", n2)})
    indice, _ = EP.preparar({"vital": v, "fluidsynth": f}, tmp_path / "out")
    assert set(indice) == {"vital__mismo", "fluidsynth__mismo"}
    o1 = json.loads((tmp_path / "out/principal/cancion_vital__mismo/origen.json").read_text())
    o2 = json.loads((tmp_path / "out/principal/cancion_fluidsynth__mismo/origen.json").read_text())
    assert o1["md5_audio"] != o2["md5_audio"] and o1["banco"] == "vital" and o2["banco"] == "fluidsynth"
    v1 = json.loads((tmp_path / "out/principal/cancion_vital__mismo/verdad.json").read_text())
    assert v1["verdad"]["other"][0][2] == 60                 # la verdad es la de su propio banco


def test_no_reutiliza_una_carpeta_con_otro_audio(tmp_path):
    n1 = [(0.2, 1.0, 60)]
    v = banco(tmp_path, "v", {"c": (n1, {}, "Lead", "a.vital", "melodia", n1)})
    EP.preparar({"vital": v}, tmp_path / "out")
    sf.write(str(v / "audio" / "c.wav"), tono([(0.2, 1.0, 72)]), SR)           # mismo nombre, otro audio
    with pytest.raises(ValueError, match="otro audio"):
        EP.preparar({"vital": v}, tmp_path / "out")


def test_acordes_3_5_6_por_alturas_simultaneas():
    tri = [(0, 1, 60), (0, 1, 64), (0, 1, 67)]
    cinco = tri + [(0, 1, 71), (0, 1, 74)]
    seis = cinco + [(0, 1, 77)]
    assert EP.max_simultaneas(tri) == 3 and EP.max_simultaneas(cinco) == 5 and EP.max_simultaneas(seis) == 6
    # misma altura dos veces no cuenta doble; notas seguidas no son acorde
    assert EP.max_simultaneas([(0, 1, 60), (0, 1, 60), (0, 1, 64)]) == 2
    assert EP.max_simultaneas([(0, 1, p) for p in (60, 62)] + [(1, 2, p) for p in (64, 65, 67)]) == 3


def test_grupos_de_acordes_en_preparar(tmp_path):
    seis = [(0.2, 1.2, p) for p in (48, 52, 55, 59, 62, 69)]
    tri = [(0.2, 1.2, p) for p in (60, 64, 67)]
    b = banco(tmp_path, "v", {"seis": (seis, {}, "Pad", "p.vital", "acordes", seis),
                              "tri": (tri, {}, "Pad", "p.vital", "acordes", tri)})
    idx, _ = EP.preparar({"vital": b}, tmp_path / "out")
    assert {"acordes_6", "acordes_5_6"} <= set(idx["vital__seis"]["grupos"]) and "acordes_5" not in idx["vital__seis"]["grupos"]
    assert "acordes_3_4" in idx["vital__tri"]["grupos"] and "acordes_5_6" not in idx["vital__tri"]["grupos"]


def test_intervalos_simultaneos_y_sucesivos_separados():
    sim = [(0, 1, 36), (0, 1, 64)]                 # 28 semitonos a la vez
    suc = [(0, 0.5, 36), (0.6, 1.0, 64)]           # 28 semitonos uno tras otro
    assert EP.intervalo_simultaneo_max(sim) == 28 and EP.intervalo_sucesivo_max(sim) == 0
    assert EP.intervalo_simultaneo_max(suc) == 0 and EP.intervalo_sucesivo_max(suc) == 28
    # pares simultáneos seguidos (como el escenario «intervalo_amplio»): no hay salto SUCESIVO entre notas solas
    pares = [(0, 1, 36), (0, 1, 64), (2, 3, 38), (2, 3, 67)]
    assert EP.intervalo_simultaneo_max(pares) == 29 and EP.intervalo_sucesivo_max(pares) == 0


def test_capas_de_octava_sin_duplicados_y_solo_audibles(tmp_path):
    notas = [(0.2, 1.5, 48)]
    capa = {"altura": 60, "clase": "C_capa_de_octava"}
    # la capa aparece dos veces en la etiqueta (dos osciladores a +12) y SÍ suena en el audio
    b = banco(tmp_path, "v", {"oida": (notas, {0: [capa, dict(capa)]}, "Lead", "x.vital", "melodia", notas + [(0.2, 1.5, 60)]),
                              "muda": (notas, {0: [capa]}, "Lead", "x.vital", "melodia", notas)})
    idx, _ = EP.preparar({"vital": b}, tmp_path / "out")
    v = json.loads((tmp_path / "out/principal+octavas/cancion_vital__oida/verdad.json").read_text())
    assert sorted(n[2] for n in v["verdad"]["other"]) == [48, 60]           # una sola capa, no dos
    assert idx["vital__muda"]["capas_octava_incluidas"] == 0 and idx["vital__muda"]["capas_octava_no_audibles"] == 1
    assert "capas_octava" in idx["vital__oida"]["grupos"] and "capas_octava" not in idx["vital__muda"]["grupos"]


def test_ataque_medido_distingue_lento_y_rapido():
    y_rap = tono([(0.2, 1.5, 60)], ataque=0.005)[:, 0]
    y_len = tono([(0.2, 1.5, 60)], ataque=0.6)[:, 0]
    import librosa
    a = EP.ataque_medido(librosa.resample(y_rap, orig_sr=SR, target_sr=22050), [(0.2, 1.5, 60)])
    b = EP.ataque_medido(librosa.resample(y_len, orig_sr=SR, target_sr=22050), [(0.2, 1.5, 60)])
    assert a < 0.05 and b > 0.3


def test_resumir_micro_macro_y_coherencia(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    (out / "indice.json").write_text(json.dumps({"clips": {"vital__a": {"grupos": ["g"]}, "vital__b": {"grupos": ["g"]}}}))
    def m(tp, fp, fn):
        p = tp / (tp + fp); r = tp / (tp + fn)
        return {"tp": tp, "fp": fp, "fn": fn, "n_ref": tp + fn, "n_est": tp + fp, "f1": 2 * p * r / (p + r), "errores_octava": 0, "duplicados": 0}
    res = {"principal/cancion_vital__a": {"s": m(90, 10, 10)}, "principal/cancion_vital__b": {"s": m(1, 1, 1)}}
    (tmp_path / "r.json").write_text(json.dumps(res))
    o = EP.resumir(out, tmp_path / "r.json")["principal"]["g"]["s"]
    assert o["micro_f1"] == pytest.approx(91 / 102 * 2 * 91 / 102 / (2 * 91 / 102), abs=1e-3) and o["macro_f1"] == pytest.approx((0.9 + 0.5) / 2, abs=1e-3)
    malo = {"principal/cancion_vital__a": {"s": dict(m(90, 10, 10), n_ref=999)}}
    (tmp_path / "r2.json").write_text(json.dumps(malo))
    with pytest.raises(ValueError, match="incoherentes"):
        EP.resumir(out, tmp_path / "r2.json")


# ----------------------------------------------------------------------------- hibrido
def verdad(tmp, notas):
    d = tmp / "cancion_x"; (d / "salida" / "stems").mkdir(parents=True)
    (d / "verdad.json").write_text(json.dumps({"verdad": {"piano": [list(n) for n in notas]}}))
    return d


def test_emparejar_devuelve_referencia_y_estimacion():
    from metricas import emparejar
    pares = emparejar([[3.01, 3.4, 67], [9.0, 9.5, 50]], [[1.0, 1.5, 60], [2.0, 2.5, 64], [3.0, 3.5, 67]])
    assert [(int(i), int(j)) for i, j in pares] == [(2, 0)]      # (índice de referencia, índice de estimación)


def test_metricas_tp_fp_fn_octava_y_conservadas_por_referencia(tmp_path):
    d = verdad(tmp_path, [(1.0, 1.5, 60), (2.0, 2.5, 64), (3.0, 3.5, 67)])
    bp = [[1.0, 1.5, 60], [2.0, 2.5, 64], [5.0, 5.5, 40]]
    hb = [[2.0, 2.5, 64], [1.0, 1.5, 60], [3.0, 3.5, 79]]        # mismas notas en otro orden + un error de octava
    a, b = HB.metricas(bp, d), HB.metricas(hb, d)
    assert (a["tp"], a["fp"], a["fn"]) == (2, 1, 1) and (b["tp"], b["fp"], b["fn"]) == (2, 1, 1)
    assert set(a["ref_emparejadas"]) == set(b["ref_emparejadas"]) == {0, 1}     # conserva el 100 % de lo que acierta BP
    assert b["errores_octava"] == 1 and a["errores_octava"] == 0


def test_metricas_duplicados(tmp_path):
    d = verdad(tmp_path, [(1.0, 1.5, 60)])
    r = HB.metricas([[1.0, 1.5, 60], [1.01, 1.5, 60], [1.6, 2.0, 60]], d)
    assert r["duplicados"] == 1 and (r["tp"], r["fp"]) == (1, 2)


def test_decidir_solo_quita_el_mismo_evento_en_otro_stem():
    C = np.array([[1.0, 2.0, 60, 1, 1], [1.02, 2.0, 60, 1, 0], [1.0, 2.0, 60, 0, 1], [1.4, 2.0, 60, 1, 0]], float)
    st = np.array(["piano", "other", "piano", "piano"])
    p = np.array([0.9, 0.8, 0.85, 0.7])
    ac, _ = HB.decidir(C, st, p, 0.5, 0.5)
    stems = sorted((x[3], x[0]) for x in ac)
    assert ("other", 1.02) not in stems                       # mismo evento en otro stem: se quita
    assert stems.count(("piano", 1.0)) == 2 and ("piano", 1.4) in stems   # mismo stem o evento distinto: se quedan


def test_etiquetas_por_stem_y_uno_a_uno(tmp_path):
    d = verdad(tmp_path, [(1.0, 1.5, 60)])
    sf.write(str(d / "salida" / "stems" / "piano.wav"), tono([(1.0, 1.5, 60)])[:, 0], SR)
    C = np.array([[1.0, 1.5, 60, 1, 1], [1.02, 1.5, 60, 1, 0], [1.0, 1.5, 62, 1, 0]], float)
    y = HB.etiquetas(d, C, np.array(["piano", "piano", "piano"]))
    assert y.tolist() == [1, 0, 0]                            # dos candidatas, una sola nota real: un único positivo


def test_etiquetas_rechaza_el_stem_equivocado(tmp_path):
    d = verdad(tmp_path, [(1.0, 1.5, 60)])
    sf.write(str(d / "salida" / "stems" / "bass.wav"), tono([(1.0, 1.5, 60)], amp=0.4)[:, 0], SR)
    sf.write(str(d / "salida" / "stems" / "guitar.wav"), tono([(1.0, 1.5, 72)], amp=0.4)[:, 0], SR)
    C = np.array([[1.0, 1.5, 60, 1, 0], [1.01, 1.5, 60, 1, 0]], float)
    y = HB.etiquetas(d, C, np.array(["guitar", "bass"]))
    assert y.tolist() == [0, 1]                               # el Do4 suena en el bajo: la de guitarra no es acierto


def test_energia_nunca_es_nan():
    en = np.zeros((10, 88), np.float32)
    assert HB.energia_nota(en, -1.0, 5.0, 60, 86.13, 21, 88) == 0.0          # inicio negativo, fin fuera
    assert HB.energia_nota(en, 99.0, 100.0, 60, 86.13, 21, 88) == 0.0        # después del último cuadro
    assert HB.energia_nota(en, 0.0, 0.1, 200, 86.13, 21, 88) == 0.0          # tecla fuera de rango


def test_particiones_detectan_fuga(tmp_path):
    a = tmp_path / "a"; b = tmp_path / "b"
    for x in (a, b):
        x.mkdir(); (x / "verdad.json").write_text(json.dumps({"semilla": 7200, "verdad": {}}))
    with pytest.raises(ValueError, match="fuga"):
        HB.comprobar_particiones(entreno=[(a,)], validacion=[(b,)])
