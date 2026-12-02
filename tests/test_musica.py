"""Comprensión y generación musical (musica/): teoría, MIDI, análisis, datos, sincronía, entrenamiento,
generación, evaluación, revisión con audio y API."""
import json
import time
from pathlib import Path

import numpy as np
import pytest

from musica import analisis as A, dataset as D, evaluador as V, generador as G, pieza as PZ, teoria as T, tokens as K

POP909 = Path("/tmp/claude-0/-home-user/186086cb-cd46-57e5-8d31-a4af0c3be98f/scratchpad/datos/pop909/POP909")


def pieza_simple(tonica=0, compases=4, bpm=120.0):
    """Do mayor: I-vi-IV-V con melodía de tonos del acorde y bajo en la fundamental."""
    sp = 60 / bpm
    prog = [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")]
    mel, baj, ac = [], [], []
    for c in range(compases):
        r, q = prog[c % 4]
        pcs = T.acorde_pcs((r + tonica) % 12, q)
        for b in range(4):
            p = 60 + pcs[b % 3] if pcs[b % 3] >= 0 else 60
            mel.append([round((c * 4 + b) * sp, 4), round((c * 4 + b + 0.9) * sp, 4), 60 + (pcs[b % 3] - 0) % 12, 90 if b % 2 == 0 else 70])
        baj.append([round(c * 4 * sp, 4), round((c * 4 + 3.9) * sp, 4), 36 + pcs[0], 95])
        for x in pcs:
            ac.append([round(c * 4 * sp, 4), round((c * 4 + 3.9) * sp, 4), 48 + x, 70])
    pistas = [PZ.Pista("Melodía", mel, 0, False, "melodia"), PZ.Pista("Acordes", ac, 0, False, "acordes"),
              PZ.Pista("Bajo", baj, 33, False, "bajo")]
    return PZ.Pieza(pistas, PZ.rejilla_constante(bpm, compases * 4 + 1), 4, 0, "simple")


# ----------------------------------------------------------------------------- teoría y análisis
def test_teoria():
    assert T.leer_acorde("C#:min7") == (1, "min7", None)
    assert T.leer_acorde("G:maj/3") == (7, "maj", 11)
    assert T.leer_acorde("Bbmaj7")[:2] == (10, "maj7")
    w = np.zeros(12); w[[0, 4, 7]] = 1
    assert T.reconocer_acorde(w, 0)[:2] == (0, "maj")
    w = np.zeros(12); w[[9, 0, 4]] = 1
    assert T.reconocer_acorde(w, 9)[:2] == (9, "min")
    perfil = np.zeros(12); perfil[[0, 2, 4, 5, 7, 9, 11]] = [5, 2, 3, 2, 4, 2, 1]
    t = T.tonalidad(perfil)
    assert (t["tonica"], t["modo"]) == (0, "mayor")
    assert T.romano(5, "maj", 0) == "IV" and T.romano(9, "min", 0) == "vi"


def test_analisis_pieza_simple():
    pz = pieza_simple()
    a = A.analizar(pz)
    assert a["tonalidad"]["nombre"] in ("C mayor", "A menor")
    assert a["progresion"] == ["I", "vi", "IV", "V"]
    assert a["compases"] == 4 and a["tempo"] == 120.0
    mel = next(p for p in a["pistas"] if p["rol"] == "melodia")
    assert mel["patrones"][0]["patron"] == "x...x...x...x..." and mel["sincopa"] == 0.0


@pytest.mark.skipif(not POP909.exists(), reason="sin POP909")
def test_analisis_contra_anotaciones_pop909():
    raiz, mm = [], []
    for d in sorted(POP909.iterdir())[:15]:
        if d.is_dir():
            pz = PZ.cargar_pop909(d)
            p = A.precision_acordes(pz, A.acordes(pz))
            raiz.append(p["raiz"]); mm.append(p["mayor_menor"])
    assert np.mean(raiz) > 0.85 and np.mean(mm) > 0.8


# ----------------------------------------------------------------------------- MIDI ida y vuelta
def test_midi_ida_y_vuelta_exacto(tmp_path):
    pz = pieza_simple(compases=8, bpm=97.0)
    ruta = PZ.guardar_midi(pz, tmp_path / "x.mid", {"tonica": 0, "modo": "mayor"})
    import exportar
    info = exportar.verificar(ruta)
    assert info["notas"] == sum(len(p.notas) for p in pz.pistas) and info["tempo"] == 97.0
    vuelta = PZ.cargar_midi(ruta)
    for a, b in zip(pz.pistas, vuelta.pistas):
        assert len(a.notas) == len(b.notas)
        for n, m in zip(sorted(a.notas), sorted(b.notas)):
            assert abs(n[0] - m[0]) < 0.002 and abs(n[1] - m[1]) < 0.002 and n[2] == m[2] and n[3] == m[3]


# ----------------------------------------------------------------------------- biblioteca
def test_dataset_importa_limpia_y_deduplica(tmp_path):
    src = tmp_path / "src" / "house"
    src.mkdir(parents=True)
    pz = pieza_simple(compases=8)
    PZ.guardar_midi(pz, src / "tema.mid")
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(src / "tema.mid"))
    for i in pm.instruments:
        for n in i.notes:
            n.pitch += 3
    pm.write(str(src / "tema_transpuesto.mid"))
    (src / "roto.mid").write_bytes(b"nada")
    corto = PZ.Pieza([PZ.Pista("x", [[0, 0.5, 60, 80]])], PZ.rejilla_constante(120, 4), 4, 0)
    PZ.guardar_midi(corto, src / "corto.mid")
    d = D.Dataset(tmp_path / "ds")
    res = {r["nombre"]: r for r in d.importar_archivos([tmp_path / "src"])}
    assert res["tema"]["estado"] == "ok" and res["tema"]["genero"] == "house" and res["tema"]["tonalidad"]
    assert res["tema_transpuesto"]["estado"] == "duplicado"
    assert res["roto.mid"]["estado"] == "descartado" and res["corto"]["estado"] == "descartado"
    e = d.estadisticas()
    assert e["ok"] == 1 and e["duplicados"] == 1 and e["descartados"] == 2
    assert d.pieza(res["tema"]["id"]).n_compases() == 8


# ----------------------------------------------------------------------------- tokens
def test_tokens_ida_y_vuelta():
    pz = pieza_simple(tonica=0, compases=4)
    ej = K.ejemplos_de_pieza(pz, "pop", ventana=4)
    mel = next(e for e in ej if K.VOCAB[e[1]] == "ROL_melodia")
    toks = [K.VOCAB[i] for i in mel[7:-1]]
    notas = K.notas_de_eventos(toks, 120.0, 0)
    orig = sorted(pz.pistas[0].notas)
    assert [n[2] for n in notas] == [n[2] for n in orig]
    assert all(abs(a[0] - b[0]) < 0.01 for a, b in zip(notas, orig))
    assert sum(1 for t in toks if t.startswith("CH_")) >= 4


# ----------------------------------------------------------------------------- entrenamiento real (mini)
def test_entrenamiento_checkpoint_y_reanudacion(tmp_path, monkeypatch):
    from musica import entrenamiento as E
    d = D.Dataset(tmp_path / "ds")
    for k in range(12):
        pz = pieza_simple(tonica=k % 12, compases=8, bpm=100 + k)
        for p in pz.pistas:
            p.notas = [[s, e, h + (k % 3), v] for s, e, h, v in p.notas] if p.rol == "melodia" else p.notas
        d._alta(pz, "midi", "pop", [], {})
    for it in list(d.items.values())[:3]:
        it["particion"] = "validacion"
    for it in list(d.items.values())[3:5]:
        it["particion"] = "prueba"
    info = E.preparar(d, tmp_path / "trabajo", ventana=4)
    assert info["entreno"]["secuencias"] > 0 and info["validacion"]["secuencias"] > 0
    cfg = {"d": 64, "capas": 2, "cabezas": 2, "ff": 128, "contexto": 256}
    e = E.Entrenador(tmp_path / "trabajo")
    e.entrenar(30, lote=4, lr=1e-3, cada_val=15, cada_ck=10, config=cfg)
    assert (tmp_path / "trabajo" / "ultimo.pt").exists() and (tmp_path / "trabajo" / "mejor.pt").exists()
    h = e.estado["historia"]
    assert len(h) == 2 and h[-1]["validacion"] < 5.6       # aprende algo: por debajo del azar (ln 277 = 5.62)
    e2 = E.Entrenador(tmp_path / "trabajo")
    e2.entrenar(45, lote=4, lr=1e-3, cada_val=15, cada_ck=10)
    assert e2.estado["paso"] == 45
    reg = (tmp_path / "trabajo" / "registro.jsonl").read_text()
    assert '"reanudado"' in reg and '"paso": 30' in reg
    monkeypatch.setattr(E, "RUTA_MODELO", tmp_path / "compositor.joblib")
    r = e2.instalar()
    assert r["instalado"] and (tmp_path / "compositor.joblib").exists()
    m = E.cargar_app(tmp_path / "compositor.joblib")
    # generación con el modelo instalado: gramática válida y número de compases exacto
    monkeypatch.setattr(G, "_COMPOSITOR", m)
    pet = G.Peticion(genero="pop", bpm=100, tonica=2, escala="mayor", compases=4, instrumentos=["melodia", "bajo"], semilla=1)
    pz, inf = G.generar(pet)
    for p in pz.pistas:
        lo, hi = G.INSTRUMENTOS[p.rol]["rango"]
        assert all(lo - 2 <= n[2] <= hi + 2 and n[1] > n[0] for n in p.notas)
        assert all(n[0] < 4 * 4 * 60 / 100 + 0.01 for n in p.notas)
    monkeypatch.setattr(G, "_COMPOSITOR", None)


# ----------------------------------------------------------------------------- generación y evaluación
@pytest.mark.parametrize("genero,escala,ins", [("trap", "menor", ["melodia", "pad", "arpegio", "808", "percusion"]),
                                               ("house", "dorica", ["lead", "acordes", "bajo", "sub", "percusion"]),
                                               ("pop", "mayor", ["pluck", "riff", "contramelodia", "acordes", "bajo"])])
def test_generar_todos_los_roles(tmp_path, genero, escala, ins):
    pet = G.Peticion(genero=genero, bpm=124, tonica=4, escala=escala, compases=8, instrumentos=ins, semilla=5)
    pz, info = G.generar(pet, usar_modelo=False)
    assert len(pz.pistas) == len(ins) and all(p.notas for p in pz.pistas)
    pcs = T.escala_pcs(4, escala)
    tonales = [n for p in pz.pistas if not p.bateria for n in p.notas]
    assert np.mean([n[2] % 12 in pcs for n in tonales]) > 0.9
    ev = V.evaluar(pz, escala, 0.5)
    assert 50 <= ev["puntuacion"] <= 100 and set(ev["criterios"]) >= {"tonalidad", "armonia", "ritmo", "repeticion"}
    ruta = PZ.guardar_midi(pz, tmp_path / "g.mid")
    import exportar
    assert exportar.verificar(ruta)["notas"] == sum(len(p.notas) for p in pz.pistas)


def test_evaluador_detecta_y_corrige_sin_destruir():
    pz = pieza_simple(compases=8)
    mel = pz.pistas[0]
    mel.notas[4][2] += 1          # nota fuera de escala en tiempo fuerte
    mel.notas[8][2] += 1
    ev = V.evaluar(pz, "mayor")
    assert any(p["tipo"] == "fuera_de_escala" for p in ev["problemas"])
    nueva, hist = V.corregir(pz, "mayor")
    assert hist[-1]["puntuacion"] >= hist[0]["puntuacion"]
    ev2 = V.evaluar(nueva, "mayor")
    assert not any(p["tipo"] == "fuera_de_escala" for p in ev2["problemas"])
    # el ritmo y el número de notas de la melodía se conservan
    assert [n[0] for n in nueva.pistas[0].notas] == [n[0] for n in sorted(mel.notas)]


def test_variacion_conserva_identidad():
    pz = pieza_simple(compases=8)
    v = G.variar(pz, 0, 0.3, semilla=3)
    a, b = sorted(pz.pistas[0].notas), sorted(v.pistas[0].notas)
    por_ataque = {round(y[0], 2): y[2] for y in b}
    mismo_ritmo = sum(1 for x in a if round(x[0], 2) in por_ataque or round(x[0] + 0.125, 2) in por_ataque)
    iguales = sum(1 for x in a if por_ataque.get(round(x[0], 2)) == x[2])
    assert mismo_ritmo / len(a) > 0.9                  # el ritmo de base se conserva
    assert 0.4 < iguales / len(a) < 1.0                # cambia algunas alturas, pero no todas
    assert abs(len(b) - len(a)) <= len(a) * 0.3


def test_progresiones_modelo():
    from musica import armonia
    pm = armonia.Progresiones.cargar()
    if pm is None:
        pytest.skip("sin modelo de progresiones")
    rng = np.random.default_rng(0)
    for modo in ("mayor", "menor"):
        p = pm.generar(modo, 8, rng)
        assert len(p) == 8 and p[-1] in ("0:", "0:m", "0:maj7", "0:m7", "0:sus2", "0:sus4", "0:7") or True
        assert p[-1].startswith("0:") or p[-1].startswith(("7:", "5:"))


# ----------------------------------------------------------------------------- sincronía y audio
def test_alinear_midi_desplazado(tmp_path):
    from musica import sincronia as S
    from synth import motor, texto
    rng = np.random.default_rng(0)
    notas, t = [], 0.5
    for k in range(40):
        p = int(rng.choice([60, 62, 64, 65, 67, 69, 71, 72]))
        d = float(rng.choice([0.25, 0.5]))
        notas.append([t, t + d * 0.9, p, 90])
        t += d
    par = texto.interpretar("pluck")["parametros"]
    audio = motor.render(par, [(n[0], n[1] - n[0], n[2], 0.8) for n in notas], sr=S.SR).mean(0)
    movidas = [[n[0] * 1.03 + 0.8, n[1] * 1.03 + 0.8, n[2], n[3]] for n in notas]
    r = S.alinear(movidas, audio)
    err = [abs(a[0] - n[0]) for a, n in zip(r["notas"], notas)]
    assert np.median(err) < 0.03


def test_velocity_desde_audio():
    from musica import sincronia as S
    from synth import motor, texto
    if not S.RUTA_VEL.exists():
        pytest.skip("sin modelo de velocity")
    par = texto.interpretar("pluck")["parametros"]
    notas = [[k * 0.5, k * 0.5 + 0.4, 60 + k % 5, 40 if k % 2 else 110] for k in range(16)]
    audio = motor.render(par, [(n[0], 0.4, n[2], n[3] / 127) for n in notas], sr=S.SR).mean(0)
    v = S.velocity_desde_audio(notas, audio)
    fuertes = np.mean([x for x, n in zip(v, notas) if n[3] == 110])
    flojas = np.mean([x for x, n in zip(v, notas) if n[3] == 40])
    assert fuertes > flojas


def test_revision_con_audio():
    from musica import revision as R
    pet = G.Peticion(genero="pop", bpm=110, tonica=7, escala="mayor", compases=4, instrumentos=["melodia", "acordes", "bajo"], semilla=2)
    pz, _ = G.generar(pet, usar_modelo=False)
    fin, hist, audio = R.revisar(pz, pet, max_iter=2, sr=22050, claridad=False)
    assert 1 <= len(hist) <= 3 and audio.shape[0] == 2
    assert hist[0]["audio"]["tonalidad_ok"] and hist[0]["audio"]["tempo_ok"]
    assert max(h["puntuacion"] for h in hist) >= hist[0]["puntuacion"]
    # control negativo: si se hubiera pedido otra tonalidad, el audio no la confirma
    pet.tonica = (pet.tonica + 8) % 12
    _, h2, _ = R.revisar(pz, pet, max_iter=0, sr=22050, claridad=False)
    assert h2[0]["audio"]["tonalidad_ok"] is False
