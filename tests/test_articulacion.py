"""articulacion.py: glide/portamento y vibrato con señales de verdad conocida (síntesis por fase continua)."""
import numpy as np

import articulacion as A

SR = A.SR


def sierra(cents, env=None):
    """Sierra limitada en banda con altura cuadro a cuadro (cents MIDI·100), fase continua."""
    f0 = 440.0 * 2 ** ((cents / 100 - 69) / 12)
    fase = 2 * np.pi * np.cumsum(f0) / SR
    y = sum(np.sin(k * fase) / k * ((k * f0) < 9000) for k in range(1, 25))
    return (0.3 * y * (env if env is not None else 1.0)).astype(np.float32)


def test_glide_repara_notas_troceadas():
    """Frase realista: silencio, una nota atacada, otra atacada y un glide de 150 ms de 60 a 67 (sin ataque)."""
    t = np.arange(int(2.6 * SR)) / SR
    c = np.full(len(t), 6200.0); c[t >= 0.8] = 6000.0; c[t >= 1.4] = 6700.0
    g = (t >= 1.4) & (t < 1.55)
    c[g] = 6000 + 700 * (0.5 - 0.5 * np.cos(np.pi * (t[g] - 1.4) / 0.15))
    env = np.where(t < 0.3, 0, np.minimum(1, (t - 0.3) / 0.01)) * np.where((t > 0.72) & (t < 0.8), 0.02, 1)
    env = env * np.where(t >= 0.8, np.minimum(1, (t - 0.8) / 0.01) + (t < 0.8), 1)
    env = env * np.where(t > 2.4, np.maximum(0, 1 - (t - 2.4) / 0.05), 1)
    y = sierra(c, env)
    troceadas = [[0.3, 0.75, 62, 90], [0.8, 1.45, 60, 90], [1.46, 1.5, 63, 70], [1.5, 1.55, 65, 70], [1.55, 2.4, 67, 90]]
    ns, arts, q = A.analizar(troceadas, y)
    assert q == 2                                                       # los dos trozos del glide
    assert [int(n[2]) for n in ns] == [62, 60, 67]
    assert abs(ns[2][0] - 1.4) < 0.03 and abs(ns[1][1] - 1.4) < 0.03    # el glide empieza con el deslizamiento
    g_ = [a for a in arts if a["tipo"] == "glide"]
    assert len(g_) == 1 and g_[0]["desde"] == 60 and abs(g_[0]["t"] - 0.15) < 0.06
    assert ns[0][:3] == [0.3, 0.75, 62]                                 # las notas atacadas no se tocan


def test_vibrato_frecuencia_y_profundidad():
    t = np.arange(int(1.5 * SR)) / SR
    c = 6900 + 40 * np.sin(2 * np.pi * 5.5 * t) * (t > 0.2)
    y = sierra(c, np.minimum(1, t / 0.01))
    ns, arts, q = A.analizar([[0.0, 1.45, 69, 90]], y)
    v = [a for a in arts if a["tipo"] == "vibrato"]
    assert len(v) == 1 and abs(v[0]["hz"] - 5.5) < 0.3 and abs(v[0]["cents"] - 40) < 12


def test_nota_fija_y_salto_no_son_glide():
    t = np.arange(int(1.6 * SR)) / SR
    c = np.where(t < 0.8, 6000.0, 6400.0)                              # salto instantáneo (legato), sin glide
    y = sierra(c, np.minimum(1, t / 0.01))
    notas = [[0.0, 0.8, 60, 90], [0.8, 1.55, 64, 90]]
    ns, arts, q = A.analizar(notas, y)
    assert q == 0 and [round(n[0], 2) for n in ns] == [0.0, 0.8]
    assert not [a for a in arts if a["tipo"] in ("glide", "vibrato")]


def test_polifonia_no_se_toca():
    acorde = [[0.0, 1.0, 60, 90], [0.0, 1.0, 64, 90], [0.0, 1.0, 67, 90], [1.0, 2.0, 62, 90], [1.0, 2.0, 65, 90]]
    assert not A.monofonica(acorde)
    ns, arts, q = A.analizar(acorde, np.zeros(SR * 2, np.float32))
    assert ns == acorde and arts == [] and q == 0
    # una cola de release que se pisa con la siguiente nota NO es polifonía
    assert A.monofonica([[0.0, 0.55, 60, 90], [0.5, 1.0, 62, 90], [1.0, 1.5, 64, 90]])


# ------------------------------------------------------------------ al MIDI (pitch bend)
def _leer(ruta):
    import mido
    mid = mido.MidiFile(str(ruta))
    msgs = [m for tr in mid.tracks for m in tr]
    return msgs


def test_midi_glide_con_rango_rpn(tmp_path):
    import exportar
    arts = [{"s": 1.0, "p": 67, "tipo": "glide", "desde": 60, "t": 0.15}]
    p = {"nombre": "Lead", "programa": 81, "bateria": False, "stem": "other",
         "notas": [[0.0, 1.0, 60, 90], [1.0, 2.0, 67, 90]], "articulaciones": arts}
    msgs = _leer(exportar.escribir([p], 120, tmp_path / "g.mid"))
    cc = [(m.control, m.value) for m in msgs if m.type == "control_change"]
    assert cc[:3] == [(101, 0), (100, 0), (6, 12)]                       # rango ±12 semitonos (glide de 7)
    pw = [m.pitch for m in msgs if m.type == "pitchwheel"]
    assert pw[0] == round(-700 / 1200 * 8192) and pw[-1] == 0            # empieza en la nota de origen y vuelve a 0
    assert all(a <= b for a, b in zip(pw, pw[1:]))                       # sube sin saltos atrás
    orden = [m.type for m in msgs if m.type in ("control_change", "note_on")]
    assert orden.index("note_on") > orden.index("control_change")       # el rango antes de cualquier nota


def test_midi_vibrato_rango_estandar_y_articulacion_sin_nota(tmp_path):
    import exportar
    arts = [{"s": 0.0, "p": 69, "tipo": "vibrato", "hz": 5.0, "cents": 40.0, "fase": 0.0, "desde": 0.2, "hasta": 1.0},
            {"s": 3.0, "p": 72, "tipo": "glide", "desde": 69, "t": 0.1}]          # su nota ya no existe (editada)
    p = {"nombre": "Lead", "programa": 81, "bateria": False, "stem": "other", "notas": [[0.0, 1.0, 69, 90]], "articulaciones": arts}
    msgs = _leer(exportar.escribir([p], 120, tmp_path / "v.mid"))
    assert not [m for m in msgs if m.type == "control_change" and m.control in (100, 101)]   # ±2 basta: sin RPN
    pw = [m.pitch for m in msgs if m.type == "pitchwheel"]
    assert max(pw) <= round(40 / 200 * 8192) + 1 and min(pw) < -1000 and pw[-1] == 0
    assert len(pw) < 100                                                   # solo el vibrato (el glide huérfano no)


def test_voz_conserva_sus_bends(tmp_path):
    import exportar
    p = {"nombre": "Voz", "programa": 54, "bateria": False, "stem": "vocals", "notas": [[0.0, 1.0, 60, 90]],
         "bends": [(0.1, 500), (0.9, 0)], "articulaciones": [{"s": 0.0, "p": 60, "tipo": "vibrato", "hz": 5.0, "cents": 40.0,
                                                               "fase": 0.0, "desde": 0.2, "hasta": 1.0}]}
    pw = [m.pitch for m in _leer(exportar.escribir([p], 120, tmp_path / "voz.mid")) if m.type == "pitchwheel"]
    assert pw == [500, 0]


def test_reescribir_midi_pone_bends_y_rango(tmp_path):
    import pretty_midi
    import escucha
    pm = pretty_midi.PrettyMIDI(initial_tempo=120)
    ins = pretty_midi.Instrument(81, name="Lead"); ins.notes = [pretty_midi.Note(90, 60, 0.0, 1.0)]
    pm.instruments.append(ins); ruta = tmp_path / "c.mid"; pm.write(str(ruta))
    pistas = [{"nombre": "Lead", "stem": "other", "bateria": False, "notas": [[0.0, 1.0, 60, 90], [1.0, 2.0, 67, 90]],
               "articulaciones": [{"s": 1.0, "p": 67, "tipo": "glide", "desde": 60, "t": 0.15}]}]
    escucha.reescribir_midi(ruta, pistas)
    escucha.reescribir_midi(ruta, pistas)                                  # dos veces: no se acumulan
    i = pretty_midi.PrettyMIDI(str(ruta)).instruments[0]
    assert [c.number for c in i.control_changes][:3] == [101, 100, 6] and len(i.control_changes) == 6
    assert i.pitch_bends[0].pitch == round(-700 / 1200 * 8192) and i.pitch_bends[-1].pitch == 0


def test_vital_lleva_el_rango_de_bend():
    from synth import vital
    data, _ = vital.exportar_sample(np.zeros((1, 2000), np.float32), 22050, 60, rango_bend=12)
    assert data["settings"]["pitch_bend_range"] == 12.0
    data, _ = vital.exportar_sample(np.zeros((1, 2000), np.float32), 22050, 60)
    assert "pitch_bend_range" not in data["settings"] or data["settings"]["pitch_bend_range"] == 2.0
