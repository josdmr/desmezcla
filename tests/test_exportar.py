import exportar


PISTAS = [{"nombre": "Bajo", "programa": 33, "bateria": False, "notas": [[0.5, 1.0, 40, 90], [0.9, 1.4, 40, 80]]},
          {"nombre": "Batería", "programa": 0, "bateria": True, "notas": [[0.5, 0.6, 36, 120]]}]


def test_midi_format1_y_0(tmp_path):
    for fmt in (0, 1):
        r = exportar.escribir(PISTAS, 120, tmp_path / f"f{fmt}.mid", formato=fmt, compas=(3, 4),
                              tonalidad={"tonica": 9, "modo": "menor"},
                              secciones=[{"nombre": "Intro", "inicio": 0.0, "fin": 1.0}])
        i = exportar.verificar(r)
        assert i["formato"] == fmt and i["notas"] == 3 and i["compas"] == "3/4" and i["tonalidad"] == "Am"
        assert i["marcadores"] == ["Intro"] and 9 in i["canales"] and i["tempo"] == 120.0


def test_notas_iguales_solapadas_no_se_pisan(tmp_path):
    import pretty_midi
    r = exportar.escribir(PISTAS[:1], 120, tmp_path / "s.mid")
    ns = sorted(pretty_midi.PrettyMIDI(str(r)).instruments[0].notes, key=lambda n: n.start)
    assert ns[0].end <= ns[1].start + 1e-6 and len(ns) == 2


def test_desfase_compas():
    secs = [{"inicio": 0.0}, {"inicio": 2.5}, {"inicio": 4.5}]
    d = exportar.desfase_compas(secs, 120, (4, 4))
    assert abs(((2.5 + d) / 2.0) - round((2.5 + d) / 2.0)) < 0.01
