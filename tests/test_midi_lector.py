"""pruebas/midi_lector.py: lector independiente, con MIDIs construidos byte a byte."""
import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pruebas"))
import midi_lector as L  # noqa: E402


def vlq(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.insert(0, (n & 0x7F) | 0x80)
        n >>= 7
    return bytes(out)


def pista(eventos):
    """eventos: [(delta, bytes)]"""
    datos = b"".join(vlq(d) + b for d, b in eventos)
    return b"MTrk" + struct.pack(">I", len(datos)) + datos


def smf(pistas, ppq=480, formato=1):
    return b"MThd" + struct.pack(">IHHH", 6, formato, len(pistas), ppq) + b"".join(pistas)


FIN = b"\xff\x2f\x00"


def tempo(bpm):
    us = int(round(60_000_000 / bpm))
    return b"\xff\x51\x03" + us.to_bytes(3, "big")


def test_running_status_tempo_y_notas(tmp_path):
    meta = pista([(0, tempo(120)), (960, tempo(60)), (0, FIN)])
    # note_on con running status y note_on velocity 0 como note off
    notas = pista([(0, b"\x90\x3c\x64"), (480, b"\x3c\x00"), (0, b"\x3e\x50"), (960, b"\x80\x3e\x00"), (0, FIN)])
    f = tmp_path / "a.mid"
    f.write_bytes(smf([meta, notas]))
    m = L.leer(f)
    assert m["formato"] == 1 and m["ppq"] == 480
    ns = L.notas(m)
    # 480 ticks a 120 = 0,5 s; el cambio a 60 bpm llega en el tick 960 (1 s); la 62 acaba en el tick 1440 = 1 + 0,5·2
    assert [(round(a, 3), round(b, 3), n) for a, b, n, *_ in ns] == [(0.0, 0.5, 60), (0.5, 2.0, 62)]
    assert L.auditar(m)["ok"]


def test_rpn_antes_de_la_primera_nota_y_desviacion(tmp_path):
    rpn = [(0, b"\xb0\x65\x00"), (0, b"\xb0\x64\x00"), (0, b"\xb0\x06\x0c"), (0, b"\xb0\x26\x00"),
           (0, b"\xb0\x65\x7f"), (0, b"\xb0\x64\x7f")]
    bend_medio = (8192 + 4096)                      # +0,5 del rango
    ev = rpn + [(0, b"\xe0" + bytes([bend_medio & 0x7F, bend_medio >> 7])), (0, b"\x90\x3c\x64"),
                (480, b"\xe0\x00\x40"), (0, b"\x80\x3c\x00"), (0, FIN)]
    f = tmp_path / "b.mid"
    f.write_bytes(smf([pista([(0, tempo(120)), (0, FIN)]), pista(ev)]))
    m = L.leer(f)
    assert L.rangos(m)[0] == [(0.0, 12.0)]
    assert L.desviacion_canal(m, 0) == [(0.0, pytest.approx(600.0)), (0.5, 0.0)]
    assert L.auditar(m)["ok"]


def test_rango_declarado_tras_la_primera_nota_empieza_en_gm(tmp_path):
    ev = [(0, b"\x90\x3c\x64"), (0, b"\xe0\x00\x60"), (240, b"\xb0\x65\x00"), (0, b"\xb0\x64\x00"), (0, b"\xb0\x06\x18"),
          (0, b"\xb0\x65\x7f"), (0, b"\xb0\x64\x7f"), (0, b"\xe0\x00\x60"), (240, b"\x80\x3c\x00"), (0, b"\xe0\x00\x40"), (0, FIN)]
    f = tmp_path / "c.mid"
    f.write_bytes(smf([pista([(0, tempo(120)), (0, FIN)]), pista(ev)]))
    m = L.leer(f)
    assert L.rangos(m)[0] == [(0.0, 2.0), (0.25, 24.0)]
    d = L.desviacion_canal(m, 0)
    assert d[0][1] == pytest.approx(100.0) and d[1][1] == pytest.approx(1200.0)   # mismo bend, distinto rango
    au = L.auditar(m)
    assert au["rango_tras_primera_nota"] == [0] and not au["ok"]


def test_eventos_tras_el_fin_no_cuentan(tmp_path):
    ev = [(0, b"\x90\x3c\x64"), (480, b"\x80\x3c\x00"), (0, FIN), (0, b"\x90\x40\x64"), (10, b"\x80\x40\x00"), (0, FIN)]
    f = tmp_path / "d.mid"
    f.write_bytes(smf([pista(ev)], formato=0))
    m = L.leer(f)
    assert [n[2] for n in L.notas(m)] == [60]
    au = L.auditar(m)
    assert au["eventos_tras_fin"] == 3 and au["nota_tras_fin"] == 1 and not au["ok"]


def test_rpn_abierto_y_bend_sin_volver(tmp_path):
    ev = [(0, b"\xb0\x65\x00"), (0, b"\xb0\x64\x00"), (0, b"\xb0\x06\x0c"), (0, b"\x90\x3c\x64"),
          (0, b"\xe0\x00\x50"), (480, b"\x80\x3c\x00"), (0, FIN)]
    f = tmp_path / "e.mid"
    f.write_bytes(smf([pista(ev)], formato=0))
    au = L.auditar(L.leer(f))
    assert au["rpn_abierto"] == [0] and au["bend_sin_volver"] == [0] and not au["ok"]


def test_no_es_midi(tmp_path):
    f = tmp_path / "x.mid"
    f.write_bytes(b"RIFF0000")
    with pytest.raises(ValueError):
        L.leer(f)


def test_coincide_con_mido_en_un_export_real(tmp_path):
    import mido

    import exportar
    pistas = [{"nombre": "A", "programa": 0, "bateria": False, "notas": [[0.0, 0.5, 60, 90], [0.25, 1.0, 64, 80]]},
              {"nombre": "D", "programa": 0, "bateria": True, "notas": [[0.0, 0.1, 36, 100]]}]
    f = exportar.escribir(pistas, 97.0, tmp_path / "r.mid")
    m = L.leer(f)
    ns = L.notas(m)
    ref, t, abiertas = [], 0.0, {}
    for msg in mido.MidiFile(str(f)):
        t += msg.time
        if msg.type == "note_on" and msg.velocity:
            abiertas[(msg.channel, msg.note)] = t
        elif msg.type in ("note_on", "note_off"):
            ref.append((abiertas.pop((msg.channel, msg.note)), t, msg.note))
    assert [(round(a, 4), round(b, 4), n) for a, b, n, *_ in ns] == sorted((round(a, 4), round(b, 4), n) for a, b, n in ref)
    assert L.auditar(m)["ok"]
