"""Lector MIDI independiente (sin mido ni pretty_midi) para auditar lo que exporta Desmezcla.

Lee el archivo byte a byte (SMF formato 0/1, PPQ, cambios de tempo, running status, sysex y meta) y ofrece tres
auditorías del pitch bend:
- rangos(): historial del RPN 0 por canal. El rango inicial es el de General MIDI (±2) salvo que se declare en el
  instante de la primera nota del canal o antes;
- desviacion_canal(): altura que suena en cada instante (nota + bend · rango), con el rango vigente en ese momento;
- auditar(): eventos después del primer end_of_track de cada pista (se ignoran y se informan), Note Off reales que
  llegan tras el fin, RPN sin cerrar, y bends fuera de una nota.
"""
from __future__ import annotations

import struct
from pathlib import Path

RANGO_GM = 2.0


def _vlq(d: bytes, i: int):
    v = 0
    while True:
        b = d[i]
        i += 1
        v = (v << 7) | (b & 0x7F)
        if not b & 0x80:
            return v, i


def leer(ruta) -> dict:
    """{"formato", "ppq", "pistas": [[evento]], "tempos": [(tick, us_por_negra)], "fuera": [...]}.
    Evento: {"tick", "pista", "tipo", "canal", ...}. Tipos: on, off, cc, bend, programa, meta, sysex."""
    d = Path(ruta).read_bytes()
    if d[:4] != b"MThd":
        raise ValueError("No es un MIDI estándar (falta MThd)")
    largo, formato, n_pistas, division = struct.unpack(">IHHH", d[4:14])
    if division & 0x8000:
        raise ValueError("División SMPTE no soportada")
    i = 8 + largo
    pistas, tempos, fuera = [], [], []
    for k in range(n_pistas):
        if d[i:i + 4] != b"MTrk":
            raise ValueError(f"Pista {k}: falta MTrk")
        ln = struct.unpack(">I", d[i + 4:i + 8])[0]
        j, fin = i + 8, i + 8 + ln
        tick, estado, evs, terminada = 0, None, [], False
        while j < fin:
            dt, j = _vlq(d, j)
            tick += dt
            b = d[j]
            if b == 0xFF:
                tipo_meta = d[j + 1]
                n, j2 = _vlq(d, j + 2)
                datos = d[j2:j2 + n]
                j = j2 + n
                ev = {"tick": tick, "pista": k, "tipo": "meta", "meta": tipo_meta, "datos": datos}
                if tipo_meta == 0x2F:
                    ev["tipo"] = "fin"
                elif tipo_meta == 0x51 and not terminada:
                    tempos.append((tick, int.from_bytes(datos, "big")))
            elif b in (0xF0, 0xF7):
                n, j2 = _vlq(d, j + 1)
                ev = {"tick": tick, "pista": k, "tipo": "sysex", "datos": d[j2:j2 + n]}
                j = j2 + n
            else:
                if b & 0x80:
                    estado = b
                    j += 1
                elif estado is None:
                    raise ValueError(f"Pista {k}: running status sin estado previo")
                alto, canal = estado & 0xF0, estado & 0x0F
                n = 1 if alto in (0xC0, 0xD0) else 2
                a = d[j]
                c = d[j + 1] if n == 2 else 0
                j += n
                if alto == 0x90 and c > 0:
                    ev = {"tipo": "on", "nota": a, "vel": c}
                elif alto in (0x80, 0x90):
                    ev = {"tipo": "off", "nota": a}
                elif alto == 0xB0:
                    ev = {"tipo": "cc", "cc": a, "valor": c}
                elif alto == 0xE0:
                    ev = {"tipo": "bend", "valor": ((c << 7) | a) - 8192}
                elif alto == 0xC0:
                    ev = {"tipo": "programa", "programa": a}
                else:
                    ev = {"tipo": "otro", "estado": alto}
                ev.update({"tick": tick, "pista": k, "canal": canal})
            if terminada:
                fuera.append(ev)          # después del primer end_of_track: no cuenta
                continue
            evs.append(ev)
            if ev["tipo"] == "fin":
                terminada = True
        pistas.append(evs)
        i = fin
    return {"formato": formato, "ppq": division, "pistas": pistas, "tempos": sorted(tempos) or [(0, 500000)],
            "fuera": fuera}


def segundos(m: dict, tick: int) -> float:
    ppq, t, ult_tick, us = m["ppq"], 0.0, 0, 500000
    for tk, nuevo in m["tempos"]:
        if tk >= tick:
            break
        t += (tk - ult_tick) * us / 1e6 / ppq
        ult_tick, us = tk, nuevo
    return t + (tick - ult_tick) * us / 1e6 / ppq


def eventos(m: dict) -> list:
    """Todos los eventos válidos en orden (tick, pista, orden dentro de la pista), con su tiempo en segundos."""
    out = []
    for evs in m["pistas"]:
        for o, ev in enumerate(evs):
            out.append({**ev, "orden": o, "t": segundos(m, ev["tick"])})
    return sorted(out, key=lambda e: (e["tick"], e["pista"], e["orden"]))


def rangos(m: dict) -> dict:
    """canal -> [(t, semitonos)] del rango de pitch bend. RPN 0 = CC101 0 + CC100 0, valor con CC6 (+CC38 cents).
    Si el canal declara un rango después de su primera nota, el tramo anterior sonó con el de GM (±2)."""
    estado, hist, primera = {}, {}, {}
    for ev in eventos(m):
        c = ev.get("canal")
        if c is None:
            continue
        if ev["tipo"] == "on":
            primera.setdefault(c, ev["t"])
        if ev["tipo"] != "cc":
            continue
        st = estado.setdefault(c, {"101": 127, "100": 127, "semi": None, "cents": 0})
        if ev["cc"] == 101:
            st["101"] = ev["valor"]
        elif ev["cc"] == 100:
            st["100"] = ev["valor"]
        elif ev["cc"] in (6, 38) and st["101"] == 0 and st["100"] == 0:
            if ev["cc"] == 6:
                st["semi"] = ev["valor"]
            else:
                st["cents"] = ev["valor"]
            hist.setdefault(c, []).append((ev["t"], (st["semi"] if st["semi"] is not None else RANGO_GM) + st["cents"] / 100))
    out = {}
    for c in set(hist) | set(primera):
        h = hist.get(c, [])
        ini = RANGO_GM
        if h and (c not in primera or h[0][0] <= primera[c]):
            # el valor declarado en el mismo instante que el primero (CC6 y CC38) cuenta como inicial
            t0 = h[0][0]
            ini = [r for t, r in h if t == t0][-1]
            h = [(t, r) for t, r in h if t > t0]
        out[c] = [(0.0, ini)] + h
    return out


def rango_en(rs: list, t: float) -> float:
    r = RANGO_GM
    for tt, v in rs:
        if tt <= t:
            r = v
        else:
            break
    return r


def desviacion_canal(m: dict, canal: int) -> list:
    """[(t, cents)] del pitch bend del canal, con el rango vigente en cada instante."""
    rs = rangos(m).get(canal, [(0.0, RANGO_GM)])
    return [(ev["t"], ev["valor"] / 8192 * 100 * rango_en(rs, ev["t"]))
            for ev in eventos(m) if ev.get("canal") == canal and ev["tipo"] == "bend"]


def notas(m: dict, canal: int | None = None) -> list:
    """[(inicio, fin, nota, vel, canal)] emparejando on/off (FIFO por nota y canal)."""
    abiertas, out = {}, []
    for ev in eventos(m):
        if ev.get("canal") is None or (canal is not None and ev["canal"] != canal):
            continue
        k = (ev["canal"], ev.get("nota"))
        if ev["tipo"] == "on":
            abiertas.setdefault(k, []).append(ev)
        elif ev["tipo"] == "off" and abiertas.get(k):
            a = abiertas[k].pop(0)
            out.append((a["t"], ev["t"], a["nota"], a["vel"], a["canal"]))
    return sorted(out)


def auditar(m: dict) -> dict:
    """Problemas que un DAW podría interpretar distinto."""
    res = {"eventos_tras_fin": len(m["fuera"]),
           "nota_tras_fin": sum(1 for e in m["fuera"] if e["tipo"] == "off"),
           "pistas_sin_fin": sum(1 for evs in m["pistas"] if not any(e["tipo"] == "fin" for e in evs)),
           "rpn_abierto": [], "rango_tras_primera_nota": [], "bend_sin_volver": []}
    ult = {}
    primera, rpn_sel = {}, {}
    for ev in eventos(m):
        c = ev.get("canal")
        if c is None:
            continue
        if ev["tipo"] == "on":
            primera.setdefault(c, ev["t"])
        if ev["tipo"] == "cc" and ev["cc"] in (100, 101):
            rpn_sel.setdefault(c, {})[ev["cc"]] = ev["valor"]
        if ev["tipo"] == "cc" and ev["cc"] == 6 and c in primera and ev["t"] > primera[c]:
            res["rango_tras_primera_nota"].append(c)
        if ev["tipo"] == "bend":
            ult[c] = ev["valor"]
    for c, sel in rpn_sel.items():
        if sel.get(100) != 127 or sel.get(101) != 127:
            res["rpn_abierto"].append(c)
    res["bend_sin_volver"] = sorted(c for c, v in ult.items() if v != 0)
    res["rango_tras_primera_nota"] = sorted(set(res["rango_tras_primera_nota"]))
    res["ok"] = not (res["nota_tras_fin"] or res["pistas_sin_fin"] or res["rpn_abierto"] or res["rango_tras_primera_nota"]
                     or res["bend_sin_volver"])
    return res
