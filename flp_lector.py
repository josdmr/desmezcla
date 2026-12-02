"""flp_lector.py - Lee proyectos de FL Studio (.flp, FL 20 a 26) para sacar sus notas reales en segundos.

Sirve para que la IA aprenda de tus proyectos: subes el .flp de una canción que ya convertiste y la app compara
lo que transcribió con lo que de verdad tocaste (Centro de aprendizaje).

Formato (eventos TLV): id <64 = 1 byte, <128 = 2, <192 = 4, >=192 = longitud varint.
FL 26 guarda el evento 172 con 3 bytes (comprobado: así el archivo se lee de principio a fin y el número
de canales coincide con la cabecera).
"""
from __future__ import annotations

import struct
from pathlib import Path


def eventos(ruta: Path):
    b = Path(ruta).read_bytes()
    assert b[:4] == b"FLhd"
    hl = struct.unpack("<I", b[4:8])[0]
    fmt, n_canales, ppq = struct.unpack("<hHH", b[8:14])
    i, ev = 16 + hl, []
    version = None
    while i < len(b):
        idn = b[i]
        i += 1
        if idn == 172 and version and int(version.split(".")[0]) >= 26:
            n = 3
        elif idn < 64:
            n = 1
        elif idn < 128:
            n = 2
        elif idn < 192:
            n = 4
        else:
            n = s = 0
            while True:
                c = b[i]
                i += 1
                n |= (c & 0x7F) << s
                s += 7
                if not c & 0x80:
                    break
        v = b[i:i + n]
        i += n
        if idn == 199:
            version = v.decode("ascii", "replace").rstrip("\0")
        ev.append((idn, v))
    return {"ppq": ppq, "canales_cab": n_canales, "version": version, "eventos": ev, "completo": i == len(b)}


def _txt(v: bytes) -> str:
    try:
        return v.decode("utf-16-le").rstrip("\0")
    except UnicodeDecodeError:
        return v.decode("latin-1").rstrip("\0")


def leer(ruta: Path) -> dict:
    d = eventos(ruta)
    ev, ppq = d["eventos"], d["ppq"]
    tempo = next((struct.unpack("<I", v)[0] / 1000 for i, v in ev if i == 156), None)
    if tempo is None:
        gruesa = next((struct.unpack("<H", v)[0] for i, v in ev if i == 66), None)
        fina = next((struct.unpack("<H", v)[0] for i, v in ev if i == 93), 0)
        tempo = gruesa + fina / 1000 if gruesa else None
    canales, actual = {}, None
    patrones, pat = {}, None
    arreglos, arr = [], None
    nombres_pat = {}
    for idn, v in ev:
        if idn == 64:                                   # canal nuevo
            actual = struct.unpack("<H", v)[0]
            canales.setdefault(actual, {"iid": actual, "nombre": None, "plugin": None, "tipo": None, "sample": None})
        elif idn == 21 and actual is not None:          # tipo de canal
            canales[actual]["tipo"] = v[0]
        elif idn == 201 and actual is not None:         # nombre del plugin
            canales[actual]["plugin"] = _txt(v)
        elif idn == 203 and actual is not None:         # nombre del canal
            canales[actual]["nombre"] = _txt(v)
        elif idn == 215 and actual is not None and len(v) >= 44:   # parámetros: arpegiador (0 = apagado)
            canales[actual]["arp"] = struct.unpack("<I", v[40:44])[0]
        elif idn == 196 and actual is not None:         # sample
            canales[actual]["sample"] = _txt(v)
        elif idn == 65:                                 # pattern
            pat = struct.unpack("<H", v)[0]
        elif idn == 224 and pat is not None:            # notas del pattern
            notas = []
            for k in range(len(v) // 24):
                pos, flags, canal, largo, tecla, grupo, fino, _, rel, midi_c, pan, vel, mx, my = struct.unpack(
                    "<IHHIHHBBBBBBBB", v[k * 24:(k + 1) * 24])
                notas.append({"pos": pos, "canal": canal, "largo": largo, "tecla": tecla, "vel": vel, "fino": fino})
            patrones.setdefault(pat, []).extend(notas)
        elif idn == 193 and pat is not None:
            nombres_pat[pat] = _txt(v)
        elif idn == 99:                                 # arreglo nuevo
            arr = {"iid": struct.unpack("<H", v)[0], "items": [], "nombre": None}
            arreglos.append(arr)
        elif idn == 241 and arr is not None:
            arr["nombre"] = _txt(v)
        elif idn == 233 and arr is not None and v:
            tam = next((t for t in (88, 80, 60, 32) if len(v) % t == 0 and (t != 32 or len(v) % 60)), 32)
            for k in range(len(v) // tam):
                x = v[k * tam:(k + 1) * tam]
                pos, base, item, largo, pista, grupo = struct.unpack("<IHHIHH", x[:16])
                flags = struct.unpack("<H", x[18:20])[0]
                ini_off, fin_off = struct.unpack("<ff", x[24:32])
                arr["items"].append({"pos": pos, "patron": item - base if item >= base else None,
                                     "canal": item if item < base else None, "largo": largo, "pista": 499 - pista,
                                     "silenciado": bool(flags & 0x2000), "ini_off": ini_off, "fin_off": fin_off,
                                     "tam": tam})
    num = next((v[0] for i, v in ev if i == 17), 4)
    den = next((v[0] for i, v in ev if i == 18), 4)
    return {**{k: d[k] for k in ("ppq", "canales_cab", "version", "completo")}, "tempo": tempo, "compas": (num, den),
            "canales": canales, "patrones": patrones, "nombres_patrones": nombres_pat, "arreglos": arreglos}


def notas_cancion(p: dict, arreglo: int = 0, tempo: float | None = None) -> dict:
    """Notas reales en segundos por canal: cada clip de pattern del Playlist (sin silenciar) toca las notas del
    pattern que caen dentro del clip (con su recorte inicial)."""
    tempo = tempo or p["tempo"]
    ppq = p["ppq"]
    seg = lambda t: t * 60.0 / (tempo * ppq)
    a = p["arreglos"][arreglo]
    por_canal = {}
    for it in a["items"]:
        if it["patron"] is None or it["silenciado"] or it["patron"] not in p["patrones"] or it["pos"] >= 2 ** 30:
            continue
        off = it["ini_off"] if it["ini_off"] >= 0 else 0
        off = int(off) if off == off else 0               # NaN -> 0
        for n in p["patrones"][it["patron"]]:
            rel = n["pos"] - off
            if rel < 0 or rel >= it["largo"]:
                continue
            ini = it["pos"] + rel
            fin = ini + min(n["largo"], it["largo"] - rel)
            por_canal.setdefault(n["canal"], []).append([seg(ini), seg(max(fin, ini + 1)), n["tecla"], n["vel"]])
    for c in por_canal:
        por_canal[c].sort()
    return por_canal


def verdad(ruta: Path) -> dict:
    """Notas melódicas por canal (los canales Sampler, normalmente batería, van aparte) y datos del proyecto."""
    p = leer(ruta)
    if not p["arreglos"] or not p["tempo"]:
        raise ValueError("No encuentro el Playlist o el tempo en este proyecto.")
    nc = notas_cancion(p)
    melodicas, bateria = {}, []
    for k, v in nc.items():
        ch = p["canales"].get(k, {})
        if ch.get("tipo") == 0:
            bateria += v
        else:
            melodicas[f"{k:02d} {ch.get('nombre') or ch.get('plugin') or 'Canal'}"] = v
    return {"version": p["version"], "tempo": p["tempo"], "compas": p["compas"], "melodicas": melodicas,
            "bateria": bateria, "notas": sum(len(v) for v in melodicas.values()),
            "audio_en_playlist": sum(1 for a in p["arreglos"] for it in a["items"]
                                     if it["canal"] is not None and not it["silenciado"] and it["pos"] < 2 ** 30)}
