#!/usr/bin/env python3
"""
flp.py - Escribe un proyecto de FL Studio (.flp) EXPERIMENTAL con los sonidos de la canción.

  - Un canal Sampler por sonido recortado del stem (batería: uno por pieza; instrumentos:
    uno por zona de notas, con su nota raíz para que las notas queden en su altura real).
  - Un pattern por parte e instrumento ("Coro 1 · Bajo"); montada POR PARTES (musica/partes.py), uno por
    frase distinta e instrumento ("Drop · A · Bajo") y las repeticiones reutilizan el mismo pattern.
  - Playlist ordenado: una pista por instrumento, cada parte en su compás, y marcadores
    con el nombre de cada parte.

El formato .flp no es público. Los bloques que no se generan (datos del proyecto, pistas del
Playlist y mezclador) se toman de un proyecto real guardado por FL Studio 20.8
(plantillas/fl20_base.flp). Si tu FL no lo abriera, usa el paquete de importación (MIDI + SF2).

  python flp.py carpeta_salida
"""
from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent
PLANTILLA = BASE / "plantillas" / "fl20_base.flp.b64.txt"   # el .flp de referencia, en base64
PPQ = 96
MAX_ZONAS = 12  # canales por instrumento (medido: 6 -> 0.788, 16 -> 0.792 de parecido en Neon Static)
COLORES = [0x5C7AFF, 0x3FB6A8, 0xF5A524, 0xF05D7A, 0x9B6BE8, 0x2FA36B, 0xE07B39, 0x5AA7D6]


# ----------------------------------------------------------------------------- eventos
def leer_eventos(ruta: Path):
    b = Path(ruta).read_bytes()
    if str(ruta).endswith(".b64.txt"):
        import base64
        b = base64.b64decode(b)
    if b[:4] != b"FLhd":
        raise ValueError("No es un archivo FLP")
    hl = struct.unpack("<I", b[4:8])[0]
    cab = struct.unpack("<hHH", b[8:14])
    if b[8 + hl:12 + hl] != b"FLdt":
        raise ValueError("FLP sin bloque de datos")
    i, ev = 16 + hl, []
    while i < len(b):
        idn = b[i]
        i += 1
        if idn < 64:
            v = b[i:i + 1]; i += 1
        elif idn < 128:
            v = b[i:i + 2]; i += 2
        elif idn < 192:
            v = b[i:i + 4]; i += 4
        else:
            n = s = 0
            while True:
                c = b[i]; i += 1
                n |= (c & 0x7F) << s; s += 7
                if not c & 0x80:
                    break
            v = b[i:i + n]; i += n
        ev.append((idn, bytes(v)))
    return cab, ev


def codificar(ev) -> bytes:
    out = bytearray()
    for idn, v in ev:
        out.append(idn)
        if idn >= 192:
            n = len(v)
            while True:
                byte = n & 0x7F
                n >>= 7
                out.append(byte | (0x80 if n else 0))
                if not n:
                    break
        else:
            esperado = 1 if idn < 64 else 2 if idn < 128 else 4
            assert len(v) == esperado, (idn, len(v))
        out += v
    return bytes(out)


def u8(i, x): return (i, struct.pack("<B", x & 0xFF))
def u16(i, x): return (i, struct.pack("<H", x & 0xFFFF))
def u32(i, x): return (i, struct.pack("<I", x & 0xFFFFFFFF))
def txt(i, s): return (i, (s + "\0").encode("utf-16-le"))


def nota(pos, canal, largo, tecla, vel, fino=120):
    """Formato de nota de FL 20 (24 bytes)."""
    return struct.pack("<IHHIHHBBBBBBBB", pos, 0x4000, canal, largo, tecla, 0, fino, 0, 64, 0, 64,
                       max(1, min(128, round(vel * 128 / 127))), 128, 128)


def clip(pos, patron, largo, pista):
    """Elemento del Playlist de FL 20 (32 bytes): un pattern colocado en una pista."""
    return (struct.pack("<IHHIHH", pos, 20480, 20480 + patron, largo, 499 - pista, 0) + bytes([120, 0]) +
            struct.pack("<H", 64) + bytes([64, 100, 128, 128]) + b"\xff\xff\xff\xff" * 2)


# ----------------------------------------------------------------------------- proyecto
def escribir(salida: Path, nombre: str, datos: dict, secciones: list[dict], tempo: float, desfase: float = 0.0,
             destino: Path | None = None, arreglo: list[dict] | None = None) -> Path:
    """arreglo (de musica/partes.py): la canción montada por partes. Cada frase va en su sitio del Playlist y
    las frases con las mismas notas en un instrumento usan EL MISMO pattern (como se hace a mano en FL)."""
    salida = Path(salida)
    idx = json.loads((salida / "sonidos" / "sonidos.json").read_text())
    destino = Path(destino or salida / "fl_studio")
    if destino.exists():
        shutil.rmtree(destino)
    (destino / "Samples").mkdir(parents=True)
    _, plantilla = leer_eventos(PLANTILLA)

    seg = lambda t: int(round(max(0.0, t) * tempo / 60 * PPQ))  # segundos -> ticks
    con_sonido = {e["pista"]: e for e in idx["pistas"]}

    # 1. canales (un Sampler por sonido)
    sampler_ini = max(k for k, (i, v) in enumerate(plantilla) if i == 64 and k < next(
        j for j, (ii, vv) in enumerate(plantilla) if ii == 196))
    sampler_fin = next(k for k, (i, v) in enumerate(plantilla) if i == 196 and k > sampler_ini) + 1
    bloque = plantilla[sampler_ini:sampler_fin]
    canales = []          # (nombre, ruta_wav, raiz)
    rutas_canal = {}      # pista -> lista de (lo, hi, nº canal, raiz, cents)
    tramos = secciones or [{"nombre": "Canción", "inicio": 0.0, "fin": max(
        (n[1] for p in datos["pistas"] for n in p["notas"]), default=1.0)}]

    def variante(ent, sc):
        """Los sonidos recortados en esta misma parte de la canción (coinciden en el tiempo)."""
        for v in (ent.get("secciones") or {}).values():
            comun = min(v["fin"], sc["fin"]) - max(v["inicio"], sc["inicio"])
            if comun > 0.8 * max(v["fin"] - v["inicio"], sc["fin"] - sc["inicio"]):
                return v
        return None

    def canales_de(i, p, muestras, sufijo=""):
        muestras = sorted((dict(m) for m in muestras), key=lambda m: m["raiz"])
        if not p["bateria"] and len(muestras) > MAX_ZONAS:
            paso = (len(muestras) - 1) / (MAX_ZONAS - 1)
            muestras = [muestras[round(k * paso)] for k in range(MAX_ZONAS)]
        if not p["bateria"]:
            for k, m in enumerate(muestras):  # zonas hasta la mitad entre raíces vecinas
                m["lo"] = 0 if k == 0 else (muestras[k - 1]["raiz"] + m["raiz"]) // 2 + 1
                m["hi"] = 127 if k == len(muestras) - 1 else (m["raiz"] + muestras[k + 1]["raiz"]) // 2
        lista = []
        for m in muestras:
            origen = salida / "sonidos" / m["archivo"]
            nom_wav = f"{i + 1:02d} {p['nombre']} - {Path(m['archivo']).stem}.wav".replace("/", "-")
            shutil.copy(origen, destino / "Samples" / nom_wav)
            etiqueta = f"{p['nombre']}{sufijo} · {m.get('pieza') or Path(m['archivo']).stem.split('_')[-1]}"
            canales.append((etiqueta[:40], str((destino / "Samples" / nom_wav).resolve()), int(m["raiz"])))
            lista.append((int(m["lo"]), int(m["hi"]), len(canales) - 1, int(m["raiz"]), int(m.get("cents", 0))))
        return lista

    for i, p in enumerate(datos["pistas"]):
        ent = con_sonido.get(i)
        if not ent:
            continue
        rutas_canal[i] = canales_de(i, p, ent["muestras"])
        # sonidos propios de una sección (si allí el instrumento suena distinto)
        for k, sc in enumerate(tramos):
            var = variante(ent, sc) if secciones else None
            if var:
                rutas_canal[(i, k)] = canales_de(i, p, var["muestras"], f" ({sc['nombre']})")

    def canal_de(i, tecla, k=None):
        zonas_ = rutas_canal.get((i, k)) or rutas_canal.get(i, [])
        for lo, hi, c, raiz, cents in zonas_:
            if lo <= tecla <= hi:
                return c, raiz, cents
        if zonas_:
            lo, hi, c, raiz, cents = min(zonas_, key=lambda z: abs(z[3] - tecla))
            return c, raiz, cents
        return None

    eventos_canales = []
    for k, (nom, ruta, raiz) in enumerate(canales):
        for idn, v in bloque:
            if idn == 64:
                eventos_canales.append(u16(64, k))
            elif idn == 203:
                eventos_canales.append(txt(203, nom))
            elif idn == 196:
                eventos_canales.append(u32(135, raiz))      # nota raíz del sample
                eventos_canales.append(txt(196, ruta))
            else:
                eventos_canales.append((idn, v))

    # 2. patterns: uno por parte e instrumento (o, por partes, uno por frase distinta e instrumento)
    patrones = []   # (iid, nombre, notas_bytes, pista, inicio_ticks, largo_ticks, color)
    clips = []      # (iid, pista, inicio_ticks, largo_ticks)
    vistos = {}     # (pista, notas) -> iid  (patterns repetidos)
    iid = 1
    if arreglo:
        bloques = []
        for a in arreglo:
            k = a.get("s")
            if k is None:
                k = next((j for j, sc in enumerate(tramos) if sc["inicio"] - 0.05 <= a["inicio"] < sc["fin"]), None)
            bloques.append(({"nombre": f"{a['seccion']} · {a.get('letra', '')}".strip(" ·"), "inicio": a["inicio"],
                             "fin": a["fin"], "pattern": a.get("pattern"), "seccion": a["seccion"],
                             "letras": a.get("letras")}, k))
    else:
        bloques = [(sc, k) for k, sc in enumerate(tramos)]
    for sc, k in bloques:
        ini_t = seg(sc["inicio"] + desfase)
        largo = max(PPQ, seg(sc["fin"] + desfase) - ini_t)
        for i, p in enumerate(datos["pistas"]):
            if i not in rutas_canal:
                continue
            # misma frase (misma letra) = mismo pattern; aparte solo si esa sección usa otros sonidos
            letra_i = (sc.get("letras") or [None] * (i + 1))[i] if arreglo else None
            clave = (i, letra_i or sc.get("pattern"), k if (i, k) in rutas_canal else None) if arreglo else None
            if clave is not None and clave in vistos:
                if vistos[clave]:
                    clips.append((vistos[clave][0], i, ini_t, vistos[clave][1]))
                continue
            notas = bytearray()
            for n in p["notas"]:
                if not (sc["inicio"] - 0.02 <= n[0] < sc["fin"] - 0.02):
                    continue
                destino_canal = canal_de(i, int(n[2]), k)
                if destino_canal is None:
                    continue
                c, raiz, cents = destino_canal
                pos = seg(n[0] + desfase) - ini_t
                dur = max(1, min(seg(n[1] + desfase), ini_t + largo) - seg(n[0] + desfase))
                notas += nota(max(0, pos), c, dur, int(n[2]), int(n[3]), max(0, min(240, 120 - cents)))
            if not notas:
                if clave is not None:
                    vistos[clave] = None
                continue
            if arreglo and (i, largo, bytes(notas)) in vistos:      # otra letra pero las mismas notas (p. ej. batería)
                vistos[clave] = vistos[(i, largo, bytes(notas))]
                clips.append((vistos[clave][0], i, ini_t, largo))
                continue
            nombre_pt = f"{sc['seccion']} · {letra_i} · {p['nombre']}" if letra_i else f"{sc['nombre']} · {p['nombre']}"
            patrones.append((iid, nombre_pt[:60], bytes(notas), i, ini_t, largo,
                             COLORES[i % len(COLORES)]))
            clips.append((iid, i, ini_t, largo))
            if clave is not None:
                vistos[clave] = vistos[(i, largo, bytes(notas))] = (iid, largo)
            iid += 1

    # 3. arreglo: Playlist + marcadores + pistas con nombre
    pistas_usadas = sorted({pt[3] for pt in patrones})
    fila = {i: k for k, i in enumerate(pistas_usadas)}
    playlist = b"".join(clip(ini, pid, largo, fila[i]) for pid, i, ini, largo in sorted(clips, key=lambda c: (c[2], c[1])))
    marcadores = []
    for sc in tramos:
        marcadores += [u32(148, seg(sc["inicio"] + desfase)), u8(33, 4), u8(34, 4), txt(205, sc["nombre"])]
    arr1 = next(k for k, (i, v) in enumerate(plantilla) if i == 99)
    datos_pistas = [v for i, v in plantilla[arr1:] if i == 238][:500]
    pistas_ev = []
    for t, d in enumerate(datos_pistas):
        pistas_ev.append((238, d))
        if t < len(pistas_usadas):
            pistas_ev.append(txt(239, datos["pistas"][pistas_usadas[t]]["nombre"]))

    # 4. ensamblar en el orden en que lo guarda FL
    primer_patron = next(k for k, (i, v) in enumerate(plantilla) if i == 65)
    prefijo = []
    for idn, v in plantilla[:primer_patron]:
        if idn == 156:
            v = struct.pack("<I", int(round(tempo * 1000)))
        elif idn == 194:
            v = (nombre + "\0").encode("utf-16-le")
        elif idn == 195:
            v = ("Creado con Desmezcla: MIDI y sonidos sacados de la canción.\0").encode("utf-16-le")
        elif idn in (197, 206, 207):
            v = ("Desmezcla\0" if idn == 206 else "\0").encode("utf-16-le")
        prefijo.append((idn, v))
    ev = list(prefijo)
    for pid, nom, notas_b, *_ in patrones:
        ev += [u16(65, pid), (224, notas_b)]
    ev += eventos_canales
    for pid, nom, _, _, _, _, color in patrones:
        ev += [u16(65, pid), txt(193, nom), u32(150, color)]
    ev += [u16(99, 0), txt(241, "Arrangement"), u8(36, 0), (233, playlist)] + marcadores + pistas_ev
    mixer = next(k for k, (i, v) in enumerate(plantilla) if i == 100)
    resto = list(plantilla[mixer:])
    resto[0] = u16(100, 0)  # arreglo activo: el único que escribimos
    ev += resto

    cuerpo = codificar(ev)
    cabecera = b"FLhd" + struct.pack("<IhHH", 6, 0, len(canales), PPQ)
    ruta = destino / f"{nombre}.flp"
    ruta.write_bytes(cabecera + b"FLdt" + struct.pack("<I", len(cuerpo)) + cuerpo)
    return ruta


def verificar(ruta: Path) -> dict:
    """Relee el .flp y comprueba que todo lo escrito es coherente."""
    cab, ev = leer_eventos(Path(ruta))
    canales = [v for i, v in ev if i == 64]
    rutas = [v.decode("utf-16-le").rstrip("\0") for i, v in ev if i == 196]
    notas = sum(len(v) // 24 for i, v in ev if i == 224)
    clips = [v for i, v in ev if i == 233 and v]
    n_clips = sum(len(v) // 32 for v in clips)
    faltan = [r for r in rutas if not Path(r).exists()]
    ids_patron = {struct.unpack("<H", v)[0] for i, v in ev if i == 65}
    ok_clips = all(struct.unpack("<H", c[i * 32 + 6:i * 32 + 8])[0] - 20480 in ids_patron
                   for c in clips for i in range(len(c) // 32))
    return {"canales": len(canales), "cabecera_canales": cab[1], "samples": len(rutas), "samples_faltan": len(faltan),
            "notas": notas, "patterns": len(ids_patron), "clips": n_clips, "clips_validos": ok_clips,
            "marcadores": sum(1 for i, v in ev if i == 205)}


if __name__ == "__main__":
    sal = Path(sys.argv[1])
    datos = json.loads((sal / "correccion.json").read_text())
    res = json.loads((sal / "resumen.json").read_text())
    secs = json.loads((sal / "secciones.json").read_text())
    r = escribir(sal, "Prueba", datos, secs["secciones"], secs.get("tempo") or res["tempo"])
    print(r, verificar(r))
