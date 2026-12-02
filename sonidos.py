#!/usr/bin/env python3
"""
sonidos.py - Saca los sonidos reales de cada stem y crea instrumentos sampleados.

Para cada pista del MIDI:
  - Instrumentos con tono: elige las notas más limpias (sin otras notas encima),
    repartidas por todo el registro, las recorta del stem, mide su afinación fina y,
    si el sonido es sostenido, crea un bucle sin cortes para que las notas largas sigan sonando.
  - Batería: elige el golpe más limpio de cada pieza (bombo, caja, hi-hat...).

Escribe:
  sonidos/<pista>/*.wav           los recortes
  sonidos/<pista>.sf2 y .sfz      instrumento sampleado (FL Studio: Fruity Soundfont Player)
  sonidos/Cancion completa.sf2    todas las pistas en un solo SoundFont (programa = nº de pista)
  sonidos/sonidos.json            índice para la app

  python sonidos.py carpeta_salida
"""
from __future__ import annotations

import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

SR = 44100
MAX_MUESTRAS = 24          # por pista
SEPARACION = 1             # raíces cada 2 semitonos o más (Neon Static: 0.808 -> 0.813 de parecido)
NOMBRES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
GM_BATERIA = {35: "bombo", 36: "bombo", 37: "caja", 38: "caja", 40: "caja", 39: "palmas",
              42: "hihat_cerrado", 44: "hihat_pedal", 46: "hihat_abierto", 49: "plato", 57: "plato_2",
              51: "ride", 52: "china", 55: "splash", 41: "tom_1", 43: "tom_2", 45: "tom_3", 47: "tom_4",
              48: "tom_5", 50: "tom_6"}
COLA_BATERIA = {"plato": 2.5, "plato_2": 2.5, "ride": 1.8, "china": 2.0, "splash": 1.5, "hihat_abierto": 0.9}


def slug(t: str) -> str:
    t = re.sub(r"[^\w\- ]", "", t, flags=re.UNICODE).strip().replace(" ", "_")
    return t or "pista"


def nombre_nota(p: int) -> str:
    return f"{NOMBRES[p % 12]}{p // 12 - 1}"


# ----------------------------------------------------------------------------- utilidades de audio
def cargar(ruta: Path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(ruta), sr=SR, mono=True)
    return y.astype(np.float32)


def fundidos(x: np.ndarray, ini_ms=2.0, fin_ms=30.0) -> np.ndarray:
    x = x.copy()
    a = min(len(x), int(SR * ini_ms / 1000))
    b = min(len(x), int(SR * fin_ms / 1000))
    if a:
        x[:a] *= np.linspace(0, 1, a)
    if b:
        x[-b:] *= np.linspace(1, 0, b)
    return x


def normalizar(x: np.ndarray, pico=0.89) -> np.ndarray:
    m = np.abs(x).max()
    return x * (pico / m) if m > 1e-6 else x


def afinacion(x: np.ndarray, p: int) -> int:
    """Desviación en cents respecto a la nota MIDI p (para el SoundFont)."""
    import librosa
    seg = x[int(0.02 * SR): int(0.35 * SR)]
    if len(seg) < 2048:
        return 0
    f0 = librosa.yin(seg, fmin=librosa.midi_to_hz(p - 1.5), fmax=librosa.midi_to_hz(p + 1.5), sr=SR,
                     frame_length=2048)
    f0 = f0[np.isfinite(f0)]
    if not f0.size:
        return 0
    cents = 1200 * np.log2(np.median(f0) / librosa.midi_to_hz(p))
    return int(np.clip(round(cents), -50, 50))


def inicio_real(y: np.ndarray, t: float) -> int:
    """Retrocede hasta el punto más silencioso justo antes del ataque (máx. 15 ms)."""
    i = int(t * SR)
    a = max(0, i - int(0.015 * SR))
    if i <= a:
        return max(0, i)
    env = np.abs(y[a:i + int(0.004 * SR)])
    if not env.size:
        return i
    w = 64
    suave = np.convolve(env, np.ones(w) / w, mode="same")
    return a + int(np.argmin(suave[: max(1, i - a)]))


def crear_bucle(x: np.ndarray, p: int):
    """Si el sonido se sostiene, busca un bucle sin cortes. Devuelve (x, inicio, fin) o (x, None, None)."""
    if len(x) < int(0.5 * SR):
        return x, None, None
    import librosa
    rms = librosa.feature.rms(y=x, frame_length=1024, hop_length=256)[0]
    if rms.max() <= 0:
        return x, None, None
    n = len(rms)
    sostenido = 20 * np.log10(rms[int(n * 0.6):int(n * 0.9)].mean() / rms.max() + 1e-9)
    if sostenido < -14:  # se apaga rápido (piano, guitarra punteada): sin bucle
        return x, None, None
    periodo = SR / librosa.midi_to_hz(p)
    fin = int(len(x) * 0.88)
    largo = int(round(max(1, round(0.2 * SR / periodo)) * periodo))
    ini = fin - largo
    if ini < int(0.15 * SR):
        return x, None, None
    # afina el bucle al cruce por cero más cercano
    def cruce(i):
        z = np.where(np.diff(np.signbit(x[max(1, i - 200):i + 200])))[0]
        return (max(1, i - 200) + z[np.argmin(np.abs(z + max(1, i - 200) - i))]) if z.size else i
    ini, fin = cruce(ini), cruce(fin)
    cf = min(int(0.04 * SR), (fin - ini) // 2)
    x = x.copy()
    if cf > 16 and ini - cf > 0:
        f_in = np.linspace(0, 1, cf)
        x[fin - cf:fin] = x[fin - cf:fin] * (1 - f_in) + x[ini - cf:ini] * f_in
    return x[:fin + int(0.05 * SR)], int(ini), int(fin)


# ----------------------------------------------------------------------------- selección de notas
def elegir_notas(notas_pista, notas_stem, y):
    """Notas candidatas ordenadas por limpieza: sin otras notas del stem encima."""
    cands = []
    starts = np.array(sorted(m[0] for m in notas_stem)) if notas_stem else np.zeros(0)
    for n in notas_pista:
        s, e, p, v = n[:4]
        dur = e - s
        if dur < 0.08:
            continue
        # cuánto puedo recortar antes de que empiece otra nota del stem
        sig = starts[np.searchsorted(starts, s + 0.02):]
        hasta = (sig[0] if sig.size else s + 3.0) - s
        encima = sum(1 for m in notas_stem if m is not n and m[0] < s + min(dur, 0.5) and m[1] > s + 0.01)
        largo = min(hasta, dur + 0.35, 3.0)
        if largo < 0.12:
            continue
        puntos = (2.0 if encima == 0 else 1.0 / (1 + encima)) + min(largo, 1.5) + v / 127
        cands.append((puntos, s, e, int(p), int(v), largo, encima))
    cands.sort(reverse=True)
    return cands


def repartir_raices(cands, usados: list[int]):
    """Escoge notas para cubrir todo el registro usado (cada tono a ≤3 semitonos de una muestra)."""
    elegidas = []
    raices = []
    for c in cands:
        p = c[3]
        if any(abs(p - r) <= SEPARACION for r in raices):
            continue
        elegidas.append(c)
        raices.append(p)
        if len(elegidas) >= MAX_MUESTRAS:
            break
    # garantiza cobertura: si un tono usado queda lejos, añade la mejor nota cercana
    for u in sorted(set(usados)):
        if raices and min(abs(u - r) for r in raices) <= 4:
            continue
        cerca = [c for c in cands if abs(c[3] - u) <= 2 and c[3] not in raices]
        if cerca and len(elegidas) < MAX_MUESTRAS + 6:
            elegidas.append(cerca[0])
            raices.append(cerca[0][3])
    elegidas.sort(key=lambda c: c[3])
    return elegidas


def zonas(raices: list[int]):
    """Rango de teclas de cada muestra: hasta la mitad del camino a la vecina."""
    res = []
    for i, r in enumerate(raices):
        lo = 0 if i == 0 else (raices[i - 1] + r) // 2 + 1
        hi = 127 if i == len(raices) - 1 else (r + raices[i + 1]) // 2
        res.append((lo, hi))
    return res


# ----------------------------------------------------------------------------- extracción
def origenes(p: dict) -> list:
    """Stem de origen de cada nota de la pista (las pistas reconstruidas mezclan stems)."""
    o = p.get("origen")
    if o and len(o) == len(p["notas"]):
        return o
    return [p.get("fuente") or p["stem"]] * len(p["notas"])


def extraer(salida: Path, archivo: str | None = None, progreso=None) -> dict:
    salida = Path(salida)
    if archivo is None:
        archivo = "edicion.json" if (salida / "edicion.json").exists() else (
            "correccion.json" if (salida / "correccion.json").exists() else "resumen.json")
    datos = json.loads((salida / archivo).read_text())
    pistas = datos["pistas"]
    destino = salida / "sonidos"
    if destino.exists():
        import shutil
        shutil.rmtree(destino)
    destino.mkdir(parents=True)

    audio_cache: dict[str, np.ndarray] = {}
    def audio(stem):
        if stem not in audio_cache:
            r = salida / "stems" / f"{stem}.wav"
            audio_cache[stem] = cargar(r) if r.exists() else np.zeros(SR, dtype=np.float32)
        return audio_cache[stem]

    import soundfile as sf
    indice = {"origen": archivo, "pistas": []}
    for i, p in enumerate(pistas):
        if progreso:
            progreso(i / max(1, len(pistas)), f"Recortando sonidos de {p['nombre']}...")
        fuente = p.get("fuente") or p["stem"]  # pista reconstruida: el stem del que sale su sonido
        y = audio(fuente)
        carpeta = destino / f"{i + 1:02d}_{slug(p['nombre'])}"
        carpeta.mkdir()
        muestras = []
        if p["bateria"]:
            todas = sorted(p["notas"], key=lambda n: n[0])
            t_all = np.array([n[0] for n in todas])
            por_pieza: dict[int, list] = {}
            for n in todas:
                por_pieza.setdefault(int(n[2]), []).append(n)
            for nota, golpes in sorted(por_pieza.items()):
                pieza = GM_BATERIA.get(nota, f"pieza_{nota}")
                cola = COLA_BATERIA.get(pieza, 0.6)
                mejores = []
                for g in golpes:
                    s = g[0]
                    otros = t_all[(t_all > s - 0.03) & (t_all < s + 0.12) & (np.abs(t_all - s) > 1e-4)]
                    sig = t_all[t_all > s + 0.03]
                    hueco = (sig[0] - s) if sig.size else cola
                    puntos = (2.0 if otros.size == 0 else 0.0) + min(hueco, cola) / cola + g[3] / 127
                    mejores.append((puntos, s, min(hueco, cola)))
                mejores.sort(reverse=True)
                _, s, largo = mejores[0]
                a = inicio_real(y, s)
                x = y[a:a + int(max(0.08, largo) * SR)]
                if len(x) < 256:
                    continue
                x = normalizar(fundidos(x, 0.5, 25))
                nombre = f"{pieza}.wav"
                sf.write(str(carpeta / nombre), x, SR, subtype="PCM_16")
                muestras.append({"archivo": f"{carpeta.name}/{nombre}", "raiz": nota, "cents": 0,
                                 "lo": nota, "hi": nota, "bucle": None, "pieza": pieza})
        else:
            notas_stem = [n for q in pistas if not q["bateria"] for n, o in zip(q["notas"], origenes(q))
                          if o == fuente]
            propias = [n for n, o in zip(p["notas"], origenes(p)) if o == fuente] or p["notas"]
            cands = elegir_notas(propias, notas_stem, y)
            elegidas = repartir_raices(cands, [int(n[2]) for n in p["notas"]])
            for (_, s, e, nota, v, largo, encima), (lo, hi) in zip(elegidas, zonas([c[3] for c in elegidas])):
                a = inicio_real(y, s)
                x = y[a:a + int(largo * SR)]
                if len(x) < 1024:
                    continue
                x = fundidos(x, 2, 40)
                x, bi, bf = crear_bucle(x, nota)
                x = normalizar(x)
                cents = afinacion(x, nota)
                nombre = f"{nombre_nota(nota).replace('#', 's')}.wav"
                sf.write(str(carpeta / nombre), x, SR, subtype="PCM_16")
                muestras.append({"archivo": f"{carpeta.name}/{nombre}", "raiz": nota, "cents": cents,
                                 "lo": lo, "hi": hi, "bucle": [bi, bf] if bi is not None else None,
                                 "limpia": encima == 0})
        if not muestras:
            continue
        entrada = {"pista": i, "nombre": p["nombre"], "stem": p["stem"], "bateria": p["bateria"],
                   "carpeta": carpeta.name, "muestras": muestras}
        datos_sf = [(m, sf.read(str(destino / m["archivo"]), dtype="int16")[0]) for m in muestras]
        escribir_sf2(destino / f"{carpeta.name}.sf2", p["nombre"], [(entrada, datos_sf)])
        escribir_sfz(destino / f"{carpeta.name}.sfz", entrada)
        entrada["sf2"] = f"{carpeta.name}.sf2"
        entrada["sfz"] = f"{carpeta.name}.sfz"
        indice["pistas"].append(entrada)

    # sonidos por sección: si en una parte el instrumento suena distinto, se recorta ahí también
    try:
        variantes_por_seccion(salida, pistas, indice, audio, progreso)
    except Exception as e:  # nunca deja sin sonidos por esto
        print("Sonidos por sección no disponibles:", e)

    # SoundFont con la canción completa: preset = número de pista (batería también en banco 128)
    todo = []
    for ent in indice["pistas"]:
        datos_sf = [(m, sf.read(str(destino / m["archivo"]), dtype="int16")[0]) for m in ent["muestras"]]
        todo.append((ent, datos_sf))
    if todo:
        escribir_sf2(destino / "Cancion completa.sf2", "Desmezcla", todo, programa_por_pista=True)
    (destino / "sonidos.json").write_text(json.dumps(indice, ensure_ascii=False, indent=1))
    if progreso:
        progreso(1.0, "Sonidos listos")
    return indice


# ----------------------------------------------------------------------------- sonidos por sección
MAX_VARIANTES = 4      # samples por sección y pista
MEJORA_MINIMA = 0.01   # cuánto más se tiene que parecer el sonido de la sección para usarlo


def variantes_por_seccion(salida: Path, pistas, indice, audio, progreso=None):
    """Para cada pista y sección: recorta samples de esa sección, toca las notas de la sección con
    ellos y con los sonidos generales, y se queda con los que más se parecen al stem en esa parte."""
    sj = salida / "secciones.json"
    if not sj.exists():
        return
    secs = json.loads(sj.read_text())["secciones"]
    if len(secs) < 2:
        return
    import soundfile as sf
    import escucha
    espectros = {}
    destino = salida / "sonidos"
    for ent in indice["pistas"]:
        p = pistas[ent["pista"]]
        if p["bateria"]:
            continue
        fuente = p.get("fuente") or p["stem"]
        y = audio(fuente)
        if fuente not in espectros:
            espectros[fuente] = escucha.cqt(escucha.cargar(salida / "stems" / f"{fuente}.wav")) \
                if (salida / "stems" / f"{fuente}.wav").exists() else None
        V = espectros[fuente]
        if V is None:
            continue
        general = escucha.Muestrario(ent["muestras"], destino)
        propias_all = [(n, o) for n, o in zip(p["notas"], origenes(p))]
        notas_stem_all = [n for q in pistas if not q["bateria"] for n, o in zip(q["notas"], origenes(q)) if o == fuente]
        ent["secciones"] = {}
        for k, sc in enumerate(secs):
            a, b = sc["inicio"], sc["fin"]
            dentro = lambda n: a - 0.01 <= n[0] < b - 0.05
            propias = [n for n, o in propias_all if o == fuente and dentro(n)]
            if len(propias) < 6:
                continue
            notas_stem = [n for n in notas_stem_all if dentro(n)]
            cands = elegir_notas(propias, notas_stem, y)
            cands = [c for c in cands if c[1] + c[5] <= b + 0.3]
            if not cands:
                continue
            usadas = [int(n[2]) for n in p["notas"] if dentro(n)]
            elegidas = repartir_raices(cands, usadas)[:MAX_VARIANTES + 2]
            if len(elegidas) > MAX_VARIANTES:  # repartidas por el registro
                paso = (len(elegidas) - 1) / (MAX_VARIANTES - 1)
                elegidas = [elegidas[round(i * paso)] for i in range(MAX_VARIANTES)]
            nuevas = []
            for (_, s, e, nota, v, largo, encima), (lo, hi) in zip(elegidas, zonas([c[3] for c in elegidas])):
                ai = inicio_real(y, s)
                x = y[ai:ai + int(largo * SR)]
                if len(x) < 1024:
                    continue
                x, bi, bf = crear_bucle(fundidos(x, 2, 40), nota)
                x = normalizar(x)
                nombre = f"{ent['carpeta']}/s{k + 1:02d}_{nombre_nota(nota).replace('#', 's')}.wav"
                sf.write(str(destino / nombre), x, SR, subtype="PCM_16")
                nuevas.append({"archivo": nombre, "raiz": nota, "cents": afinacion(x, nota), "lo": lo, "hi": hi,
                               "bucle": [bi, bf] if bi is not None else None, "limpia": encima == 0})
            if not nuevas:
                continue
            # ¿cuál suena más parecido al stem en esta sección?
            fa, fb = int(a * escucha.FPS), min(V.shape[1], int(b * escucha.FPS))
            Vs = V[:, fa:fb]
            notas_m = lambda: [{"s": n[0] - a, "e": n[1] - a, "p": int(n[2]), "v": int(n[3]), "g": 1.0}
                               for n in notas_stem]
            puntos = []
            for mu in (general, escucha.Muestrario(nuevas, destino)):
                mod = escucha.Modelo(Vs, mu)
                ns = notas_m()
                for n in ns:
                    n["g"] = max(0.05, n["v"] / 127)
                mod.ajustar(ns, iters=15)
                puntos.append(escucha.parecido(Vs, mod.Vh, mod.ref))
            if puntos[1] >= puntos[0] + MEJORA_MINIMA:
                ent["secciones"][str(k)] = {"muestras": nuevas, "inicio": a, "fin": b, "nombre": sc["nombre"],
                                            "parecido": [round(puntos[0], 3), round(puntos[1], 3)]}
            else:
                for m in nuevas:
                    (destino / m["archivo"]).unlink(missing_ok=True)
        if progreso:
            progreso(0.95, f"Sonidos por sección de {p['nombre']}: {len(ent['secciones'])}")


def muestras_en(ent: dict, seccion: int | None) -> list:
    """Samples a usar para una pista en una sección (los de la sección si suenan más parecido)."""
    v = (ent.get("secciones") or {}).get(str(seccion)) if seccion is not None else None
    return v["muestras"] if v else ent["muestras"]


# ----------------------------------------------------------------------------- SoundFont 2
def _txt(s: str, n=20) -> bytes:
    b = s.encode("ascii", "replace")[: n - 1]
    return b + b"\0" * (n - len(b))


def _chunk(tag: bytes, data: bytes) -> bytes:
    if len(data) % 2:
        data += b"\0"
    return tag + struct.pack("<I", len(data)) + data


def _lista(tipo: bytes, *chunks: bytes) -> bytes:
    cuerpo = tipo + b"".join(chunks)
    return b"LIST" + struct.pack("<I", len(cuerpo)) + cuerpo


def _ascii(s: str) -> str:
    import unicodedata
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode() or "x"


def escribir_sf2(ruta: Path, nombre: str, instrumentos, programa_por_pista=False):
    """instrumentos: lista de (entrada_indice, [(muestra, datos_int16), ...]).

    Un preset por instrumento. Si programa_por_pista, el programa MIDI = nº de pista
    (0, 1, 2...) y la batería además aparece en el banco 128 (canal 10).
    """
    smpl = bytearray()
    shdr = bytearray()
    igen = bytearray()
    ibag = bytearray()
    inst = bytearray()
    pgen = bytearray()
    pbag = bytearray()
    phdr = bytearray()
    n_shdr = n_igen = n_ibag = n_pgen = n_pbag = 0
    n_imod = 0
    imod = bytearray()
    presets = []

    def gen(op, val, signed=True):
        return struct.pack("<Hh" if signed else "<HH", op, val)

    def rango(op, lo, hi):
        return struct.pack("<HBB", op, lo, hi)

    for k, (ent, muestras) in enumerate(instrumentos):
        inst_bag_ini = n_ibag
        for m, datos in muestras:
            datos = np.asarray(datos, dtype=np.int16)
            if datos.ndim > 1:
                datos = datos[:, 0]
            ini = len(smpl) // 2
            smpl += datos.tobytes() + b"\0\0" * 46
            fin = ini + len(datos)
            if m.get("bucle"):
                li, lf = ini + m["bucle"][0], ini + m["bucle"][1]
            else:
                li, lf = ini + max(0, len(datos) - 40), ini + max(1, len(datos) - 8)
            shdr += _txt(_ascii(f"{k}_{Path(m['archivo']).stem}")) + struct.pack(
                "<IIIIIBbHH", ini, fin, li, lf, SR, int(m["raiz"]), -int(m.get("cents", 0)), 0, 1)
            # zona del instrumento
            ibag += struct.pack("<HH", n_igen, n_imod)
            n_ibag += 1
            # Anula el modulador por defecto del estándar "velocity -> filtro" (las notas suaves sonarían más
            # oscuras en unos reproductores sí y en otros no): así suena igual en FL, en FluidSynth y en la app.
            imod += struct.pack("<HHhHH", 0x0502, 8, 0, 0, 0)
            n_imod += 1
            zona = rango(43, int(m["lo"]), int(m["hi"]))
            n = 1
            if ent["bateria"]:
                zona += gen(38, 1200 * int(np.log2(2.0)))           # release largo: el golpe suena entero
                n += 1
                if m.get("pieza", "").startswith("hihat"):
                    zona += gen(57, 1)                              # el hi-hat abierto se corta con el cerrado
                    n += 1
            else:
                zona += gen(38, int(1200 * np.log2(0.18)))        # release corto y natural
                n += 1
            zona += gen(54, 1 if m.get("bucle") else 0)           # sampleModes: 1 = en bucle
            zona += gen(58, int(m["raiz"]))                       # overridingRootKey
            zona += gen(53, n_shdr, signed=False)                 # sampleID (siempre al final)
            n += 3
            igen += zona
            n_igen += n
            n_shdr += 1
        inst += _txt(_ascii(ent["nombre"])) + struct.pack("<H", inst_bag_ini)
        idx_inst = k
        programa = (ent["pista"] if programa_por_pista else 0) % 128
        presets.append((_ascii(ent["nombre"]), programa, 0, idx_inst))
        if ent["bateria"]:
            presets.append((_ascii(ent["nombre"]), 0 if not programa_por_pista else 0, 128, idx_inst))

    for nom, prog, banco, idx in presets:
        phdr += _txt(nom) + struct.pack("<HHHIII", prog, banco, n_pbag, 0, 0, 0)
        pbag += struct.pack("<HH", n_pgen, 0)
        n_pbag += 1
        pgen += struct.pack("<HH", 41, idx)
        n_pgen += 1
    # registros terminales obligatorios
    phdr += _txt("EOP") + struct.pack("<HHHIII", 0, 0, n_pbag, 0, 0, 0)
    pbag += struct.pack("<HH", n_pgen, 0)
    pgen += struct.pack("<HH", 0, 0)
    inst += _txt("EOI") + struct.pack("<H", n_ibag)
    ibag += struct.pack("<HH", n_igen, n_imod)
    igen += struct.pack("<HH", 0, 0)
    imod += b"\0" * 10
    shdr += _txt("EOS") + struct.pack("<IIIIIBbHH", 0, 0, 0, 0, 0, 0, 0, 0, 0)
    pmod = b"\0" * 10

    info = _lista(b"INFO",
                  _chunk(b"ifil", struct.pack("<HH", 2, 1)),
                  _chunk(b"isng", b"EMU8000\0"),
                  _chunk(b"INAM", _ascii(nombre).encode()[:250] + b"\0"),
                  _chunk(b"ISFT", b"Desmezcla\0"))
    sdta = _lista(b"sdta", _chunk(b"smpl", bytes(smpl)))
    pdta = _lista(b"pdta", _chunk(b"phdr", bytes(phdr)), _chunk(b"pbag", bytes(pbag)), _chunk(b"pmod", pmod),
                  _chunk(b"pgen", bytes(pgen)), _chunk(b"inst", bytes(inst)), _chunk(b"ibag", bytes(ibag)),
                  _chunk(b"imod", bytes(imod)), _chunk(b"igen", bytes(igen)), _chunk(b"shdr", bytes(shdr)))
    cuerpo = b"sfbk" + info + sdta + pdta
    Path(ruta).write_bytes(b"RIFF" + struct.pack("<I", len(cuerpo)) + cuerpo)


def escribir_sfz(ruta: Path, ent: dict):
    lineas = [f"// {ent['nombre']} - sonidos sacados del stem por Desmezcla", "<control>",
              f"default_path={ent['carpeta']}/", ""]
    if ent["bateria"]:
        lineas.append("<group> loop_mode=one_shot ampeg_release=1")
    else:
        lineas.append("<group> ampeg_release=0.18")
    for m in ent["muestras"]:
        r = f"<region> sample={Path(m['archivo']).name} lokey={m['lo']} hikey={m['hi']} pitch_keycenter={m['raiz']}"
        if m.get("cents"):
            r += f" tune={-m['cents']}"
        if m.get("bucle"):
            r += f" loop_mode=loop_continuous loop_start={m['bucle'][0]} loop_end={m['bucle'][1]}"
        if m.get("pieza", "").startswith("hihat"):
            r += " group=1 off_by=1"
        lineas.append(r)
    Path(ruta).write_text("\n".join(lineas) + "\n")


if __name__ == "__main__":
    idx = extraer(Path(sys.argv[1]))
    for p in idx["pistas"]:
        print(f"{p['nombre']:12} {len(p['muestras']):2} sonidos  "
              + ", ".join(nombre_nota(m['raiz']) if not p['bateria'] else m['pieza'] for m in p['muestras']))


def midi_para_soundfont(salida: Path, destino: Path, archivo: str | None = None):
    """MIDI multipista donde cada pista usa el programa = su número (para 'Cancion completa.sf2')."""
    import pretty_midi
    salida = Path(salida)
    idx = json.loads((salida / "sonidos" / "sonidos.json").read_text())
    datos = json.loads((salida / (archivo or idx["origen"])).read_text())
    res = json.loads((salida / "resumen.json").read_text())
    pm = pretty_midi.PrettyMIDI(initial_tempo=float(res.get("tempo", 120)))
    con_sonido = {e["pista"]: e for e in idx["pistas"]}
    for i, p in enumerate(datos["pistas"]):
        if i not in con_sonido:
            continue
        ins = pretty_midi.Instrument(program=0 if p["bateria"] else i % 128, is_drum=p["bateria"], name=p["nombre"])
        for n in p["notas"]:
            if n[1] > n[0]:
                ins.notes.append(pretty_midi.Note(int(n[3]), int(n[2]), float(n[0]), float(n[1])))
        pm.instruments.append(ins)
    pm.write(str(destino))
    return destino
