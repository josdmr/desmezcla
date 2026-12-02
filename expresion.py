"""Motor de expresión (3.15): versión «Expresiva» de una canción.

Parte SIEMPRE de la transcripción corregida (correccion.json), que no se modifica, y escribe su propia versión:
salida/expresion.json + salida/expresion/<nombre> (expresiva).mid.

Qué añade, solo en líneas de una voz (no batería, no piano):
- glide/portamento: la nota de destino empieza donde empieza el deslizamiento (articulacion.glides) y el pitch bend
  sigue la curva de altura MEDIDA en el stem, sin recortar el sobrepaso y hasta que la altura se asienta
  (±ASIENTA cents durante ASIENTA_S);
- vibrato: la curva medida, cerrada en cruces por cero (sin saltos al empezar y al acabar) o, si no hay cruces, con
  un coseno alzado de RAMPA s.

Una sola curva activa por canal (resolver): el glide gana; un vibrato que choca con un glide se corta en el borde con
su envolvente. El rango de pitch bend es ±2 (sin RPN) cuando basta; si no, se declara con el RPN 0 estándar a ±12 o
±24 y se marca la pista con compatibilidad_bend «NO garantizada»: hay que comprobar en el DAW o en el sinte que el
instrumento respeta ese rango. Nada de esto se ha comprobado con una importación real en FL Studio.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

VERSION_MOTOR = "3.15.0"
HOP_CURVA = 128            # muestras entre cuadros de YIN (a 22 050 Hz: 172 cuadros/s)
PASO = 0.005               # s entre mensajes de pitch bend (200 por segundo)
FUERA = 150.0              # cents de sobrepaso permitidos más allá del intervalo del glide
ASIENTA = 10.0             # cents: la altura ha llegado
ASIENTA_S = 0.03           # s que tiene que seguir llegada para dar el glide por terminado
GLIDE_MAX_EXTRA = 0.3      # s como mucho más allá de la duración detectada del glide
RAMPA = 0.02               # s del coseno alzado que cierra un tramo sin cruces por cero
NAN_MAX = 0.4              # fracción máxima de cuadros sin altura para usar la curva medida (si no, la del modelo)
COMPAT_ESTANDAR = "estándar (±2 semitonos, sin RPN)"
COMPAT_RPN = "NO garantizada (rango declarado con RPN 0; compruébalo en el instrumento)"


# ----------------------------------------------------------------------------- curva medida
def curva_fina(y: np.ndarray, sr: int, rango: tuple[int, int]):
    """Altura en cents MIDI (nota·100; np.nan sin altura fiable) a sr/HOP_CURVA cuadros por segundo."""
    import librosa
    lo = max(30.0, float(librosa.midi_to_hz(rango[0] - 2)))
    hi = min(4000.0, float(librosa.midi_to_hz(rango[1] + 2)))
    fl = next((w for w in (512, 1024, 2048, 4096) if w / sr >= 2.2 / lo), 4096)
    f0 = librosa.yin(y, fmin=lo, fmax=hi, sr=sr, frame_length=fl, hop_length=HOP_CURVA)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=HOP_CURVA)[0]
    n = min(len(f0), len(rms))
    db = 20 * np.log10(rms[:n] + 1e-9)
    c = 1200 * np.log2(f0[:n] / 440.0) + 6900
    c[db < db.max() - 40] = np.nan
    return c, sr / HOP_CURVA


def _muestrear(c: np.ndarray, fps: float, ts: np.ndarray, centro: float):
    """Desviación (cents) respecto a `centro` en los instantes ts; quita picos de octava y rellena huecos cortos.
    Devuelve (valores, fracción de huecos)."""
    k = np.clip(np.round(ts * fps).astype(int), 0, len(c) - 1) if len(c) else np.zeros(len(ts), int)
    if not len(c):
        return np.zeros(len(ts)), 1.0
    x = c[k] - centro
    x[np.abs(x) > 1150] = np.nan               # errores de octava de YIN: no son expresión
    malo = np.isnan(x)
    frac = float(malo.mean()) if len(x) else 1.0
    if malo.all():
        return np.zeros(len(ts)), 1.0
    if malo.any():
        x[malo] = np.interp(np.flatnonzero(malo), np.flatnonzero(~malo), x[~malo])
    if len(x) >= 3:                              # mediana de 3: un cuadro suelto de YIN no es un bend
        x = np.median(np.stack([np.r_[x[0], x[:-1]], x, np.r_[x[1:], x[-1]]]), axis=0)
    return x, frac


def afinacion(c: np.ndarray, fps: float, nota) -> float:
    """Desvío estable de la nota (mediana del último 60 %): la afinación de la grabación, que no es expresión."""
    s, e, p = float(nota[0]), float(nota[1]), int(nota[2])
    k0, k1 = int((s + 0.4 * (e - s)) * fps), int(e * fps)
    x = c[max(0, k0):max(0, k1)] - 100 * p if len(c) else np.array([])
    x = x[~np.isnan(x)] if len(x) else x
    x = x[np.abs(x) < 50] if len(x) else x
    return float(np.median(x)) if len(x) >= 3 else 0.0


def _en_cruces(x: np.ndarray):
    """Primer y último cruce por cero (índices) o None si hay menos de dos."""
    s = np.signbit(x)
    cruces = np.flatnonzero(s[1:] != s[:-1])
    if len(cruces) < 2:
        return None
    return int(cruces[0]) + 1, int(cruces[-1])


def vibrato_limpio(x: np.ndarray) -> np.ndarray:
    """Vibrato medido que empieza y acaba en 0: se recorta a sus cruces por cero; si no los hay, rampa de RAMPA s."""
    x = np.asarray(x, float).copy()
    if not len(x):
        return x
    cr = _en_cruces(x)
    if cr is not None:
        a, b = cr
        x[:a] = 0.0
        x[b + 1:] = 0.0
        return x
    n = max(1, min(len(x) // 2, int(round(RAMPA / PASO))))
    env = np.ones(len(x))
    sube = 0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)          # empieza exactamente en 0
    env[:n] = sube
    env[-n:] = np.minimum(env[-n:], sube[::-1])
    return x * env


def tramo_glide(a: dict, nota, c, fps, centro):
    """(ts, cents) del glide medido: desde su inicio hasta que se asienta, con el sobrepaso conservado."""
    t0, T = float(a["s"]), max(PASO, float(a.get("t", 0)))
    fin_nota = float(nota[1])
    delta = 100.0 * (int(a["desde"]) - int(a["p"]))
    t_max = min(fin_nota, t0 + T + GLIDE_MAX_EXTRA)
    ts = np.arange(round(t0 / PASO), round(t_max / PASO) + 1) * PASO
    if len(ts) < 2:
        return None
    x, frac = _muestrear(c, fps, ts, centro)
    medida = frac <= NAN_MAX
    if not medida:                     # sin altura fiable: la forma del modelo (coseno de articulacion.py)
        u = np.clip((ts - t0) / T, 0, 1)
        x = delta * (0.5 + 0.5 * np.cos(np.pi * u))
    x = np.clip(x, min(0.0, delta) - FUERA, max(0.0, delta) + FUERA)
    # termina cuando lleva ASIENTA_S dentro de ±ASIENTA, y no antes de la duración detectada
    m = int(round(ASIENTA_S / PASO))
    dentro = np.abs(x) <= ASIENTA
    fin = len(x)
    k_min = int(round(T / PASO))
    for k in range(max(0, k_min - m), len(x) - m + 1):
        if dentro[k:k + m].all():
            fin = k + m
            break
    ts, x = ts[:fin], x[:fin].copy()
    n = min(len(x) // 2, int(round(RAMPA / PASO)))
    if n and abs(x[-1]) > 0:          # lo que queda (≤ ASIENTA, o el borde de la nota) vuelve a 0 sin salto
        x[-n:] = x[-n:] * (0.5 + 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n))
    return {"tipo": "glide", "t0": float(ts[0]), "t1": float(ts[-1]), "ts": ts, "cs": x, "medida": medida}


def tramo_vibrato(a: dict, nota, c, fps, centro):
    """(ts, cents) del vibrato medido. Empieza poco después del ataque de la nota (no donde el ajuste lo encontró):
    así el vibrato que entra poco a poco conserva su entrada real; el tramo se cierra en cruces por cero."""
    t0, t1 = min(float(a["desde"]), float(nota[0]) + 0.1), float(a["hasta"])
    ts = np.arange(round(t0 / PASO), round(t1 / PASO) + 1) * PASO
    if len(ts) < 4:
        return None
    x, frac = _muestrear(c, fps, ts, centro)
    medida = frac <= NAN_MAX
    if not medida:
        entra = np.clip((ts - t0) / 0.15, 0, 1)
        x = a["cents"] * entra * np.sin(2 * np.pi * a["hz"] * ts + a["fase"])
    lim = max(3.0 * float(a.get("cents", 0)), 100.0)
    x = vibrato_limpio(np.clip(x, -lim, lim))
    return {"tipo": "vibrato", "t0": float(ts[0]), "t1": float(ts[-1]), "ts": ts, "cs": x, "medida": medida}


# ----------------------------------------------------------------------------- una curva por canal
def resolver(tramos: list) -> list:
    """[(t, cents)] con una sola curva activa en cada instante: el glide gana; el vibrato que choca con un glide se
    corta en el borde con un coseno alzado de RAMPA s. Cada tramo vuelve a 0 al acabar."""
    tramos = [t for t in tramos if t is not None and len(t["ts"])]
    if not tramos:
        return []
    i0 = min(int(round(t["t0"] / PASO)) for t in tramos)
    i1 = max(int(round(t["t1"] / PASO)) for t in tramos) + 2
    val = np.full(i1 - i0 + 1, np.nan)
    es_glide = np.zeros(len(val), bool)
    for t in sorted((t for t in tramos if t["tipo"] == "vibrato"), key=lambda t: t["t0"]):
        k = np.round(t["ts"] / PASO).astype(int) - i0
        val[k] = t["cs"]
    vib = ~np.isnan(val)
    for t in sorted((t for t in tramos if t["tipo"] == "glide"), key=lambda t: t["t0"]):
        k = np.round(t["ts"] / PASO).astype(int) - i0
        es_glide[k] = True
        val[k] = t["cs"]
    # bordes de vibrato cortados por un glide: envolvente que llega a 0 en el borde
    n = int(round(RAMPA / PASO))
    cortado = vib & ~es_glide
    for j in range(1, len(val)):
        if es_glide[j] and cortado[j - 1]:                   # vibrato -> glide
            a = j - 1
            while a > 0 and cortado[a - 1] and j - a < n:
                a -= 1
            m = j - a
            val[a:j] *= (0.5 + 0.5 * np.cos(np.pi * np.arange(1, m + 1) / m))
        if cortado[j] and es_glide[j - 1]:                   # glide -> vibrato
            b = j
            while b + 1 < len(val) and cortado[b + 1] and b + 1 - j < n:
                b += 1
            m = b - j + 1
            val[j:b + 1] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(m) / m))
    out = []
    activo = False
    for j, v in enumerate(val):
        t = round((i0 + j) * PASO, 4)
        if np.isnan(v):
            if activo:
                out.append((t, 0.0))                        # vuelve al centro al acabar el tramo
            activo = False
            continue
        out.append((t, float(v)))
        activo = True
    if activo:
        out.append((round((i0 + len(val)) * PASO, 4), 0.0))
    return out


def rango_necesario(curva: list) -> int:
    m = max((abs(c) for _, c in curva), default=0.0)
    return 2 if m <= 200 else 12 if m <= 1200 else 24


def a_bends(curva: list, rango: int) -> list:
    """[(t, valor -8192..8191)] sin repetir valores consecutivos iguales."""
    out, prev = [], None
    for t, c in curva:
        v = int(np.clip(round(c / (100.0 * rango) * 8192), -8192, 8191))
        if v != prev:
            out.append([round(float(t), 4), v])
            prev = v
    return out


# ----------------------------------------------------------------------------- una pista
def expresar_pista(p: dict, y: np.ndarray, sr: int) -> dict | None:
    """Pista corregida + audio de su stem -> pista expresiva (copia) o None si no se puede o no hay expresión."""
    import articulacion
    if p.get("bateria") or len(p.get("notas", [])) < 2:
        return None
    largo = len(p["notas"])
    con_idx = [list(n) + [k] for k, n in enumerate(p["notas"])]
    ns, arts, _ = articulacion.analizar(con_idx, y)
    if not arts:
        return None
    q = copy.deepcopy(p)
    idx = [int(n[-1]) for n in ns]
    for campo in ("origen", "confianza", "v_decision"):
        if isinstance(q.get(campo), list) and len(q[campo]) == largo:
            q[campo] = [q[campo][k] for k in idx]
    q["notas"] = [n[:-1] for n in ns]
    rango = (min(int(n[2]) for n in q["notas"]), max(int(n[2]) for n in q["notas"]))
    c, fps = curva_fina(y, sr, rango)
    por_nota = {(round(float(n[0]), 4), int(n[2])): n for n in q["notas"]}
    tramos = []
    for a in arts:
        nota = por_nota.get((round(float(a["s"]), 4), int(a["p"])))
        if nota is None:
            continue
        centro = 100.0 * int(a["p"]) + afinacion(c, fps, nota)
        tramos.append(tramo_glide(a, nota, c, fps, centro) if a["tipo"] == "glide" else tramo_vibrato(a, nota, c, fps, centro))
    curva = resolver(tramos)
    if not curva:
        return None
    r = rango_necesario(curva)
    bends = a_bends(curva, r)
    # la rejilla es de PASO s: el primer bend de cada glide se lleva al inicio exacto de su nota (si cayera un tick
    # después del note_on, la nota sonaría un instante sin bend)
    inicios = sorted(round(float(a["s"]), 4) for a in arts if a["tipo"] == "glide")
    for b in bends:
        s0 = next((s for s in inicios if s - PASO / 2 <= b[0] < s + PASO), None)
        if s0 is not None and b[0] != s0:
            b[0] = s0
            inicios.remove(s0)
    q.update({"articulaciones": arts, "bends": bends, "rango_bend": r, "expresion": True,
              "compatibilidad_bend": COMPAT_ESTANDAR if r == 2 else COMPAT_RPN,
              "curvas_medidas": sum(1 for t in tramos if t and t["medida"]),
              "curvas_modelo": sum(1 for t in tramos if t and not t["medida"])})
    return q


# ----------------------------------------------------------------------------- canción
def _cat(p: dict) -> str:
    st = str(p.get("fuente") or p.get("stem") or "other")
    return st.split("_")[0]


def crear(salida: Path, nombre: str | None = None, progreso=None) -> dict:
    """Escribe salida/expresion.json y su MIDI. No toca correccion.json ni el MIDI corregido."""
    import librosa

    import articulacion
    import exportar
    salida = Path(salida)
    t_ini = time.time()
    fuente = salida / "correccion.json"
    if not fuente.exists():
        raise FileNotFoundError("Falta la transcripción corregida (correccion.json)")
    base = json.loads(fuente.read_text())
    res = json.loads((salida / "resumen.json").read_text())
    pistas = copy.deepcopy(base["pistas"])
    # pitch bends que ya trae el MIDI corregido (la voz): se conservan en las pistas que el motor no toca
    m = next((salida / "corregido").glob("*.mid"), None) if (salida / "corregido").is_dir() else None
    previos = {}
    if m is not None:
        try:
            import pretty_midi
            previos = {ins.name: [[round(b.time, 4), int(b.pitch)] for b in ins.pitch_bends]
                       for ins in pretty_midi.PrettyMIDI(str(m)).instruments}
        except Exception:  # noqa: BLE001
            previos = {}
    audios, nuevas, resumen = {}, [], {}
    for i, p in enumerate(pistas):
        if progreso:
            progreso(i / max(1, len(pistas)), f"Expresión: {p.get('nombre', '')}")
        q = None
        if not p.get("bateria") and _cat(p) != "piano":
            st = p.get("fuente") or p.get("stem")
            w = salida / "stems" / f"{st}.wav"
            if w.exists():
                try:
                    if w not in audios:
                        audios[w] = librosa.load(str(w), sr=articulacion.SR, mono=True)[0]
                    q = expresar_pista(p, audios[w], articulacion.SR)
                except Exception as e:  # noqa: BLE001 - la pista se queda como en la corregida
                    print("Expresión: no se pudo analizar", p.get("nombre"), e)
        if q is None:
            q = copy.deepcopy(p)
            q.pop("articulaciones", None)
            if previos.get(q.get("nombre")):
                q["bends"] = previos[q["nombre"]]
        else:
            n_g = sum(1 for a in q["articulaciones"] if a["tipo"] == "glide")
            n_v = sum(1 for a in q["articulaciones"] if a["tipo"] == "vibrato")
            resumen[q["nombre"]] = {"glides": n_g, "vibratos": n_v, "rango_bend": q["rango_bend"],
                                    "compatibilidad_bend": q["compatibilidad_bend"], "bends": len(q["bends"]),
                                    "notas_antes": len(p["notas"]), "notas_despues": len(q["notas"]),
                                    "curvas_medidas": q["curvas_medidas"], "curvas_modelo": q["curvas_modelo"]}
        nuevas.append(q)
    nombre = nombre or Path(res.get("midi", "cancion")).stem
    ruta = exportar.escribir(nuevas, float(res["tempo"]), salida / "expresion" / f"{nombre} (expresiva).mid",
                             nombre=f"{nombre} (expresiva)")
    datos = {"pistas": nuevas, "midi": str(ruta), "desde": "correccion.json", "motor": VERSION_MOTOR,
             "resumen": resumen, "segundos": round(time.time() - t_ini, 1),
             "aviso": "Compatibilidad con FL Studio no comprobada con una importación real."}
    (salida / "expresion.json").write_text(json.dumps(datos, ensure_ascii=False))
    return datos
