"""
articulacion.py - Cómo se toca cada nota, a partir de la curva de altura (f0) del audio de su instrumento.

Matemática acústica que se usa:
  · altura en cents: c(t) = 1200·log2(f0(t) / 440 Hz) + 6900 (la nota MIDI p está en 100·p). f0 con YIN
    (función diferencia normalizada, de Cheveigné y Kawahara 2002), solo en líneas de una voz.
  · glide / portamento: la altura SALE de una nota estable, viaja de forma monótona hacia la siguiente en 25-500 ms
    y llega sin hueco de energía ni ataque nuevo. Musicalmente es una sola acción: la nota de destino empieza donde
    empieza el deslizamiento (así lo escribe FL con portamento) y los trozos intermedios no son notas.
  · vibrato: ajuste por mínimos cuadrados de una senoide de 3-9 Hz a la desviación en cents de la nota (sin su
    tendencia lineal); hay vibrato si la amplitud es ≥ 12 cents y la senoide explica ≥ 45 % de la variación.
  · scoop (entrada deslizada): la nota empieza con ataque y por debajo (o encima) de su altura y converge a ella.
  · legato / staccato: tiempo entre notas (duración frente al intervalo hasta la siguiente) y si hay ataque nuevo.
Nada de esto cambia alturas. Las articulaciones se guardan aparte (pista["articulaciones"], por inicio y altura).
"""
from __future__ import annotations

import numpy as np

SR = 22050
HOP = 256
FPS = SR / HOP
GLIDE_MIN, GLIDE_MAX = 0.025, 0.5
GLIDE_VENTANAS = 1.2     # un glide dura más que ~1,2 ventanas de análisis (si no, es un salto que la ventana emborrona)
LLEGA = 40.0           # cents: «ha llegado» a la altura
SALE = 40.0            # cents: «sigue en» la altura de origen
CAIDA_MAX = 15.0       # dB: un glide no tiene hueco de energía
VIB_MIN_CENTS, VIB_R2 = 12.0, 0.45
VALIDADAS = ("glide", "vibrato")
ATAQUE_FLUJO = 0.5  # SuperFlux al llegar > 50 % del de los ataques fuertes de la frase = ataque nuevo (elegido en desarrollo: 0,2 0,35 0,5 0,7 -> F1 0,853 0,861 0,873 0,876)
_FLUJO = None
MONOFONIA = 0.15       # fracción máxima de notas que se solapan con otra para considerar la pista de una voz


def curva(y: np.ndarray, rango: tuple[int, int]):
    """f0 en cents (np.nan donde no hay altura fiable) y energía en dB, a 86 cuadros/s."""
    import librosa
    lo = max(30.0, float(librosa.midi_to_hz(rango[0] - 2)))
    hi = min(4000.0, float(librosa.midi_to_hz(rango[1] + 2)))
    # ventana de YIN: la más corta que contiene ~2,2 periodos de la nota más grave (resolución temporal máxima;
    # una ventana larga convierte un salto instantáneo en una «transición» de 50-90 ms)
    fl = next(w for w in (512, 1024, 2048, 4096) if w / SR >= 2.2 / lo)
    f0 = librosa.yin(y, fmin=lo, fmax=hi, sr=SR, frame_length=fl, hop_length=HOP)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=HOP)[0]       # energía a 23 ms
    # flujo espectral (ataques): aparece energía nueva en el espectro aunque el volumen total no suba (una cuerda
    # pulsada mientras la anterior todavía suena)
    # SuperFlux (Böck y Widmer 2013): filtro de máximo en frecuencia antes de la diferencia, así un parcial que se
    # DESPLAZA (glide, vibrato) no cuenta como energía nueva y un ataque sí. Normalizado por el percentil 99 de la frase.
    global _FLUJO
    f = librosa.onset.onset_strength(y=y, sr=SR, hop_length=HOP, lag=2, max_size=5, n_mels=138, fmin=27.5, fmax=min(16000, SR / 2))
    _FLUJO = f / (np.percentile(f, 99) + 1e-9)
    db = 20 * np.log10(rms + 1e-9)
    n = min(len(f0), len(db))
    c = 1200 * np.log2(f0[:n] / 440.0) + 6900
    c[db[:n] < db.max() - 40] = np.nan                    # silencio: sin altura
    return c, db[:n], fl / SR


def monofonica(notas: list) -> bool:
    if len(notas) < 3:
        return True
    ns = sorted(notas, key=lambda n: n[0])
    # acorde de verdad: dos notas suenan juntas más de 120 ms y más de la mitad de la más corta (la cola del
    # release de una nota que se pisa con la siguiente no es polifonía)
    solapes = 0
    for a, b in zip(ns, ns[1:]):
        comun = min(a[1], b[1]) - b[0]
        if comun > max(0.12, 0.5 * min(a[1] - a[0], b[1] - b[0])):
            solapes += 1
    return solapes / len(ns) <= MONOFONIA


def _estable(c, k, p_cents, tol):
    return not np.isnan(c[k]) and abs(c[k] - p_cents) <= tol


def segmentos(c: np.ndarray) -> list:
    """Tramos estables de la curva: la media móvil (~100 ms, absorbe el vibrato) queda a ±30 cents de un semitono
    durante ≥ 58 ms. Devuelve [(k_inicio, k_fin, altura_midi), ...]."""
    n = len(c)
    ok = ~np.isnan(c)
    x = np.where(ok, c, 0.0)
    ker = np.ones(9)
    suma, cuenta = np.convolve(x, ker, "same"), np.convolve(ok.astype(float), ker, "same")
    m = np.where(cuenta >= 6, suma / np.maximum(cuenta, 1), np.nan)
    q = np.round(m / 100.0)
    est = ok & ~np.isnan(m) & (np.abs(m - 100 * q) <= 30) & (np.abs(c - np.nan_to_num(m)) <= 80)
    segs, k = [], 0
    while k < n:
        if not est[k]:
            k += 1
            continue
        a, h = k, q[k]
        while k < n and est[k] and q[k] == h:
            k += 1
        segs.append([a, k - 1, int(h)])
    junt = []
    for sg in segs:                                       # une tramos de la misma altura separados por ≤ 2 cuadros
        if junt and junt[-1][2] == sg[2] and sg[0] - junt[-1][1] <= 3:
            junt[-1][1] = sg[1]
        else:
            junt.append(sg)
    return [tuple(sg) for sg in junt if sg[1] - sg[0] >= 4]


def transiciones(c: np.ndarray, db: np.ndarray, ventana: float = 0.023) -> list:
    """Entre dos tramos estables seguidos de distinta altura: glide, legato o reataque.
    Devuelve [{"tipo", "t0" (sale), "t1" (llega), "de", "a"}]."""
    segs = segmentos(c)
    out = []
    for A, B in zip(segs, segs[1:]):
        if A[2] == B[2]:
            continue
        # salida exacta: último cuadro todavía a ≤ 15 cents de la altura de origen; llegada: primero a ≤ 40 cents
        # la tolerancia de «sigue en la nota de origen» es su propia oscilación (vibrato), como mínimo 15 cents
        osc = np.nanpercentile(np.abs(c[A[0]:A[1] + 1] - 100 * A[2]), 90) if A[1] > A[0] else 0.0
        tol = max(15.0, 1.2 * osc)
        k0 = A[1]
        while k0 + 1 < B[0] and not np.isnan(c[k0 + 1]) and abs(c[k0 + 1] - 100 * A[2]) <= tol:
            k0 += 1
        k1 = B[0]
        while k1 - 1 > k0 and not np.isnan(c[k1 - 1]) and abs(c[k1 - 1] - 100 * B[2]) <= 40:
            k1 -= 1
        tramo = c[k0:k1 + 1]
        if np.isnan(tramo).any() or (k1 - k0) / FPS > GLIDE_MAX:
            continue                                     # hueco sin altura o demasiado largo: notas separadas
        la = np.median(db[max(A[0], A[1] - 6):A[1] + 1]); lb = np.median(db[B[0]:min(B[1], B[0] + 6) + 1])
        continua = db[k0:k1 + 1].min() >= min(la, lb) - 6.0          # sin hueco de energía
        sin_ataque = db[k1:k1 + 5].max() - db[k0:k1 + 1].min() <= 4.0  # y sin ataque nuevo al llegar
        if _FLUJO is not None and sin_ataque:
            sin_ataque = _FLUJO[max(0, k0 - 1):min(len(_FLUJO), k1 + 4)].max() <= ATAQUE_FLUJO
        if not (continua and sin_ataque):
            continue
        d = np.diff(tramo)
        sentido = np.sign(B[2] - A[2])
        mov = d[np.abs(d) >= 3]
        monotona = len(mov) == 0 or np.mean(np.sign(mov) == sentido) >= 0.75
        T = (k1 - k0) / FPS
        if T >= max(GLIDE_MIN, GLIDE_VENTANAS * ventana) and monotona:
            out.append({"tipo": "glide", "t0": k0 / FPS, "t1": k1 / FPS, "de": A[2], "a": B[2]})
        elif T < max(GLIDE_MIN, GLIDE_VENTANAS * ventana):
            out.append({"tipo": "legato", "t0": k0 / FPS, "t1": k1 / FPS, "de": A[2], "a": B[2]})
    return out


def glides(notas: list, c: np.ndarray, db: np.ndarray, ventana: float = 0.023):
    """Repara las notas de los glides: la de destino empieza donde empieza el deslizamiento, la de origen acaba ahí
    y los trozos intermedios se quitan. Devuelve (notas, articulaciones de glide y legato, nº de trozos quitados)."""
    ns = sorted([list(n) for n in notas], key=lambda n: (n[0], n[2]))
    arts, quitar = [], set()
    for tr in transiciones(c, db, ventana):
        t0, t1 = tr["t0"], tr["t1"]
        # nota de destino: misma altura, empieza entre el inicio del glide y poco después de llegar
        b = min((j for j, n in enumerate(ns) if j not in quitar and abs(int(n[2]) - tr["a"]) == 0
                 and t0 - 0.06 <= n[0] <= t1 + 0.12), key=lambda j: abs(ns[j][0] - t0), default=None)
        if b is None:
            continue
        a = next((j for j in range(len(ns) - 1, -1, -1) if j not in quitar and j != b and int(ns[j][2]) == tr["de"]
                  and ns[j][0] < t0 - 0.02 and ns[j][1] >= t0 - 0.1), None)
        if tr["tipo"] == "glide":
            for j, n in enumerate(ns):                        # trozos: empiezan dentro del deslizamiento
                if j not in (a, b) and j not in quitar and t0 - 0.01 < n[0] < t1 + 0.04 and n[1] - n[0] < 0.3 + (t1 - t0):
                    quitar.add(j)
            ns[b][0] = round(t0, 4)
            arts.append({"s": ns[b][0], "p": tr["a"], "tipo": "glide", "desde": tr["de"], "t": round(t1 - t0, 3)})
            if a is not None:                                # glide: la nota de origen acaba donde empieza el deslizamiento
                ns[a][1] = min(ns[a][1], ns[b][0])
        else:
            # legato (cambio instantáneo): no dice nada del final de la anterior (una cuerda puede seguir sonando)
            arts.append({"s": ns[b][0], "p": tr["a"], "tipo": "legato"})
    out = [n for j, n in enumerate(ns) if j not in quitar and n[1] - n[0] > 0.02]
    return out, arts, len(quitar)


def vibrato(n, c):
    """(hz, cents, r2) de la mejor senoide de 3-9 Hz en la nota, o None. El vibrato suele empezar tarde: se prueba
    en toda la parte sostenida y en su segunda mitad, y se queda el ajuste mejor."""
    mejor = None
    for desde in (0.1, 0.3, 0.5 * (n[1] - n[0])):
        r = _vibrato_tramo(c, n[0] + desde, n[1] - 0.08)
        if r and (mejor is None or r[2] > mejor[2]):
            mejor = r
    return mejor


def _vibrato_tramo(c, a, b):
    k0, k1 = int(a * FPS), int(b * FPS)
    if k1 - k0 < int(0.3 * FPS):
        return None
    x = c[k0:k1]
    ok = ~np.isnan(x)
    if ok.mean() < 0.8:
        return None
    t = np.arange(k0, k1)[ok] / FPS
    d = x[ok] - np.polyval(np.polyfit(t, x[ok], 1), t)
    var = float(np.sum(d ** 2)) + 1e-9
    mejor = None
    for hz in np.arange(3.0, 9.01, 0.1):
        if (t[-1] - t[0]) * hz < 1.5:
            continue
        A = np.stack([np.sin(2 * np.pi * hz * t), np.cos(2 * np.pi * hz * t)], 1)
        coef, *_ = np.linalg.lstsq(A, d, rcond=None)
        r2 = 1 - float(np.sum((d - A @ coef) ** 2)) / var
        amp = float(np.hypot(*coef))
        if mejor is None or r2 > mejor[2]:
            mejor = (float(hz), amp, r2, float(np.arctan2(coef[1], coef[0])), a)
    if mejor and mejor[1] >= VIB_MIN_CENTS and mejor[2] >= VIB_R2:
        # desviación = cents · sin(2π·hz·t + fase), t en segundos desde el inicio del audio
        return round(mejor[0], 3), round(mejor[1], 1), round(mejor[2], 2), round(mejor[3], 4), round(mejor[4], 3)
    return None


def scoop(n, c, db, previa):
    """Entrada deslizada con ataque: los primeros 60-200 ms lejos de la altura y convergiendo."""
    if previa is not None and previa[1] > n[0] - 0.03:            # pegada a otra nota: eso sería glide/legato
        return None
    k0 = max(0, int((n[0] - 0.04) * FPS))
    while k0 < len(c) - 1 and np.isnan(c[k0]) and k0 < int((n[0] + 0.06) * FPS):   # primer cuadro con altura
        k0 += 1
    k1 = min(len(c), k0 + int(0.25 * FPS))
    x = c[k0:k1]
    if len(x) < 6 or np.isnan(x[:3]).any():
        return None
    p = 100.0 * n[2]
    dev = x[:3].mean() - p
    if abs(dev) < 60:
        return None
    llega = next((j for j in range(len(x)) if not np.isnan(x[j]) and abs(x[j] - p) < LLEGA), None)
    if llega is None or llega < 3:
        return None
    return {"cents": round(float(dev)), "t": round(llega / FPS, 3)}


def duracion_sonora(n, sig, db) -> float:
    """Cuánto suena la nota de verdad: hasta que su energía cae 12 dB por debajo de su nivel (sin la cola del
    release que alarga la nota transcrita)."""
    k0, k1 = int(n[0] * FPS), min(len(db), int(sig[0] * FPS) + 1)
    if k1 - k0 < 3:
        return n[1] - n[0]
    tramo = db[k0:k1]
    nivel = np.percentile(tramo[: max(3, len(tramo) // 2)], 90)
    bajo = np.nonzero(tramo[2:] < nivel - 12)[0]
    return (bajo[0] + 2) / FPS if len(bajo) else (k1 - k0) / FPS


def sin_hueco(n, sig, db) -> bool:
    """Legato: entre una nota y la siguiente la energía no se hunde (no hay release + ataque nuevo)."""
    k0, k1 = int((sig[0] - 0.12) * FPS), int((sig[0] + 0.06) * FPS)
    if k0 < 0 or k1 >= len(db):
        return False
    alrededor = min(np.median(db[max(0, k0 - 6):k0]), np.median(db[k1:k1 + 6]))
    return db[k0:k1].min() >= alrededor - 3.0


def analizar(notas: list, y: np.ndarray, reparar: bool = True):
    """Una pista de una voz -> (notas, articulaciones, nº de fragmentos de glide quitados)."""
    if not notas or not monofonica(notas):
        return notas, [], 0
    rango = (min(int(n[2]) for n in notas), max(int(n[2]) for n in notas))
    c, db, ventana = curva(y, rango)
    ns, arts, n_q = glides(notas, c, db, ventana) if reparar else (sorted([list(n) for n in notas]), [], 0)
    con_glide = {(a["s"], a["p"]) for a in arts}     # glide o legato (no puede ser scoop)
    for i, n in enumerate(ns):
        sig = ns[i + 1] if i + 1 < len(ns) else None
        prev = ns[i - 1] if i else None
        v = vibrato(n, c)
        if v:
            arts.append({"s": n[0], "p": int(n[2]), "tipo": "vibrato", "hz": v[0], "cents": v[1], "fase": v[3],
                         "desde": v[4], "hasta": round(float(n[1]), 4)})
        if (n[0], int(n[2])) not in con_glide:
            sc = scoop(n, c, db, prev)
            if sc:
                arts.append({"s": n[0], "p": int(n[2]), "tipo": "scoop", **sc})
        if sig is not None:
            ioi = sig[0] - n[0]
            if ioi > 0 and duracion_sonora(n, sig, db) / ioi < 0.5:
                arts.append({"s": n[0], "p": int(n[2]), "tipo": "staccato"})

    # solo se entregan las articulaciones VALIDADAS (banco con verdad, desarrollo): glide y vibrato. scoop, legato y
    # staccato se calculan pero no se entregan hasta que su precisión sea suficiente (ver README).
    arts = [a for a in arts if a["tipo"] in VALIDADAS]
    return ns, sorted(arts, key=lambda a: (a["s"], a["p"])), n_q


# ----------------------------------------------------------------------------- evaluación con el banco sintético
def evaluar(salida, corr: dict, verdad: dict) -> dict:
    """Detección de articulaciones contra la verdad del banco (art_gen.py)."""
    arts = [a for p in corr["pistas"] for a in p.get("articulaciones", [])]
    out = {}
    for tipo in ("glide", "vibrato", "scoop", "legato", "staccato"):
        ref = [n for n in verdad["notas"] if (n["trans"] == tipo if tipo in ("glide", "legato", "staccato") else n.get(tipo))]
        det = [a for a in arts if a["tipo"] == tipo]
        usadas, ok, err = set(), 0, []
        for n in ref:
            j = next((j for j, a in enumerate(det) if j not in usadas and a["p"] == n["p"] and abs(a["s"] - n["s"]) < 0.08), None)
            if j is not None:
                usadas.add(j); ok += 1
                if tipo == "glide":
                    err.append(abs(det[j]["t"] - n["glide"]))
                if tipo == "vibrato":
                    err.append((abs(det[j]["hz"] - n["vibrato"]["hz"]), abs(det[j]["cents"] - n["vibrato"]["cents"])))
        out[tipo] = {"ref": len(ref), "det": len(det), "ok": ok, "err": err}
    return out


def resumen(evals: list):
    print("detección de articulaciones (acierto = misma altura e inicio a ±80 ms):")
    for tipo in ("glide", "vibrato", "scoop", "legato", "staccato"):
        r = sum(e[tipo]["ref"] for e in evals); d = sum(e[tipo]["det"] for e in evals); ok = sum(e[tipo]["ok"] for e in evals)
        err = [x for e in evals for x in e[tipo]["err"]]
        extra = ""
        if tipo == "glide" and err:
            extra = f" · error del tiempo de glide {np.median(err) * 1000:.0f} ms (mediana)"
        if tipo == "vibrato" and err:
            extra = f" · error de frecuencia {np.median([x[0] for x in err]):.2f} Hz, de profundidad {np.median([x[1] for x in err]):.1f} cents"
        print(f"  {tipo:9s} recall {ok}/{r} = {ok / max(1, r):.2f} · precisión {ok}/{d} = {ok / max(1, d):.2f}{extra}")


# ----------------------------------------------------------------------------- al MIDI: pitch bend
PASO_BEND = 0.01          # s entre mensajes de pitch bend (100 por segundo, suficiente para vibratos de hasta 9 Hz)


def rango_bend(arts: list) -> int:
    """Semitonos de rango de pitch bend que necesita la pista: 2 (el estándar, sin tocar nada) si basta; si no 12."""
    salto = max((abs(a["desde"] - a["p"]) for a in arts if a["tipo"] == "glide"), default=0)
    vib = max((a["cents"] for a in arts if a["tipo"] == "vibrato"), default=0) / 100
    return 2 if max(salto, vib) <= 2 else (12 if max(salto, vib) <= 12 else 24)


def curva_bend(arts: list) -> list:
    """Desviación de altura en cents que el pitch bend debe sumar a las notas: [(t, cents)], con vuelta a 0.
    glide: la nota de destino empieza sonando a la altura de origen y llega con la forma de coseno.
    vibrato: senoide medida (frecuencia, profundidad y FASE, así queda en sincronía con el audio), con entrada de 150 ms."""
    tramos = []
    for a in arts:
        if a["tipo"] == "glide" and a.get("t", 0) > 0:
            t0, T = float(a["s"]), float(a["t"])
            ts = np.arange(t0, t0 + T + 1e-9, PASO_BEND)
            x = np.clip((ts - t0) / T, 0, 1)
            tramos.append((ts, 100.0 * (a["desde"] - a["p"]) * (0.5 + 0.5 * np.cos(np.pi * x))))
        elif a["tipo"] == "vibrato" and a.get("hasta"):
            t0, t1 = float(a["desde"]), float(a["hasta"])
            ts = np.arange(t0, t1, PASO_BEND)
            entra = np.clip((ts - t0) / 0.15, 0, 1)
            tramos.append((ts, a["cents"] * entra * np.sin(2 * np.pi * a["hz"] * ts + a["fase"])))
    if not tramos:
        return []
    out = {}
    for ts, cs in tramos:
        for t, c in zip(ts, cs):
            k = round(float(t), 3)
            out[k] = out.get(k, 0.0) + float(c)
        out.setdefault(round(float(ts[-1]) + PASO_BEND, 3), 0.0)          # vuelve al centro al acabar
    return sorted(out.items())


def bends(arts: list, rango: int | None = None) -> list:
    """[(t, valor de pitch bend -8192..8191)] para el rango dado (semitonos)."""
    rango = rango or rango_bend(arts)
    return [(t, int(np.clip(round(c / (100.0 * rango) * 8192), -8192, 8191))) for t, c in curva_bend(arts)]


def vigentes(arts: list, notas: list) -> list:
    """Solo las articulaciones cuya nota sigue existiendo (misma altura, inicio a ±30 ms): tras editar a mano o tras
    la autocorrección, una articulación sin su nota no debe sonar."""
    por: dict = {}
    for n in notas:
        por.setdefault(int(n[2]), []).append(float(n[0]))
    out = []
    for a in arts:
        if a.get("tipo") not in ("glide", "vibrato"):
            continue
        if any(abs(s - float(a["s"])) <= 0.03 for s in por.get(int(a["p"]), [])):
            out.append(a)
    return out
