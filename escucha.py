#!/usr/bin/env python3
"""
escucha.py - "Escuchar y reconstruir": toca cada pista con SUS PROPIOS sonidos (los recortados
del stem), lo compara con el stem real sección por sección y corrige hasta que se parezca.

Cómo funciona (análisis por síntesis):
  1. Cada sample recortado se convierte en una "huella" de su sonido (espectro CQT a lo largo
     del tiempo: ataque, cuerpo y cola). Una nota = la huella de su sample, desplazada a su altura.
  2. La pista tocada = suma de las huellas de sus notas, cada una con su volumen.
  3. Se ajusta el volumen de cada nota para que la suma se parezca al stem -> velocidades reales.
  4. Notas que no hacen falta para explicar el stem (no se oyen ahí) -> se borran.
     Sonido del stem que ninguna nota explica (con ataque y altura clara) -> se añade la nota.
  5. Se repite (varias vueltas) mientras siga mejorando el parecido.
  6. Al final se renderiza audio de verdad con los samples (lo que sonará en FL Studio) y se
     mide el parecido con la canción original en cada sección.

Escribe escucha/escucha.json (parecido por sección, antes y después) y escucha/reconstruccion.ogg.

  python escucha.py carpeta_salida
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
FPS = SR / HOP
MIDI0 = 24          # Do1
NB = 96             # hasta Si8
EPS = 1e-6
SOLTAR = np.array([0.55, 0.3, 0.15, 0.07])   # cola tras soltar la nota (cuadros)

# umbrales (medidos en el banco de pruebas, ver medir())
BORRAR = 0.04       # una nota debe explicar al menos este % de la energía de su huella
AÑADIR = 0.35       # % del sonido de la ventana que debe explicar la nota nueva
VUELTAS = 3
# Medido en el banco: quitar/añadir notas solo por el espectro baja la exactitud (F1 0.512 -> 0.50),
# porque el corrector entrenado ya decide mejor qué notas existen. Por eso la escucha, por defecto,
# NO cambia qué notas hay: iguala su volumen al stem, elige los sonidos que más se parecen en cada
# parte y mide el parecido. Se puede activar a mano (cambiar_notas=True).
CAMBIAR_NOTAS = False
EXP_VEL = 0.5   # 0.5 suena más parecido que 1.0 o 0.8 (Neon Static: 0.808 vs 0.799 / 0.803)


# ----------------------------------------------------------------------------- espectro
def cqt(y: np.ndarray) -> np.ndarray:
    import librosa
    import warnings
    if len(y) < 4096:
        y = np.pad(y, (0, 4096 - len(y)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(MIDI0), n_bins=NB,
                              bins_per_octave=12, sparsity=0.05)).astype(np.float32)


def cargar(ruta: Path) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(ruta), sr=SR, mono=True)
    return y.astype(np.float32)


def comprimir(V: np.ndarray, ref: float) -> np.ndarray:
    return np.log1p(100.0 * V / (ref + EPS))


def parecido(A: np.ndarray, B: np.ndarray, ref: float) -> float:
    """Similitud (0-1) entre dos espectrogramas: coseno sobre el espectro comprimido."""
    if A.shape[1] == 0:
        return 1.0
    a, b = comprimir(A, ref), comprimir(B, ref)
    num = float((a * b).sum())
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if den < EPS:
        return 1.0 if (a.sum() + b.sum()) < EPS else 0.0
    return num / den


# ----------------------------------------------------------------------------- huellas de sonido
class Muestrario:
    """Los samples de un stem convertidos en huellas espectrales."""

    def __init__(self, muestras: list[dict], carpeta: Path | None):
        self.m = []
        for m in muestras:
            ruta = carpeta / m["archivo"] if carpeta else None
            if ruta is None or not ruta.exists():
                continue
            x = cargar(ruta)
            H = cqt(x)
            sost = None
            if m.get("bucle"):
                a, b = (int(v * SR / 44100 / HOP) for v in m["bucle"])
                if b > a:
                    sost = H[:, a:b].mean(axis=1)
            self.m.append({"raiz": int(m["raiz"]), "cents": int(m.get("cents", 0)), "H": H, "sost": sost,
                           "lo": int(m.get("lo", 0)), "hi": int(m.get("hi", 127)), "audio": x,
                           "bucle": m.get("bucle")})
        self.cache: dict = {}

    def vacio(self):
        return not self.m

    def elegir(self, p: int) -> int:
        for k, m in enumerate(self.m):
            if m["lo"] <= p <= m["hi"]:
                return k
        return int(np.argmin([abs(m["raiz"] - p) for m in self.m]))

    def huella(self, p: int, n: int) -> np.ndarray:
        """Huella (NB x n+cola) de la nota p de n cuadros."""
        k = self.elegir(p)
        clave = (k, p)
        base = self.cache.get(clave)
        if base is None:
            m = self.m[k]
            d = p - m["raiz"]
            H = np.zeros_like(m["H"])
            if d >= 0:
                H[d:] = m["H"][:NB - d]
            else:
                H[:d] = m["H"][-d:]
            sost = None
            if m["sost"] is not None:
                sost = np.zeros(NB, np.float32)
                if d >= 0:
                    sost[d:] = m["sost"][:NB - d]
                else:
                    sost[:d] = m["sost"][-d:]
            base = (H, sost)
            self.cache[clave] = base
        H, sost = base
        T = H.shape[1]
        if n <= T:
            cuerpo = H[:, :n]
            cola = H[:, n:n + len(SOLTAR)] if n + len(SOLTAR) <= T else None
        else:
            extra = np.repeat(sost[:, None], n - T, axis=1) if sost is not None else np.zeros((NB, n - T), np.float32)
            cuerpo = np.concatenate([H, extra], axis=1)
            cola = None
        if cola is None or cola.shape[1] < len(SOLTAR):
            cola = cuerpo[:, -1:] * np.ones((1, len(SOLTAR)), np.float32)
        cola = cola * SOLTAR[None, : cola.shape[1]]
        return np.concatenate([cuerpo, cola], axis=1)


def huella_sintetica(p: int, n: int) -> np.ndarray:
    """Si un stem no tiene samples: tono armónico genérico que decae."""
    H = np.zeros((NB, n + len(SOLTAR)), np.float32)
    env = np.exp(-np.arange(n + len(SOLTAR)) / (FPS * 0.8))
    env[n:] *= SOLTAR
    for h, d in ((1, 0), (2, 12), (3, 19), (4, 24), (5, 28), (6, 31)):
        b = p - MIDI0 + d
        if 0 <= b < NB:
            H[b] = env / h
    return H


# ----------------------------------------------------------------------------- modelo
class Modelo:
    """V ~ suma de g_i * huella_i. Notas: lista de dict {s, e, p, v, ...}."""

    def __init__(self, V: np.ndarray, muestrario: Muestrario):
        self.V = V
        self.F = V.shape[1]
        self.mu = muestrario
        self.ref = float(np.percentile(V, 99.5)) + EPS

    def colocar(self, nota):
        f0 = int(round(nota["s"] * FPS))
        n = max(1, int(round((nota["e"] - nota["s"]) * FPS)))
        if self.mu.vacio():
            T = huella_sintetica(nota["p"], n)
        else:
            T = self.mu.huella(nota["p"], n)
        f1 = min(self.F, f0 + T.shape[1])
        if f0 >= self.F or f1 <= max(0, f0):
            return None
        a = max(0, f0)
        return a, f1, T[:, a - f0:f1 - f0]

    def montar(self, notas):
        self.pos = [self.colocar(n) for n in notas]
        Vh = np.full_like(self.V, EPS)
        for n, ps in zip(notas, self.pos):
            if ps:
                a, b, T = ps
                Vh[:, a:b] += n["g"] * T
        self.Vh = Vh

    def ajustar(self, notas, iters=25):
        """Volumen de cada nota por actualizaciones multiplicativas (divergencia KL)."""
        if not notas:
            self.Vh = np.full_like(self.V, EPS)
            return
        self.montar(notas)
        # escala inicial global
        k = float(self.V.sum() / (self.Vh.sum() + EPS))
        for n in notas:
            n["g"] *= k
        for _ in range(iters):
            self.montar(notas)
            Q = self.V / self.Vh
            for n, ps in zip(notas, self.pos):
                if not ps:
                    continue
                a, b, T = ps
                s = float(T.sum())
                if s > EPS:
                    n["g"] *= float((T * Q[:, a:b]).sum()) / s
        self.montar(notas)

    def aporte(self, n, ps) -> float:
        """Cuánto empeora el parecido si se quita la nota (relativo a su propia energía)."""
        a, b, T = ps
        V = self.V[:, a:b]
        con = self.Vh[:, a:b]
        sin = np.maximum(con - n["g"] * T, EPS)
        kl = lambda X: float((V * np.log((V + EPS) / X) - V + X).sum())
        return (kl(sin) - kl(con)) / (float((n["g"] * T).sum()) + EPS)


# ----------------------------------------------------------------------------- reparación
def borrar(modelo: Modelo, notas, umbral=None):
    umbral = BORRAR if umbral is None else umbral
    quedan, fuera = [], []
    for n, ps in zip(notas, modelo.pos):
        if ps is None:
            fuera.append(n)
            continue
        if n.get("fija"):
            quedan.append(n)
            continue
        (quedan if modelo.aporte(n, ps) >= umbral else fuera).append(n)
    return quedan, fuera


def candidatos(modelo: Modelo, rango: tuple[int, int], monofonico: bool, notas):
    """Picos del sonido que no explica ninguna nota: (cuadro, nota, cuadros_duracion, fuerza)."""
    V, Vh = modelo.V, modelo.Vh
    R = np.maximum(V - Vh, 0)
    lo, hi = max(0, rango[0] - MIDI0), min(NB - 1, rango[1] - MIDI0)
    sube = np.zeros_like(V)
    sube[:, 2:] = V[:, 2:] - V[:, :-2]
    umbral = 0.08 * modelo.ref
    cands = []
    ocupado = None
    if monofonico:
        ocupado = np.zeros(modelo.F, bool)
        for n, ps in zip(notas, modelo.pos):
            if ps:
                ocupado[int(n["s"] * FPS):int(n["e"] * FPS) + 1] = True
    for b in range(lo, hi + 1):
        r = R[b]
        t = np.where((r[1:-1] > umbral) & (r[1:-1] >= r[:-2]) & (r[1:-1] >= r[2:]) &
                     (sube[b, 1:-1] > 0.5 * r[1:-1]) & (R[b, 1:-1] > 0.5 * V[b, 1:-1]))[0] + 1
        for f in t:
            if ocupado is not None and ocupado[f]:
                continue
            # pico de tono: más fuerte que los vecinos de semitono
            if (b > 0 and R[b - 1, f] > r[f]) or (b < NB - 1 and R[b + 1, f] > r[f]):
                continue
            g = f + 1
            while g < min(modelo.F, f + int(4 * FPS)) and R[b, g] > 0.3 * r[f]:
                g += 1
            if g - f < 3:
                continue
            cands.append((float(r[f]), f, b + MIDI0, g - f))
    cands.sort(reverse=True)
    return cands[:400]


def añadir(modelo: Modelo, notas, rango, monofonico, umbral=None):
    umbral = AÑADIR if umbral is None else umbral
    nuevas = []
    R = np.maximum(modelo.V - modelo.Vh, 0)
    hechos = set()
    for fuerza, f, p, n in candidatos(modelo, rango, monofonico, notas):
        if any(abs(f - ff) <= 2 and abs(p - pp) <= 1 for ff, pp in hechos):
            continue
        nota = {"s": f / FPS, "e": (f + n) / FPS, "p": int(p), "v": 80, "g": 1.0, "nueva": True}
        ps = modelo.colocar(nota)
        if not ps:
            continue
        a, b, T = ps
        Rw = R[:, a:b]
        g = float((T * Rw).sum() / ((T * T).sum() + EPS))
        if g <= 0:
            continue
        explica = float(np.minimum(g * T, Rw).sum())
        total = float(modelo.V[:, a:b][T > 0.05 * T.max()].sum()) + EPS
        resto = float(np.maximum(g * T - Rw, 0).sum())   # sonido que la nota añadiría sin estar
        if explica / total >= umbral and resto < 0.6 * explica:
            nota["g"] = g
            R[:, a:b] = np.maximum(Rw - g * T, 0)
            nuevas.append(nota)
            hechos.add((f, p))
    return nuevas


def reconstruir_stem(V: np.ndarray, muestrario: Muestrario, notas: list[dict], secciones: list[tuple[float, float]],
                     monofonico=False, borrar_umbral=None, añadir_umbral=None, vueltas=None,
                     permitir_añadir=True):
    """Devuelve (notas_finales, info)."""
    vueltas = VUELTAS if vueltas is None else vueltas
    modelo = Modelo(V, muestrario)
    for n in notas:
        n["g"] = max(0.05, n["v"] / 127)
    modelo.ajustar(notas)

    def puntuar():
        res = []
        for a, b in secciones:
            fa, fb = int(a * FPS), min(modelo.F, int(b * FPS))
            res.append(parecido(V[:, fa:fb], modelo.Vh[:, fa:fb], modelo.ref) if fb > fa else 1.0)
        return res

    antes = puntuar()
    total_antes = parecido(V, modelo.Vh, modelo.ref)
    borradas, añadidas = 0, 0
    rango = (min((n["p"] for n in notas), default=36) - 2, max((n["p"] for n in notas), default=84) + 2)
    actual = total_antes
    for _ in range(vueltas):
        quedan, fuera = borrar(modelo, notas, borrar_umbral)
        nuevas = []
        if quedan != notas:
            modelo.ajustar(quedan)
        if permitir_añadir and notas:
            nuevas = añadir(modelo, quedan, rango, monofonico, añadir_umbral)
        prueba = quedan + nuevas
        modelo.ajustar(prueba)
        nuevo = parecido(V, modelo.Vh, modelo.ref)
        if nuevo < actual - 1e-4:          # empeora: deshacer esta vuelta
            modelo.ajustar(notas)
            break
        borradas += len(fuera)
        añadidas += len(nuevas)
        mejora = nuevo - actual
        notas, actual = prueba, nuevo
        if not fuera and not nuevas or mejora < 0.002:
            break
    despues = puntuar()
    return notas, {"antes": antes, "despues": despues, "total_antes": total_antes, "total_despues": actual,
                   "borradas": borradas, "añadidas": añadidas}


# ----------------------------------------------------------------------------- velocidades
def velocidades(notas: list[dict]):
    """Volumen ajustado -> velocidad MIDI (la más fuerte de la pista ~127)."""
    if not notas:
        return
    g = np.array([n["g"] for n in notas])
    top = float(np.percentile(g, 97)) + EPS
    for n in notas:
        n["v"] = int(np.clip(round(127 * min(1.0, n["g"] / top) ** EXP_VEL), 12, 127))


# ----------------------------------------------------------------------------- render real
def tocar(muestrario: Muestrario, notas, largo: int) -> np.ndarray:
    """Audio de verdad: cada nota con su sample, transportado como en el Sampler."""
    out = np.zeros(largo, np.float32)
    if muestrario.vacio():
        return out
    # MISMA especificación que el SoundFont que se exporta a FL y que el reproductor de la app:
    # volumen = (velocity/127)^2 (curva estándar SF2/SFZ) y release de 0,18 s (−100 dB, lineal en dB)
    rel = int(0.3 * SR)
    for n in notas:
        m = muestrario.m[muestrario.elegir(int(n[2]))]
        x = m["audio"]
        r = 2 ** ((int(n[2]) - m["raiz"]) / 12 - m["cents"] / 1200)
        dur = int((n[1] - n[0]) * SR)
        k = np.arange(dur + rel) * r
        if m["bucle"] and k[-1] >= len(x) - 1:
            a, b = (v * SR / 44100 for v in m["bucle"])
            if b - a > 16:
                k = np.where(k >= b, a + np.mod(k - a, b - a), k)
        k = k[k < len(x) - 1]
        if not k.size:
            continue
        y = np.interp(k, np.arange(len(x)), x).astype(np.float32)
        if len(y) > dur:
            y[dur:] *= 10 ** (-5 * np.arange(len(y) - dur) / SR / 0.18)
        y *= (n[3] / 127) ** 2
        i = int(n[0] * SR)
        j = min(largo, i + len(y))
        if j > i >= 0:
            out[i:j] += y[: j - i]
    return out


def reescribir_midi(ruta: Path, pistas: list[dict]):
    """Mismo MIDI (conserva tempo y pitch bends) con las notas y velocidades nuevas."""
    import pretty_midi
    if not ruta.exists():
        return
    pm = pretty_midi.PrettyMIDI(str(ruta))
    por_nombre = {ins.name: ins for ins in pm.instruments}
    for p in pistas:
        ins = por_nombre.get(p["nombre"])
        if ins is None:
            continue
        ins.notes = [pretty_midi.Note(int(n[3]), int(n[2]), float(n[0]), float(n[1])) for n in p["notas"] if n[1] > n[0]]
        if p.get("articulaciones") and not ins.is_drum:
            import articulacion
            arts = articulacion.vigentes(p["articulaciones"], p["notas"])
            es_voz = p.get("papel") == "voz" or str(p.get("stem", "")).startswith("vocals")
            if arts and not es_voz:                                        # la voz conserva sus propios bends
                rango = articulacion.rango_bend(arts)
                ins.pitch_bends = [pretty_midi.PitchBend(v, float(t)) for t, v in articulacion.bends(arts, rango)]
                ins.control_changes = [c for c in ins.control_changes if c.number not in (100, 101, 6, 38)]
                if rango != 2:     # RPN 0: rango de pitch bend; un tick entre mensajes (pretty_midi reordena los simultáneos)
                    ins.control_changes = [pretty_midi.ControlChange(cc, val, pm.tick_to_time(k)) for k, (cc, val) in
                                           enumerate(((101, 0), (100, 0), (6, rango), (38, 0), (101, 127), (100, 127)))] + ins.control_changes
    pm.write(str(ruta))


# ----------------------------------------------------------------------------- todo junto
def muestrarios(salida: Path, pistas: list[dict]) -> dict:
    """Stem -> Muestrario con los samples recortados de ese stem; pista -> Muestrario de la pista."""
    si = salida / "sonidos" / "sonidos.json"
    if not si.exists():
        return {}, {}
    idx = json.loads(si.read_text())
    por_stem, por_pista = {}, {}
    for ent in idx["pistas"]:
        p = pistas[ent["pista"]] if ent["pista"] < len(pistas) else None
        if p is None:
            continue
        mu = Muestrario(ent["muestras"], salida / "sonidos")
        por_pista[ent["pista"]] = mu
        if not p["bateria"]:
            f = p.get("fuente") or p["stem"]
            if f not in por_stem or len(mu.m) > len(por_stem[f].m):
                por_stem[f] = mu
    return por_stem, por_pista


def muestrarios_seccion(salida: Path, tramos) -> dict:
    """(pista, nº de sección) -> Muestrario con los sonidos recortados en esa sección."""
    si = salida / "sonidos" / "sonidos.json"
    out = {}
    if not si.exists():
        return out
    for ent in json.loads(si.read_text())["pistas"]:
        for v in (ent.get("secciones") or {}).values():
            for k, (a, b) in enumerate(tramos):
                comun = min(v["fin"], b) - max(v["inicio"], a)
                if comun > 0.8 * max(v["fin"] - v["inicio"], b - a):
                    out[(ent["pista"], k)] = Muestrario(v["muestras"], salida / "sonidos")
    return out


def _velocity_musical(salida: Path, pistas: list, stems_oidos) -> None:
    """Pone en las notas de los stems escuchados la velocity del motor de velocity (si está instalado)."""
    try:
        import velocidad
        if not velocidad.disponible():
            return
        for st in stems_oidos:
            ruta = salida / "stems" / f"{st}.wav"
            if not ruta.exists():
                continue
            pos = [(i, j) for i, p in enumerate(pistas) if not p["bateria"]
                   for j, o in enumerate(origenes(p)) if o == st]
            if not pos:
                continue
            vs = velocidad.predecir([pistas[i]["notas"][j][:3] for i, j in pos], cargar(ruta), SR, velocidad._cat(st))
            for (i, j), v in zip(pos, vs or []):
                n = list(pistas[i]["notas"][j]); n[3] = int(v); pistas[i]["notas"][j] = n
    except Exception as e:  # noqa: BLE001 - sin motor de velocity se queda la de la escucha
        print("      Aviso: velocity musical no disponible:", e)


def _vdec(p: dict, j: int) -> int:
    vd = p.get("v_decision")
    return int(vd[j]) if vd and len(vd) == len(p["notas"]) else int(p["notas"][j][3])


def origenes(p):
    o = p.get("origen")
    return o if o and len(o) == len(p["notas"]) else [p.get("fuente") or p["stem"]] * len(p["notas"])


def mejorar(salida: Path, archivo: str = "correccion.json", progreso=None, añadir_notas=None,
            escribir_audio=True, guardar=True, cambiar_notas=None, velocidad_musical: bool = True) -> dict:
    """Escucha, compara por sección y reconstruye. Reescribe `archivo` con las notas mejoradas.
    velocidad_musical (3.13): la velocity de cada nota es la del motor de velocity (fuerza con que se tocó), no la
    ganancia que necesita el sample para sonar igual de alto (eso es «sonido», no «nota»). Medido: banco
    independiente, piano correlación 0,33 -> 0,86, error 27 -> 3; mezclas b2test 0,19 -> 0,48 (12 de 12).
    Con objetivo «sonido» se conserva la ganancia de la escucha."""
    salida = Path(salida)
    cambiar_notas = CAMBIAR_NOTAS if cambiar_notas is None else cambiar_notas
    añadir_notas = cambiar_notas if añadir_notas is None else añadir_notas
    datos = json.loads((salida / archivo).read_text())
    pistas = datos["pistas"]
    sj = salida / "secciones.json"
    secs = json.loads(sj.read_text())["secciones"] if sj.exists() else []
    dur_total = max((n[1] for p in pistas for n in p["notas"]), default=1.0) + 1
    tramos = [(s["inicio"], s["fin"]) for s in secs] or [(0.0, dur_total)]
    nombres = [s["nombre"] for s in secs] or ["Canción"]

    por_stem, por_pista = muestrarios(salida, pistas)
    stems = sorted({o for p in pistas if not p["bateria"] for o in origenes(p)})
    info_stems = {}
    for k, st in enumerate(stems):
        ruta = salida / "stems" / f"{st}.wav"
        if not ruta.exists():
            continue
        if progreso:
            progreso(k / max(1, len(stems)) * 0.8, f"Escuchando {st} y comparando con sus sonidos...")
        V = cqt(cargar(ruta))
        notas = []
        for i, p in enumerate(pistas):
            if p["bateria"]:
                continue
            for j, (n, o) in enumerate(zip(p["notas"], origenes(p))):
                if o == st:
                    notas.append({"s": n[0], "e": n[1], "p": int(n[2]), "v": _vdec(p, j), "pista": i, "j": j})
        if not notas:
            continue
        mu = por_stem.get(st) or Muestrario([], None)
        mono = st == "vocals"
        finales, info = reconstruir_stem(V, mu, notas, tramos, monofonico=mono, permitir_añadir=añadir_notas,
                                         vueltas=VUELTAS if cambiar_notas else 0)
        velocidades(finales)
        info["notas"] = finales
        info_stems[st] = info

    # aplica los cambios a las pistas
    cambios = datos.setdefault("cambios", [])
    nuevas_pistas = []
    for i, p in enumerate(pistas):
        if p["bateria"]:
            nuevas_pistas.append(p)
            continue
        orig = origenes(p)
        conf = p.get("confianza") if p.get("confianza") and len(p["confianza"]) == len(p["notas"]) else [None] * len(p["notas"])
        conf_n = []
        quedan = {}   # j -> nota
        for st, info in info_stems.items():
            for n in info["notas"]:
                if n.get("pista") == i and "j" in n:
                    quedan[n["j"]] = n
        notas_n, orig_n, vdec_n = [], [], []
        for j, (n, o) in enumerate(zip(p["notas"], orig)):
            if o not in info_stems:
                notas_n.append(n)
                orig_n.append(o)
                conf_n.append(conf[j])
                vdec_n.append(_vdec(p, j))
            elif j in quedan:
                m = list(n)
                m[3] = quedan[j]["v"]
                notas_n.append(m)
                orig_n.append(o)
                conf_n.append(conf[j])
                vdec_n.append(quedan[j]["v"])
            else:
                cambios.append({"tipo": "escucha", "pista": i, "t": n[0], "antes": list(n[:3]),
                                "despues": None, "confianza": 0.7,
                                "motivo": "Al tocarla con su sonido no aparece en el stem: se quita."})
        nuevas_pistas.append({**p, "notas": notas_n, "origen": orig_n, "confianza": conf_n, "v_decision": vdec_n})
    # notas nuevas: a la pista que ya toca ese stem cerca de esa altura
    for st, info in info_stems.items():
        for n in info["notas"]:
            if not n.get("nueva"):
                continue
            mejor, dist = None, 1e9
            for i, p in enumerate(nuevas_pistas):
                if p["bateria"]:
                    continue
                for m, o in zip(p["notas"], p["origen"]):
                    if o != st or abs(m[0] - n["s"]) > 6:
                        continue
                    d = abs(m[2] - n["p"]) + 2 * abs(m[0] - n["s"])
                    if d < dist:
                        mejor, dist = i, d
            if mejor is None:
                continue
            q = nuevas_pistas[mejor]
            nueva = [round(n["s"], 4), round(n["e"], 4), n["p"], n["v"]]
            q["notas"].append(nueva)
            q["v_decision"].append(n["v"])
            q["origen"].append(st)
            q["confianza"].append(0.5)
            cambios.append({"tipo": "escucha", "pista": mejor, "t": nueva[0], "antes": None,
                            "despues": nueva[:3], "confianza": 0.6,
                            "motivo": "Se oye en el stem y ninguna nota lo tocaba: se añade."})
    for p in nuevas_pistas:
        if p["bateria"]:
            continue
        orden = sorted(range(len(p["notas"])), key=lambda k: (p["notas"][k][0], p["notas"][k][2]))
        p["notas"] = [p["notas"][k] for k in orden]
        p["origen"] = [p["origen"][k] for k in orden]
        p["confianza"] = [p["confianza"][k] for k in orden]
        p["v_decision"] = [p["v_decision"][k] for k in orden]

    if velocidad_musical:
        try:
            import velocidad
            if velocidad.modo() == "acustica":
                velocidad.aplicar_musical(salida, nuevas_pistas)
            else:
                _velocity_musical(salida, nuevas_pistas, info_stems)
        except Exception as e:  # noqa: BLE001 - sin motor de velocity se queda la de la escucha
            print("      Aviso: velocity musical no disponible:", e)

    # render real con los samples de cada pista y parecido con la canción por sección
    if progreso:
        progreso(0.85, "Tocando la reconstrucción con sus sonidos...")
    largo = int(dur_total * SR)
    mezcla_rec = np.zeros(largo, np.float32)
    variantes = muestrarios_seccion(salida, tramos)
    for i, p in enumerate(nuevas_pistas):
        mu = por_pista.get(i)
        if not mu:
            continue
        for k, (a, b) in enumerate(tramos):   # cada parte con los sonidos de esa parte
            ns = [n for n in p["notas"] if a - 0.02 <= n[0] < b - 0.02 or (k == 0 and n[0] < a)
                  or (k == len(tramos) - 1 and n[0] >= b - 0.02)]
            mezcla_rec += tocar(variantes.get((i, k), mu), ns, largo)
    secciones_info = []
    original = None
    for cand in list(salida.parent.glob("*.mp3")) + list(salida.parent.glob("*.wav")) + list(salida.parent.glob("*.*")):
        if cand.suffix.lower() in (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aiff", ".aac"):
            original = cand
            break
    stems_mezcla = None
    if (salida / "stems").exists():
        partes = [cargar(w) for w in sorted((salida / "stems").glob("*.wav"))]
        if partes:
            L = max(len(x) for x in partes)
            stems_mezcla = np.zeros(L, np.float32)
            for x in partes:
                stems_mezcla[:len(x)] += x
    ref_audio = stems_mezcla if stems_mezcla is not None else (cargar(original) if original else None)
    if ref_audio is not None:
        L = min(len(ref_audio), largo)
        A, B = cqt(ref_audio[:L]), cqt(mezcla_rec[:L])
        # mismo nivel general
        B *= float(A.sum() / (B.sum() + EPS))
        ref = float(np.percentile(A, 99.5))
        for k, ((a, b), nom) in enumerate(zip(tramos, nombres)):
            fa, fb = int(a * FPS), min(A.shape[1], int(b * FPS))
            sec = {"nombre": nom, "inicio": a, "fin": b,
                   "parecido": round(parecido(A[:, fa:fb], B[:, fa:fb], ref), 3) if fb > fa else None,
                   "stems": {}}
            for st, info in info_stems.items():
                sec["stems"][st] = {"antes": round(info["antes"][k], 3), "despues": round(info["despues"][k], 3)}
            secciones_info.append(sec)
    resumen = {
        "secciones": secciones_info,
        "stems": {st: {"antes": round(i["total_antes"], 3), "despues": round(i["total_despues"], 3),
                       "borradas": i["borradas"], "añadidas": i["añadidas"]} for st, i in info_stems.items()},
        "borradas": sum(i["borradas"] for i in info_stems.values()),
        "añadidas": sum(i["añadidas"] for i in info_stems.values()),
    }
    resumen["velocidades"] = sum(len(i["notas"]) for i in info_stems.values())
    resumen["sonidos_seccion"] = len(variantes)
    sp = [s["parecido"] for s in secciones_info if s["parecido"] is not None]
    resumen["parecido"] = round(float(np.mean(sp)), 3) if sp else None
    # validación audio vs MIDI con varias medidas: ¿lo que no se parece son las NOTAS o el SONIDO? (comparar.py)
    if ref_audio is not None:
        try:
            import comparar
            L = min(len(ref_audio), largo)
            v = comparar.comparar(ref_audio[:L], mezcla_rec[:L])
            resumen["validacion"] = {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()}
        except Exception as e:  # noqa: BLE001 - la validación nunca debe impedir la escucha
            print("No se pudo hacer la validación multi-medida:", e)
    carpeta = salida / "escucha"
    carpeta.mkdir(exist_ok=True)
    if escribir_audio:
        import soundfile as sf
        pico = float(np.abs(mezcla_rec).max()) + EPS
        # WAV: escribir OGG largos con libsndfile puede cerrar el programa
        sf.write(str(carpeta / "reconstruccion.wav"), mezcla_rec / pico * 0.9, SR, subtype="PCM_16")
        resumen["audio"] = "escucha/reconstruccion.wav"
    (carpeta / "escucha.json").write_text(json.dumps(resumen, ensure_ascii=False, indent=1))
    if guardar:
        datos["pistas"] = nuevas_pistas
        datos["escucha"] = {k: v for k, v in resumen.items() if k != "secciones"}
        rc = datos.setdefault("resumen_cambios", {})
        rc["escucha"] = sum(1 for c in cambios if c.get("tipo") == "escucha")
        if "notas" in datos:
            datos["notas"]["despues"] = sum(len(p["notas"]) for p in nuevas_pistas)
        datos.setdefault("descripciones", {})["escucha"] = "Escucha: tocada con sus sonidos y comparada con el stem"
        if datos.get("midi"):
            reescribir_midi(Path(datos["midi"]), nuevas_pistas)
        (salida / archivo).write_text(json.dumps(datos, ensure_ascii=False))
    if progreso:
        progreso(1.0, "Escucha terminada")
    return resumen


if __name__ == "__main__":
    r = mejorar(Path(sys.argv[1]), guardar="--no-guardar" not in sys.argv)
    print(json.dumps({k: v for k, v in r.items() if k != "secciones"}, ensure_ascii=False, indent=1))
    for s in r["secciones"]:
        print(f"{s['nombre']:14} {s['parecido']}", {k: (v['antes'], v['despues']) for k, v in s['stems'].items()})
