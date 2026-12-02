"""
musica/analisis.py - Análisis musical de una Pieza: tonalidad, escala, acordes, progresión, tempo, compás,
duraciones, silencios, síncopas, patrones rítmicos, velocity, articulación, rangos y polifonía.

Cada medida es explícita (sin cajas negras) para que sirva de rasgo de aprendizaje, de condición para generar y
de base del evaluador. Precisión medida con las anotaciones de POP909 (ver pruebas y README).
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from . import teoria as T
from .pieza import TICKS, Pieza

DURACIONES = [(0.25, "semicorchea"), (1 / 3, "tresillo"), (0.5, "corchea"), (0.75, "corchea con puntillo"),
              (1.0, "negra"), (1.5, "negra con puntillo"), (2.0, "blanca"), (3.0, "blanca con puntillo"), (4.0, "redonda")]


# ----------------------------------------------------------------------------- tonalidad y acordes
def analizar_tonalidad(pz: Pieza) -> dict:
    ns = [n for _, n in pz.notas()]
    perfil = T.perfil_alturas(ns)
    bajo = T.perfil_alturas([n for n in ns if n[2] < 55])
    ton = T.tonalidad(perfil, bajo)
    ton["escala"] = T.mejor_escala(perfil, ton["tonica"]) if ton["modo"] == "mayor" or True else ton["modo"]
    if T.MODO_BASE[ton["escala"]] != ton["modo"]:
        ton["escala"] = ton["modo"]
    dentro = sum(perfil[(ton["tonica"] + i) % 12] for i in T.ESCALAS[ton["escala"]]) / max(perfil.sum(), 1e-9)
    ton["notas_en_escala"] = round(float(dentro), 3)
    return ton


def acordes(pz: Pieza, por_pulso: int = 1, sietes: bool = True) -> list:
    """Acorde en cada tramo de `por_pulso` pulsos; luego se unen tramos iguales seguidos.
    Devuelve [[inicio_s, fin_s, raiz, calidad, ajuste], ...]."""
    ns = [n for _, n in pz.notas()]
    if not ns:
        return []
    ini = np.array([n[0] for n in ns])
    fin = np.array([n[1] for n in ns])
    alt = np.array([n[2] for n in ns])
    vel = np.array([n[3] for n in ns], float)
    b = pz.pulsos
    tramos = []
    for k in range(0, len(b) - 1, por_pulso):
        a, z = b[k], b[min(k + por_pulso, len(b) - 1)]
        sol = np.clip(np.minimum(fin, z) - np.maximum(ini, a), 0, None)
        m = sol > 0
        if not m.any():
            tramos.append([a, z, None])
            continue
        w = np.zeros(12)
        np.add.at(w, alt[m] % 12, sol[m] * (0.5 + vel[m] / 254))
        bajo = int(alt[m][np.argmin(alt[m])])
        tramos.append([a, z, T.reconocer_acorde(w, bajo, sietes)])
    # suavizado: un tramo aislado distinto entre dos iguales con poco ajuste se une a ellos
    for i in range(1, len(tramos) - 1):
        x, y, z = tramos[i - 1][2], tramos[i][2], tramos[i + 1][2]
        if x and z and y and x[:2] == z[:2] and y[:2] != x[:2] and y[2] < x[2]:
            tramos[i][2] = x
    out = []
    for a, z, c in tramos:
        if c is None:
            continue
        if out and out[-1][2] == c[0] and out[-1][3] == c[1] and abs(out[-1][1] - a) < 1e-6:
            out[-1][1] = z
        else:
            out.append([float(a), float(z), int(c[0]), c[1], float(c[2])])
    return out


def progresion(pz: Pieza, acs: list, ton: dict) -> list:
    """Grado (romano) del acorde que más dura en cada compás."""
    res = []
    for c in range(pz.n_compases()):
        p0 = pz.primer_compas + c * pz.numerador
        a, z = pz.a_segundos(p0), pz.a_segundos(p0 + pz.numerador)
        dur = Counter()
        for s, e, r, q, _ in acs:
            d = min(e, z) - max(s, a)
            if d > 0:
                dur[(r, q)] += d
        if dur:
            (r, q), _ = dur.most_common(1)[0]
            res.append(T.romano(r, q, ton["tonica"]))
        else:
            res.append("-")
    return res


# ----------------------------------------------------------------------------- ritmo
def posiciones(pz: Pieza, notas) -> np.ndarray:
    """Posición de cada inicio en ticks dentro del compás (TICKS por pulso)."""
    p = pz.a_pulsos([n[0] for n in notas]) - pz.primer_compas
    return np.round(p * TICKS).astype(int) % (TICKS * pz.numerador)


def duracion_en_pulsos(pz: Pieza, n) -> float:
    a, b = pz.a_pulsos([n[0], n[1]])
    return float(b - a)


def nombre_duracion(d: float) -> str:
    return min(DURACIONES, key=lambda x: abs(np.log2(max(d, 1e-3) / x[0])))[1]


def peso_metrico(tick: int, numerador: int) -> int:
    """3 = inicio de compás, 2 = pulso fuerte (mitad del 4/4), 1 = pulso, 0 = corchea, -1 = semicorchea/otro."""
    if tick == 0:
        return 3
    if tick % TICKS == 0:
        return 2 if (numerador == 4 and tick == 2 * TICKS) else 1
    if tick % (TICKS // 2) == 0:
        return 0
    return -1


def sincopa(pz: Pieza, notas) -> float:
    """Fracción de notas que empiezan en una posición débil y se sostienen sobre una más fuerte (síncopa)."""
    if not notas:
        return 0.0
    pos = posiciones(pz, notas)
    k = 0
    for n, t in zip(notas, pos):
        w = peso_metrico(int(t), pz.numerador)
        if w >= 1:
            continue
        d = duracion_en_pulsos(pz, n) * TICKS
        siguiente = (int(t) // (TICKS // 2) + 1) * (TICKS // 2)
        if d > (siguiente - t) and peso_metrico(siguiente % (TICKS * pz.numerador), pz.numerador) > w:
            k += 1
    return round(k / len(notas), 3)


def patrones(pz: Pieza, notas, paso: int = 3, top: int = 4) -> list:
    """Patrones rítmicos por compás (rejilla de semicorcheas: 'x' = ataque) más frecuentes."""
    if not notas:
        return []
    por = {}
    pp = pz.a_pulsos([n[0] for n in notas]) - pz.primer_compas
    for v in pp:
        c = int(np.floor(v / pz.numerador))
        t = int(round((v - c * pz.numerador) * TICKS / paso))
        if c >= 0 and 0 <= t < pz.numerador * TICKS // paso:
            por.setdefault(c, set()).add(t)
    n = pz.numerador * TICKS // paso
    cnt = Counter("".join("x" if i in s else "." for i in range(n)) for s in por.values())
    total = sum(cnt.values())
    return [{"patron": k, "veces": v, "fraccion": round(v / total, 3)} for k, v in cnt.most_common(top)]


def silencios(pz: Pieza, notas) -> dict:
    """Huecos entre notas (de una línea) en pulsos."""
    if len(notas) < 2:
        return {"n": 0, "fraccion_tiempo": 0.0}
    ns = sorted(notas)
    huecos = []
    fin = ns[0][1]
    for n in ns[1:]:
        if n[0] > fin:
            huecos.append(float(pz.a_pulsos(n[0]) - pz.a_pulsos(fin)))
        fin = max(fin, n[1])
    huecos = [h for h in huecos if h >= 0.24]
    total = float(pz.a_pulsos(ns[-1][1]) - pz.a_pulsos(ns[0][0])) or 1.0
    return {"n": len(huecos), "fraccion_tiempo": round(sum(huecos) / total, 3),
            "medio_pulsos": round(float(np.mean(huecos)), 3) if huecos else 0.0}


def articulacion(notas) -> dict:
    """Legato/staccato: duración de la nota frente al tiempo hasta la siguiente (de la misma línea)."""
    ns = sorted(notas)
    r = []
    for a, b in zip(ns, ns[1:]):
        ioi = b[0] - a[0]
        if ioi > 0.03:
            r.append((a[1] - a[0]) / ioi)
    if not r:
        return {"legato": 0.0, "staccato": 0.0, "relacion_media": 0.0}
    r = np.array(r)
    return {"legato": round(float(np.mean(r >= 0.9)), 3), "staccato": round(float(np.mean(r <= 0.5)), 3),
            "relacion_media": round(float(np.median(r)), 3)}


def dinamica(notas) -> dict:
    if not notas:
        return {}
    v = np.array([n[3] for n in notas], float)
    acento = v > v.mean() + v.std()
    return {"media": round(float(v.mean()), 1), "desviacion": round(float(v.std()), 1), "min": int(v.min()),
            "max": int(v.max()), "acentos": round(float(acento.mean()), 3)}


def melodia(notas) -> dict:
    """Intervalos de una línea (se usa la nota más aguda cuando hay varias a la vez)."""
    ns = sorted(notas)
    linea = []
    for n in ns:
        if linea and abs(n[0] - linea[-1][0]) < 0.03:
            if n[2] > linea[-1][2]:
                linea[-1] = n
        else:
            linea.append(n)
    if len(linea) < 3:
        return {}
    it = np.diff([n[2] for n in linea])
    a = np.abs(it)
    saltos = np.where(a > 4)[0]
    # un salto "se recupera" si la siguiente nota va por grado conjunto en sentido contrario
    rec = [i for i in saltos if i + 1 < len(it) and 0 < abs(it[i + 1]) <= 2 and np.sign(it[i + 1]) != np.sign(it[i])]
    return {"grados_conjuntos": round(float(np.mean((a >= 1) & (a <= 2))), 3), "repetidas": round(float(np.mean(a == 0)), 3),
            "saltos": round(float(np.mean(a > 4)), 3), "salto_max": int(a.max()),
            "saltos_recuperados": round(len(rec) / len(saltos), 3) if len(saltos) else 1.0,
            "intervalo_medio": round(float(a.mean()), 2)}


def polifonia(notas) -> float:
    from .pieza import _polifonia
    return round(float(_polifonia(notas)), 2)


# ----------------------------------------------------------------------------- informe completo
def analizar(pz: Pieza, detalle_pistas: bool = True) -> dict:
    ton = analizar_tonalidad(pz)
    acs = acordes(pz)
    ns_all = [n for _, n in pz.notas()]
    durs = [duracion_en_pulsos(pz, n) for n in ns_all]
    res = {
        "nombre": pz.nombre, "tempo": round(pz.tempo, 2), "compas": f"{pz.numerador}/4", "compases": pz.n_compases(),
        "duracion_s": round(max((n[1] for _, n in pz.notas(True)), default=0.0), 2),
        "tonalidad": ton,
        "acordes": [[round(a, 3), round(b, 3), T.nombre_acorde(r, q), round(f, 2)] for a, b, r, q, f in acs],
        "progresion": progresion(pz, acs, ton),
        "duraciones": dict(Counter(nombre_duracion(d) for d in durs).most_common()),
        "notas": len(ns_all),
    }
    if detalle_pistas:
        res["pistas"] = []
        for p in pz.pistas:
            info = {"nombre": p.nombre, "rol": p.rol, "bateria": p.bateria, "notas": len(p.notas),
                    "patrones": patrones(pz, p.notas), "dinamica": dinamica(p.notas), "sincopa": sincopa(pz, p.notas)}
            if not p.bateria and p.notas:
                alt = [n[2] for n in p.notas]
                info.update(rango=[int(min(alt)), int(max(alt))], rango_txt=f"{T.nombre_nota(min(alt))}–{T.nombre_nota(max(alt))}",
                            polifonia=polifonia(p.notas), articulacion=articulacion(p.notas),
                            silencios=silencios(pz, p.notas), melodia=melodia(p.notas))
            res["pistas"].append(info)
    return res


# ----------------------------------------------------------------------------- precisión frente a anotaciones
def precision_acordes(pz: Pieza, acs: list, paso: float = 0.1) -> dict:
    """Acierto de raíz y de raíz+mayor/menor frente a pz.anotaciones['acordes'] (muestreando cada `paso` s)."""
    ref = pz.anotaciones.get("acordes") or []
    if not ref or not acs:
        return {}
    t = np.arange(max(ref[0][0], acs[0][0]), min(ref[-1][1], acs[-1][1]), paso)

    def en(lst, x):
        for a in lst:
            if a[0] <= x < a[1]:
                return a
        return None
    raiz = tri = n = 0
    menor = {"min", "min7", "dim", "hdim7", "dim7"}
    for x in t:
        r, e = en(ref, x), en(acs, x)
        if r is None or e is None:
            continue
        n += 1
        if r[2] == e[2]:
            raiz += 1
            if (r[3] in menor) == (e[3] in menor):
                tri += 1
    return {"raiz": round(raiz / n, 3), "mayor_menor": round(tri / n, 3), "muestras": n} if n else {}
