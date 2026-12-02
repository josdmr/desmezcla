"""
musica/teoria.py - Teoría musical básica y verificable: notas, escalas, tonalidades, acordes y grados.

Todo es determinista (sin aprendizaje): es la "regla" con la que se analizan los ejemplos, se condiciona
el modelo generativo y se evalúa lo generado.
"""
from __future__ import annotations

import re

import numpy as np

NOMBRES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOMBRES_ES = ["Do", "Do#", "Re", "Re#", "Mi", "Fa", "Fa#", "Sol", "Sol#", "La", "La#", "Si"]
_ALIAS = {"Db": 1, "Eb": 3, "Gb": 6, "Ab": 8, "Bb": 10, "Cb": 11, "Fb": 4, "E#": 5, "B#": 0}

ESCALAS = {
    "mayor": [0, 2, 4, 5, 7, 9, 11],
    "menor": [0, 2, 3, 5, 7, 8, 10],            # natural (eólica)
    "menor_armonica": [0, 2, 3, 5, 7, 8, 11],
    "menor_melodica": [0, 2, 3, 5, 7, 9, 11],
    "dorica": [0, 2, 3, 5, 7, 9, 10],
    "frigia": [0, 1, 3, 5, 7, 8, 10],
    "lidia": [0, 2, 4, 6, 7, 9, 11],
    "mixolidia": [0, 2, 4, 5, 7, 9, 10],
    "locria": [0, 1, 3, 5, 6, 8, 10],
    "pentatonica_mayor": [0, 2, 4, 7, 9],
    "pentatonica_menor": [0, 3, 5, 7, 10],
    "blues": [0, 3, 5, 6, 7, 10],
}
# modo "base" (mayor/menor) de cada escala, para el perfil de tonalidad y los grados
MODO_BASE = {k: ("mayor" if k in ("mayor", "lidia", "mixolidia", "pentatonica_mayor") else "menor") for k in ESCALAS}

# perfiles de Krumhansl-Kessler (pesos de cada grado en una tonalidad)
PERFIL_MAYOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
PERFIL_MENOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# acordes: intervalos desde la raíz. El orden importa en empates (los más simples primero)
CALIDADES = {
    "maj": (0, 4, 7), "min": (0, 3, 7), "dim": (0, 3, 6), "aug": (0, 4, 8),
    "sus4": (0, 5, 7), "sus2": (0, 2, 7),
    "7": (0, 4, 7, 10), "maj7": (0, 4, 7, 11), "min7": (0, 3, 7, 10), "hdim7": (0, 3, 6, 10), "dim7": (0, 3, 6, 9),
}
SIMBOLO = {"maj": "", "min": "m", "dim": "dim", "aug": "aug", "sus4": "sus4", "sus2": "sus2", "7": "7",
           "maj7": "maj7", "min7": "m7", "hdim7": "m7b5", "dim7": "dim7"}
ROMANOS = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]


def nombre_nota(p: int, es: bool = False) -> str:
    return (NOMBRES_ES if es else NOMBRES)[int(p) % 12] + str(int(p) // 12 - 1)


def clase(nombre: str) -> int:
    """'C#' / 'Db' / 'Do#' -> clase de altura 0..11."""
    n = nombre.strip()
    for i, x in enumerate(NOMBRES_ES):
        if n.lower() == x.lower():
            return i
    if n in _ALIAS:
        return _ALIAS[n]
    base = NOMBRES.index(n[0].upper())
    return (base + n[1:].count("#") - n[1:].count("b")) % 12


def escala_pcs(tonica: int, escala: str = "mayor") -> set[int]:
    return {(tonica + i) % 12 for i in ESCALAS[escala]}


# ----------------------------------------------------------------------------- tonalidad
def perfil_alturas(notas, peso_duracion: bool = True) -> np.ndarray:
    """Histograma de clases de altura de notas (s, e, p, v[, ...]), ponderado por duración y fuerza."""
    h = np.zeros(12)
    for n in notas:
        d = max(0.05, float(n[1]) - float(n[0])) if peso_duracion else 1.0
        h[int(n[2]) % 12] += d * (0.5 + float(n[3]) / 254)
    return h


def tonalidad(perfil: np.ndarray, bajo: np.ndarray | None = None) -> dict:
    """Tonalidad por correlación con los perfiles de Krumhansl. `bajo` (histograma de las notas graves) ayuda a
    distinguir mayor de su relativa menor. Devuelve tonica, modo, confianza (correlación) y la segunda opción."""
    perfil = np.asarray(perfil, float)
    if perfil.sum() <= 0:
        return {"tonica": 0, "modo": "mayor", "confianza": 0.0, "nombre": "C mayor", "alternativa": None}
    cands = []
    for t in range(12):
        for modo, ref in (("mayor", PERFIL_MAYOR), ("menor", PERFIL_MENOR)):
            cands.append((float(np.corrcoef(perfil, np.roll(ref, t))[0, 1]), t, modo))
    cands.sort(reverse=True)
    r, t, modo = cands[0]
    if bajo is not None and np.sum(bajo) > 0:
        rel = (t + 9) % 12 if modo == "mayor" else (t + 3) % 12
        alt = next(c for c in cands if c[1] == rel and c[2] != modo)
        if bajo[rel] > bajo[t] * 1.15 and alt[0] > r - 0.08:
            r, t, modo = alt
    seg = next(c for c in cands if (c[1], c[2]) != (t, modo))
    return {"tonica": t, "modo": modo, "confianza": round(r, 3), "nombre": f"{NOMBRES[t]} {modo}",
            "alternativa": {"tonica": seg[1], "modo": seg[2], "confianza": round(seg[0], 3)}}


def mejor_escala(perfil: np.ndarray, tonica: int) -> str:
    """Qué escala (de ESCALAS, con esa tónica) cubre mejor las notas, prefiriendo las de 7 notas."""
    p = np.asarray(perfil, float)
    total = p.sum() or 1.0
    mejor, nombre = -1.0, "mayor"
    for k, ints in ESCALAS.items():
        cub = sum(p[(tonica + i) % 12] for i in ints) / total
        punt = cub - 0.015 * abs(len(ints) - 7) - (0.004 if k not in ("mayor", "menor") else 0)
        if punt > mejor:
            mejor, nombre = punt, k
    return nombre


# ----------------------------------------------------------------------------- acordes
def acorde_pcs(raiz: int, calidad: str) -> list[int]:
    return [(raiz + i) % 12 for i in CALIDADES[calidad]]


def nombre_acorde(raiz: int, calidad: str, bajo: int | None = None) -> str:
    s = NOMBRES[raiz % 12] + SIMBOLO[calidad]
    if bajo is not None and bajo % 12 != raiz % 12:
        s += "/" + NOMBRES[bajo % 12]
    return s


_ETIQ = {"maj": "maj", "min": "min", "dim": "dim", "aug": "aug", "sus4": "sus4", "sus2": "sus2", "7": "7",
         "maj7": "maj7", "min7": "min7", "hdim7": "hdim7", "dim7": "dim7", "maj6": "maj", "min6": "min",
         "9": "7", "maj9": "maj7", "min9": "min7", "11": "7", "13": "7", "minmaj7": "min", "sus4(b7)": "sus4",
         "sus4(b7,9)": "sus4", "sus2(b7)": "sus2", "7(b9)": "7", "7(#9)": "7", "aug7": "aug", "min11": "min7"}


def leer_acorde(texto: str) -> tuple[int, str, int | None] | None:
    """Etiquetas tipo Harte/POP909 ('C#:min7', 'G:maj/3', 'N') o tipo pop ('C#m7', 'G/B', 'Bbmaj7')."""
    t = texto.strip()
    if t in ("N", "X", ""):
        return None
    if ":" in t:
        raiz_t, resto = t.split(":", 1)
        cal_t, _, bajo_t = resto.partition("/")
        cal = _ETIQ.get(cal_t.split("(")[0] if cal_t not in _ETIQ else cal_t, "maj")
        raiz = clase(raiz_t)
        bajo = None
        if bajo_t:
            grados = {"1": 0, "b2": 1, "2": 2, "b3": 3, "3": 4, "4": 5, "#4": 6, "b5": 6, "5": 7, "#5": 8, "b6": 8,
                      "6": 9, "b7": 10, "7": 11}
            bajo = (raiz + grados.get(bajo_t, 0)) % 12
        return raiz, cal, bajo
    m = re.match(r"^([A-G][#b]?)(maj7|m7b5|m7|dim7|dim|aug|sus4|sus2|maj|min|m|7)?(?:/([A-G][#b]?))?$", t)
    if not m:
        return None
    cal = {None: "maj", "maj": "maj", "min": "min", "m": "min", "m7": "min7", "maj7": "maj7", "7": "7", "dim": "dim",
           "dim7": "dim7", "aug": "aug", "sus4": "sus4", "sus2": "sus2", "m7b5": "hdim7"}[m.group(2)]
    return clase(m.group(1)), cal, (clase(m.group(3)) if m.group(3) else None)


def reconocer_acorde(pesos: np.ndarray, bajo: int | None = None, sietes: bool = True) -> tuple[int, str, float] | None:
    """Acorde que mejor explica un vector de 12 pesos (energía o duración de cada clase de altura).
    Puntuación = notas del acorde presentes - notas ajenas - notas del acorde ausentes, con bonus si el bajo
    es la raíz. Devuelve (raiz, calidad, ajuste 0..1) o None si no hay suficientes notas."""
    w = np.asarray(pesos, float)
    if w.sum() <= 0 or np.count_nonzero(w > 0.05 * w.max()) < 2:
        return None
    w = w / w.sum()
    mejor = None
    for cal, ints in CALIDADES.items():
        if not sietes and len(ints) > 3:
            continue
        for r in range(12):
            dentro = [(r + i) % 12 for i in ints]
            cubre = w[dentro].sum()
            ausentes = sum(1 for k in dentro if w[k] < 0.02) / len(dentro)
            punt = cubre - 0.5 * (1 - cubre) - 0.35 * ausentes - (0.04 if len(ints) > 3 else 0)
            punt -= {"dim": 0.05, "aug": 0.08, "sus4": 0.04, "sus2": 0.05, "dim7": 0.08}.get(cal, 0)
            if bajo is not None and bajo % 12 == r:
                punt += 0.08
            if mejor is None or punt > mejor[2]:
                mejor = (r, cal, punt)
    r, cal, punt = mejor
    return r, cal, round(float(np.clip(punt, 0, 1)), 3)


def grado(raiz: int, tonica: int) -> int:
    return (raiz - tonica) % 12


def romano(raiz: int, calidad: str, tonica: int) -> str:
    g = ROMANOS[grado(raiz, tonica)]
    if calidad in ("min", "min7", "dim", "hdim7", "dim7"):
        g = g.lower()
    return g + {"dim": "°", "hdim7": "ø7", "dim7": "°7", "aug": "+", "7": "7", "maj7": "maj7", "min7": "7",
                "sus4": "sus4", "sus2": "sus2"}.get(calidad, "")


def tonos_del_acorde(raiz: int, calidad: str) -> set[int]:
    return set(acorde_pcs(raiz, calidad))
