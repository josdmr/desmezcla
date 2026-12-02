"""
musica/tokens.py - Representación simbólica para el modelo: Pieza <-> secuencia de eventos (tipo REMI).

Una secuencia es UNA pista (un papel: melodía, bajo, acordes, batería...) en una ventana de compases, en 4/4,
TRANSPUESTA A DO (tónica = C): así el modelo aprende grados de la escala y funciones armónicas, no tonos
absolutos; al generar se transpone a la tonalidad pedida.

  condiciones: ROL_x GEN_x MODO_x DENS_x SINC_x REG_x      (qué hay que generar)
  por compás:  BAR
  por evento:  POS_t (0..47, 12 por pulso) [CH_g_c] NOTA_p DUR_d VEL_v
               CH_g_c: acorde (grado 0..11 respecto a la tónica + calidad) cuando cambia: contexto armónico.
La batería usa DRUM_k (9 clases, mapeo GM estándar) en lugar de NOTA_p.
"""
from __future__ import annotations

import numpy as np

from .pieza import TICKS

ROLES_MODELO = ["melodia", "contramelodia", "acordes", "bajo", "percusion"]
GENEROS_MODELO = ["pop", "folk", "clasica", "rock", "funk", "jazz", "hiphop", "afro", "edm", "otro"]
DURS = [1, 2, 3, 4, 6, 8, 9, 12, 16, 18, 24, 30, 36, 48, 60, 72, 96, 144, 192]
CALIDAD_SIMPLE = {"maj": "M", "min": "m", "dim": "d", "aug": "a", "sus4": "s", "sus2": "s", "7": "7",
                  "maj7": "M", "min7": "m", "hdim7": "d", "dim7": "d"}
CALIDADES_TOK = ["M", "m", "d", "a", "s", "7"]
# batería: clases (Gillick et al. 2019, Groove MIDI) -> nota GM representativa
DRUM_CLASES = [("bombo", [35, 36], 36), ("caja", [38, 40, 37, 39], 38), ("hh_cerrado", [42, 22, 44], 42),
               ("hh_abierto", [46, 26], 46), ("tom_grave", [43, 58, 41], 43), ("tom_medio", [47, 45], 45),
               ("tom_agudo", [50, 48], 50), ("crash", [49, 55, 57, 52], 49), ("ride", [51, 59, 53], 51)]
_DRUM_DE = {p: k for k, (_, ps, _) in enumerate(DRUM_CLASES) for p in ps}
PASOS = TICKS * 4        # 4/4


def construir_vocabulario() -> list[str]:
    v = ["PAD", "BOS", "EOS", "BAR"]
    v += [f"ROL_{r}" for r in ROLES_MODELO] + [f"GEN_{g}" for g in GENEROS_MODELO]
    v += ["MODO_mayor", "MODO_menor"] + [f"DENS_{i}" for i in range(4)] + [f"SINC_{i}" for i in range(3)]
    v += [f"REG_{i}" for i in range(4)]
    v += [f"POS_{i}" for i in range(PASOS)]
    v += [f"CH_{g}_{c}" for g in range(12) for c in CALIDADES_TOK] + ["CH_N"]
    v += [f"NOTA_{p}" for p in range(21, 109)] + [f"DRUM_{k}" for k in range(len(DRUM_CLASES))]
    v += [f"DUR_{d}" for d in DURS] + [f"VEL_{i}" for i in range(8)]
    return v


VOCAB = construir_vocabulario()
ID = {t: i for i, t in enumerate(VOCAB)}


def dur_tok(ticks: float) -> int:
    return min(DURS, key=lambda d: abs(np.log(max(ticks, 0.5) / d)))


def vel_tok(v: int) -> int:
    return int(np.clip(v // 16, 0, 7))


def vel_de_tok(i: int) -> int:
    return int(i * 16 + 8)


def densidad_bin(notas_por_compas: float, rol: str) -> int:
    lim = {"percusion": (8, 14, 22), "acordes": (6, 12, 20)}.get(rol, (2.5, 5, 9))
    return int(np.searchsorted(lim, notas_por_compas))


def sinc_bin(s: float) -> int:
    return int(np.searchsorted((0.12, 0.3), s))


def registro_bin(media: float) -> int:
    return int(np.searchsorted((45, 57, 69), media))


# ----------------------------------------------------------------------------- Pieza -> eventos
def eventos_de_pista(pz, pista, acordes: list, tonica: int, c0: int, c1: int) -> list:
    """Eventos de una pista entre los compases c0 y c1 (sin condiciones). acordes: [[s,e,raiz,cal,...]]."""
    out = []
    ns = sorted(pista.notas)
    if not ns:
        return out
    ini_p = pz.a_pulsos([n[0] for n in ns]) - pz.primer_compas
    fin_p = pz.a_pulsos([n[1] for n in ns]) - pz.primer_compas
    ac_p = [(float(pz.a_pulsos(a[0]) - pz.primer_compas), float(pz.a_pulsos(a[1]) - pz.primer_compas), a[2], a[3])
            for a in acordes]
    ultimo_ch = None
    k = 0
    for c in range(c0, c1):
        out.append("BAR")
        ultimo_pos = None
        en_compas = []
        while k < len(ns) and ini_p[k] < (c + 1) * 4 - 1e-6:
            if ini_p[k] >= c * 4 - 1e-6:
                en_compas.append(k)
            k += 1
        for i in en_compas:
            t = int(round((ini_p[i] - c * 4) * TICKS))
            if t >= PASOS:
                continue
            if t != ultimo_pos:
                out.append(f"POS_{t}")
                ultimo_pos = t
                if not pista.bateria:
                    ch = next((a for a in ac_p if a[0] <= ini_p[i] + 1e-6 < a[1]), None)
                    tok = "CH_N" if ch is None else f"CH_{(ch[2] - tonica) % 12}_{CALIDAD_SIMPLE[ch[3]]}"
                    if tok != ultimo_ch:
                        out.append(tok)
                        ultimo_ch = tok
            n = ns[i]
            if pista.bateria:
                cl = _DRUM_DE.get(int(n[2]))
                if cl is None:
                    continue
                out += [f"DRUM_{cl}", "DUR_3", f"VEL_{vel_tok(n[3])}"]
            else:
                p = int(n[2]) - tonica
                while p < 21:
                    p += 12
                while p > 108:
                    p -= 12
                d = dur_tok((fin_p[i] - ini_p[i]) * TICKS)
                out += [f"NOTA_{p}", f"DUR_{d}", f"VEL_{vel_tok(n[3])}"]
        # (se reinicia el último acorde en cada compás: el modelo siempre ve el contexto armónico)
        ultimo_ch = None
    return out


def condiciones(rol: str, genero: str, modo: str, dens: int, sinc: int, reg: int) -> list:
    g = genero if genero in GENEROS_MODELO else "otro"
    return [f"ROL_{rol}", f"GEN_{g}", f"MODO_{modo}", f"DENS_{dens}", f"SINC_{sinc}", f"REG_{reg}"]


def rol_modelo(rol: str) -> str | None:
    return {"melodia": "melodia", "lead": "melodia", "contramelodia": "contramelodia", "acordes": "acordes",
            "pad": "acordes", "arpegio": "acordes", "pluck": "melodia", "bajo": "bajo", "sub": "bajo", "808": "bajo",
            "percusion": "percusion"}.get(rol)


def ejemplos_de_pieza(pz, genero: str, ventana: int = 8, salto: int = 4) -> list[list[int]]:
    """Secuencias de entrenamiento (ids) de una pieza en 4/4: una por pista y ventana de compases."""
    from . import analisis as A
    if pz.numerador != 4:
        return []
    con_altura = any(True for _ in pz.notas())
    ton = A.analizar_tonalidad(pz) if con_altura else {"tonica": 0, "modo": "mayor"}
    ref = pz.anotaciones.get("tonalidad")
    if ref:
        ton = {**ton, **ref}
    acs = pz.anotaciones.get("acordes") or (A.acordes(pz, sietes=False) if con_altura else [])
    tonica = int(ton["tonica"])
    nc = pz.n_compases()
    out = []
    for pista in pz.pistas:
        rol = rol_modelo(pista.rol)
        if rol is None or not pista.notas:
            continue
        for c0 in range(0, max(1, nc - ventana + 1), salto):
            c1 = min(nc, c0 + ventana)
            ev = eventos_de_pista(pz, pista, acs, tonica, c0, c1)
            n_notas = sum(1 for e in ev if e.startswith(("NOTA_", "DRUM_")))
            if n_notas < 3:
                continue
            notas_v = [n for n in pista.notas if c0 * 4 <= pz.a_pulsos(n[0]) - pz.primer_compas < c1 * 4]
            dens = densidad_bin(n_notas / (c1 - c0), rol)
            sinc = sinc_bin(A.sincopa(pz, notas_v)) if notas_v else 0
            reg = registro_bin(np.mean([n[2] for n in notas_v]) - tonica if not pista.bateria else 50) if notas_v else 1
            seq = ["BOS"] + condiciones(rol, genero, ton["modo"], dens, sinc, reg) + ev + ["EOS"]
            out.append([ID[t] for t in seq])
    return out


# ----------------------------------------------------------------------------- eventos -> notas
def notas_de_eventos(tokens: list[str], tempo: float, tonica: int, bateria: bool = False, inicio_s: float = 0.0) -> list:
    """Convierte eventos generados en notas [s, e, p, v] (en segundos, a tempo constante)."""
    seg_tick = 60.0 / tempo / TICKS
    notas = []
    compas = -1
    pos = 0
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "BAR":
            compas += 1
            pos = 0
        elif t.startswith("POS_"):
            pos = int(t[4:])
        elif t.startswith(("NOTA_", "DRUM_")) and i + 2 < len(tokens):
            d, v = tokens[i + 1], tokens[i + 2]
            if d.startswith("DUR_") and v.startswith("VEL_"):
                ini = inicio_s + (max(compas, 0) * PASOS + pos) * seg_tick
                dur = int(d[4:]) * seg_tick
                vel = vel_de_tok(int(v[4:]))
                if t.startswith("DRUM_"):
                    p = DRUM_CLASES[int(t[5:])][2]
                    dur = max(dur, 0.05)
                else:
                    p = int(t[5:]) + tonica
                notas.append([round(ini, 4), round(ini + dur, 4), int(p), int(vel)])
                i += 2
        i += 1
    return notas
