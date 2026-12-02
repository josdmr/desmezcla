"""
musica/generador.py - Motor de generación MIDI con contexto musical.

Flujo:
  1. PROGRESIÓN: el modelo de progresiones (aprendido de acordes reales) propone un acorde por compás con
     estructura de frase y cadencia final, en la tonalidad y escala pedidas.
  2. PARTES: cada instrumento se genera según su papel:
       melodía, lead, pluck, riff, contramelodía, bajo, acordes, batería -> el COMPOSITOR (transformer entrenado
         con música real) muestrea eventos con restricciones: gramática válida, acordes impuestos en cada compás,
         rango del instrumento, notas fuera de escala penalizadas (cromatismo regulable), tiempos siempre hacia
         delante y número exacto de compases;
       pad, arpegio, sub, 808 y baterías electrónicas sin datos (trap, house, techno, reggaetón) -> ARREGLISTA de
         reglas (conducción de voces mínima, patrones del género). Se indica qué motor hizo cada pista.
     Sin compositor entrenado, todas las partes usan el arreglista (y se dice).
  3. El evaluador (musica/evaluador.py) puntúa y corrige; la revisión con audio está en musica/revision.py.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np

from . import teoria as T
from . import tokens as K
from .pieza import TICKS, Pieza, Pista, rejilla_constante

# rango cómodo de cada instrumento (MIDI) y programa General MIDI orientativo
INSTRUMENTOS = {
    "melodia": {"rango": (60, 84), "programa": 80, "modelo": "melodia", "nombre": "Melodía"},
    "lead": {"rango": (62, 88), "programa": 81, "modelo": "melodia", "nombre": "Lead"},
    "pluck": {"rango": (60, 86), "programa": 84, "modelo": "melodia", "nombre": "Pluck"},
    "riff": {"rango": (52, 76), "programa": 30, "modelo": "melodia", "nombre": "Riff"},
    "contramelodia": {"rango": (55, 79), "programa": 73, "modelo": "contramelodia", "nombre": "Contramelodía"},
    "acordes": {"rango": (48, 76), "programa": 0, "modelo": "acordes", "nombre": "Acordes"},
    "pad": {"rango": (48, 79), "programa": 89, "modelo": None, "nombre": "Pad"},
    "arpegio": {"rango": (55, 86), "programa": 87, "modelo": None, "nombre": "Arpegio"},
    "bajo": {"rango": (28, 52), "programa": 38, "modelo": "bajo", "nombre": "Bajo"},
    "sub": {"rango": (24, 43), "programa": 38, "modelo": None, "nombre": "Sub Bass"},
    "808": {"rango": (24, 48), "programa": 38, "modelo": None, "nombre": "808"},
    "percusion": {"rango": (35, 59), "programa": 0, "modelo": "percusion", "nombre": "Batería"},
}
EMOCIONES = {   # mapeo explícito (no aprendido): modo/escala sugeridos, energía, registro y articulación
    "alegre": {"escala": "mayor", "energia": 0.65, "registro": 2, "legato": 0.5},
    "triste": {"escala": "menor", "energia": 0.3, "registro": 1, "legato": 0.85},
    "epica": {"escala": "menor", "energia": 0.85, "registro": 2, "legato": 0.6},
    "oscura": {"escala": "frigia", "energia": 0.55, "registro": 1, "legato": 0.6},
    "tranquila": {"escala": "mayor", "energia": 0.2, "registro": 1, "legato": 0.9},
    "energica": {"escala": "menor", "energia": 0.9, "registro": 2, "legato": 0.35},
    "romantica": {"escala": "mayor", "energia": 0.4, "registro": 2, "legato": 0.85},
    "misteriosa": {"escala": "dorica", "energia": 0.4, "registro": 1, "legato": 0.7},
    "neutra": {"escala": None, "energia": 0.5, "registro": 2, "legato": 0.6},
}
GENEROS_SIN_BATERIA_REAL = {"trap", "house", "techno", "edm", "reggaeton", "dnb", "dubstep", "lofi"}


@dataclass
class Peticion:
    genero: str = "pop"
    bpm: float = 110.0
    tonica: int = 0
    escala: str = "menor"
    compases: int = 8
    instrumentos: list = field(default_factory=lambda: ["melodia", "acordes", "bajo", "percusion"])
    intensidad: float = 0.6          # 0..1: densidad, velocity, batería
    complejidad: float = 0.5         # 0..1: ritmo (síncopa), variedad, cromatismo, temperatura
    emocion: str = "neutra"
    estilo: str = ""                 # texto libre (se guarda; "simple", "sincopado", "legato" afectan)
    cromatismo: float = 0.1          # 0 = solo notas de la escala; 1 = sin penalización
    progresion: list | None = None   # forzar acordes ("Am F C G" o grados) opcional
    semilla: int | None = None

    def dict(self):
        return asdict(self)


# ----------------------------------------------------------------------------- muestreo restringido
def _t(ids):
    import torch
    return torch.tensor([ids])


class Muestreador:
    """Gramática de eventos + restricciones musicales sobre las probabilidades del compositor."""

    def __init__(self, modelo, rol_modelo: str, pet: Peticion, acordes_compas: list, rango_abs, rng,
                 bateria: bool):
        self.m = modelo
        self.rol = rol_modelo
        self.pet = pet
        self.acs = acordes_compas            # por compás: (raiz_rel, calidad) respecto a la tónica
        self.rng = rng
        self.bat = bateria
        V = len(K.VOCAB)
        idx = lambda pref: np.array([i for i, t in enumerate(K.VOCAB) if t.startswith(pref)])
        self.I_POS, self.I_CH, self.I_NOTA = idx("POS_"), idx("CH_"), idx("NOTA_")
        self.I_DRUM, self.I_DUR, self.I_VEL = idx("DRUM_"), idx("DUR_"), idx("VEL_")
        self.BAR, self.EOS = K.ID["BAR"], K.ID["EOS"]
        self.V = V
        lo, hi = rango_abs
        esc = set(T.ESCALAS[pet.escala])
        self.pen_nota = np.zeros(V)
        for i in self.I_NOTA:
            p = int(K.VOCAB[i][5:])            # altura relativa a la tónica (tónica = C)
            if not (lo - pet.tonica <= p <= hi - pet.tonica):
                self.pen_nota[i] = -np.inf
            elif p % 12 not in esc:
                self.pen_nota[i] = -6.0 * (1 - pet.cromatismo)
        self.temp = 0.85 + 0.3 * pet.complejidad
        self.top_p = 0.9 + 0.06 * pet.complejidad

    def _ch_token(self, compas: int) -> int:
        r, cal = self.acs[min(compas, len(self.acs) - 1)]
        return K.ID[f"CH_{r % 12}_{K.CALIDAD_SIMPLE.get(cal, 'M')}"]

    def _elegir(self, logits: np.ndarray, permitidos: np.ndarray, extra: np.ndarray | None = None) -> int:
        z = np.full(self.V, -np.inf)
        z[permitidos] = logits[permitidos] / self.temp
        if extra is not None:
            z = z + extra
        z = z - np.max(z)
        p = np.exp(z)
        p /= p.sum()
        orden = np.argsort(-p)
        acum = np.cumsum(p[orden])
        corte = orden[: int(np.searchsorted(acum, self.top_p)) + 1]
        q = p[corte] / p[corte].sum()
        return int(corte[self.rng.choice(len(corte), p=q)])

    # límites (evitan que el modelo se "atasque" apilando notas): por posición y por compás
    MAX_POS = {"melodia": 2, "contramelodia": 2, "acordes": 6, "bajo": 2, "percusion": 4}
    MAX_COMPAS = {"melodia": 24, "contramelodia": 24, "acordes": 40, "bajo": 16, "percusion": 36}

    def _bonus_acorde(self, compas: int) -> np.ndarray:
        """En tiempo fuerte: empujón a las notas del acorde (y a la fundamental en el bajo)."""
        r, cal = self.acs[min(compas, len(self.acs) - 1)]
        tonos = set(T.acorde_pcs(r, cal))
        b = np.zeros(self.V)
        fuerza = {"melodia": 1.5, "contramelodia": 1.2, "acordes": 1.0, "bajo": 1.0}.get(self.rol, 0.0)
        for i in self.I_NOTA:
            pc = int(K.VOCAB[i][5:]) % 12
            if pc in tonos:
                b[i] = fuerza
                if self.rol == "bajo" and pc == r % 12:
                    b[i] += 2.0
        return b

    def generar(self, condiciones: list[str], compases: int, prefijo: list[int] | None = None) -> list[str]:
        cond = [K.ID["BOS"]] + [K.ID[c] for c in condiciones]
        seq = cond + [self.BAR]
        inicio_compas = [len(seq) - 1]          # índice del BAR de cada compás
        compas, pos, estado = 0, -1, "bar"
        acorde_actual, ch_compas = None, False
        en_pos, en_compas, alturas_pos = 0, 0, set()
        ctx_max = self.m.c.contexto
        p_rep = {"percusion": 0.8 - 0.3 * self.pet.complejidad}.get(self.rol, 0.65 - 0.4 * self.pet.complejidad)
        max_pos = self.MAX_POS.get(self.rol, 4)
        max_comp = self.MAX_COMPAS.get(self.rol, 32)
        bonus = {}
        logits, cache = self.m.paso(_t(seq))
        n_ventana = len(seq)
        pendientes: list[int] = []

        def alimentar(toks):
            nonlocal logits, cache, n_ventana
            if n_ventana + len(toks) >= ctx_max:          # ventana llena: se rehace con los últimos compases
                ventana = cond + self._recorte(seq[len(cond):], ctx_max - 160 - len(cond))
                logits, cache = self.m.paso(_t(ventana))
                n_ventana = len(ventana)
                return
            logits, cache = self.m.paso(_t(toks), cache)
            n_ventana += len(toks)

        def empezar_compas():
            """Nuevo compás: si lleva el mismo acorde que 4 compases antes, a veces se repite (frase A A')."""
            nonlocal compas, pos, estado, ch_compas, en_compas
            while compas >= 4 and compas < compases and self.acs[compas] == self.acs[compas - 4] \
                    and self.rng.random() < p_rep:
                a = inicio_compas[compas - 4] + 1
                b = inicio_compas[compas - 3]
                copia = seq[a:b]
                seq.extend(copia)
                if compas + 1 >= compases:
                    alimentar(copia)
                    return True                                 # era el último compás
                seq.append(self.BAR)
                alimentar(copia + [self.BAR])
                compas += 1
                inicio_compas.append(len(seq) - 1)
            pos, estado, ch_compas, en_compas = -1, "bar", False, 0
            return False

        pasos = 0
        while pasos < 6000:
            pasos += 1
            lg = logits[0].numpy().astype(np.float64)
            if estado in ("bar", "vel"):
                umbral = K.ID[f"POS_{pos}"] if pos >= 0 else -1
                perm = [self.I_POS[self.I_POS > umbral], [self.BAR]]
                notas_ok = estado == "vel" and en_pos < max_pos and en_compas < max_comp
                if notas_ok:
                    perm.append(self.I_DRUM if self.bat else self.I_NOTA)
                if en_compas >= max_comp or pos >= K.PASOS - 1:
                    perm = [[self.BAR]] + ([self.I_DRUM if self.bat else self.I_NOTA] if notas_ok else [])
                perm = np.concatenate(perm).astype(int)
                extra = None
                if not self.bat:
                    extra = self.pen_nota.copy()
                    for h in alturas_pos:
                        extra[K.ID[f"NOTA_{h}"]] = -np.inf
                else:
                    extra = np.zeros(self.V)
                    for h in alturas_pos:
                        extra[K.ID[f"DRUM_{h}"]] = -np.inf
                t = self._elegir(lg, perm, extra)
                tok = K.VOCAB[t]
                if tok == "BAR":
                    compas += 1
                    if compas >= compases:
                        break
                    seq.append(t)
                    inicio_compas.append(len(seq) - 1)
                    alimentar([t])
                    if empezar_compas():
                        break
                    continue
                if tok.startswith("POS_"):
                    pos = int(tok[4:])
                    nuevos = [t]
                    if not self.bat:
                        objetivo = self._ch_token(compas)
                        if not ch_compas or objetivo != acorde_actual:
                            nuevos.append(objetivo)
                            acorde_actual, ch_compas = objetivo, True
                    seq.extend(nuevos)
                    alimentar(nuevos)
                    en_pos, alturas_pos = 0, set()
                    estado = "pos"
                    continue
                seq.append(t)            # otra nota en la misma posición
                alimentar([t])
                self._anotar_altura(tok, alturas_pos)
                en_pos += 1
                en_compas += 1
                estado = "nota"
                continue
            if estado == "pos":
                perm = self.I_DRUM if self.bat else self.I_NOTA
                extra = None
                if not self.bat:
                    extra = self.pen_nota.copy()
                    if pos % TICKS == 0:
                        if compas not in bonus:
                            bonus[compas] = self._bonus_acorde(compas)
                        extra = extra + bonus[compas]
                t = self._elegir(lg, perm, extra)
                seq.append(t)
                alimentar([t])
                self._anotar_altura(K.VOCAB[t], alturas_pos)
                en_pos += 1
                en_compas += 1
                estado = "nota"
                continue
            if estado == "nota":
                t = self._elegir(lg, self.I_DUR)
                seq.append(t)
                alimentar([t])
                estado = "dur"
                continue
            if estado == "dur":
                t = self._elegir(lg, self.I_VEL)
                seq.append(t)
                alimentar([t])
                estado = "vel"
                continue
        return [K.VOCAB[i] for i in seq[len(cond):]]

    @staticmethod
    def _anotar_altura(tok: str, conjunto: set):
        if tok.startswith("NOTA_"):
            conjunto.add(int(tok[5:]))
        elif tok.startswith("DRUM_"):
            conjunto.add(int(tok[5:]))

    def _recorte(self, cuerpo: list[int], n: int) -> list[int]:
        """Últimos n eventos empezando en un BAR (el modelo siempre ve compases completos)."""
        parte = cuerpo[-n:]
        if self.BAR in parte:
            k = parte.index(self.BAR)
            parte = parte[k:]
        return parte


# ----------------------------------------------------------------------------- arreglista (reglas)
def voicing(raiz: int, cal: str, rango, prev: list | None = None) -> list[int]:
    """Acorde en posición cerrada dentro del rango, con el menor movimiento posible respecto al anterior."""
    pcs = T.acorde_pcs(raiz, cal)[:4]
    lo, hi = rango
    cands = []
    for base in range(lo, hi - 6):
        if base % 12 not in pcs:
            continue
        notas = sorted({base + ((pc - base) % 12) for pc in pcs})
        if notas[-1] <= hi:
            cands.append(notas)
    if not cands:
        return [lo + (raiz - lo) % 12]
    if not prev:
        centro = (lo + hi) / 2 - 4
        return min(cands, key=lambda c: abs(np.mean(c) - centro))
    return min(cands, key=lambda c: sum(min(abs(x - y) for y in prev) for x in c))


def _vel(pet: Peticion, base: int = 80, rng=None, acento: bool = False) -> int:
    v = base + int(30 * (pet.intensidad - 0.5)) + (12 if acento else 0)
    if rng is not None:
        v += int(rng.integers(-6, 7))
    return int(np.clip(v, 20, 127))


def arreglar(rol: str, pet: Peticion, acordes: list, rng) -> list:
    """Partes de reglas: pad, arpegio, sub, 808, acordes simples, bajo simple, melodía de tonos del acorde,
    baterías electrónicas. acordes: [(raiz_abs, cal)] por compás."""
    sp = 60.0 / pet.bpm
    rango = INSTRUMENTOS[rol]["rango"]
    notas = []
    prev = None
    leg = EMOCIONES.get(pet.emocion, EMOCIONES["neutra"])["legato"]
    for c, (r, cal) in enumerate(acordes):
        t0 = c * 4 * sp
        if rol in ("pad", "acordes"):
            v = voicing(r, cal, rango, prev)
            prev = v
            if rol == "pad" or pet.intensidad < 0.35:
                notas += [[t0, t0 + 4 * sp * 0.98, p, _vel(pet, 66, rng)] for p in v]
            else:
                golpes = [0, 1.5, 2.5] if pet.complejidad > 0.5 else [0, 2]
                for g in golpes:
                    dur = (1.5 if g == 0 and pet.complejidad > 0.5 else 2.0 if len(golpes) == 2 else 1.0) * sp * leg
                    notas += [[t0 + g * sp, t0 + g * sp + dur, p, _vel(pet, 72, rng, g == 0)] for p in v]
        elif rol == "arpegio":
            v = voicing(r, cal, (rango[0], rango[0] + 19), prev)
            prev = v
            figura = v + [v[0] + 12] + v[1:][::-1] if pet.complejidad > 0.5 else v + [v[0] + 12]
            paso = 0.25 if pet.intensidad > 0.55 else 0.5
            k = 0
            for i in range(int(4 / paso)):
                p = figura[k % len(figura)]
                notas.append([t0 + i * paso * sp, t0 + (i + 0.9) * paso * sp, p, _vel(pet, 70, rng, i % 4 == 0)])
                k += 1
        elif rol in ("sub", "808", "bajo"):
            raiz = rango[0] + (r - rango[0]) % 12
            if rol == "808":
                patron = [(0, 1.5), (1.5, 1.0), (3.0, 0.75)] if pet.complejidad > 0.4 else [(0, 2.5), (2.5, 1.5)]
                if pet.complejidad > 0.7:
                    patron += [(3.75, 0.25)]
            elif rol == "sub":
                patron = [(0, 4)] if pet.intensidad < 0.6 else [(0, 2), (2, 2)]
            else:
                patron = [(0, 1), (1.5, 0.5), (2, 1), (3.5, 0.5)] if pet.complejidad > 0.5 else [(0, 1.5), (2, 1.5)]
            for g, d in patron:
                p = raiz
                if rol == "bajo" and g in (1.5, 3.5):
                    p = raiz + 7 if raiz + 7 <= rango[1] else raiz
                notas.append([t0 + g * sp, t0 + (g + d * 0.95) * sp, p, _vel(pet, 96 if rol == "808" else 88, rng, g == 0)])
        elif rol in ("melodia", "lead", "pluck", "riff", "contramelodia"):
            tonos = sorted(p for p in range(rango[0], rango[1] + 1) if p % 12 in T.acorde_pcs(r, cal))
            escala = sorted(p for p in range(rango[0], rango[1] + 1) if (p - pet.tonica) % 12 in T.ESCALAS[pet.escala])
            ritmo = [0, 1, 1.5, 2, 3] if pet.complejidad > 0.5 else [0, 1, 2, 3]
            actual = notas[-1][2] if notas else tonos[len(tonos) // 2]
            for i, g in enumerate(ritmo):
                fuerte = g in (0, 2)
                pool = tonos if fuerte else escala
                cerca = sorted(pool, key=lambda p: abs(p - actual))[:3]
                actual = int(rng.choice(cerca))
                d = (ritmo[i + 1] if i + 1 < len(ritmo) else 4) - g
                notas.append([t0 + g * sp, t0 + (g + d * leg) * sp, actual, _vel(pet, 84, rng, fuerte)])
    if rol == "percusion":
        notas = bateria_reglas(pet, len(acordes), rng)
    return [[round(a, 4), round(b, 4), int(p), int(v)] for a, b, p, v in notas]


def bateria_reglas(pet: Peticion, compases: int, rng) -> list:
    sp = 60.0 / pet.bpm
    g = pet.genero
    n = []
    for c in range(compases):
        t0 = c * 4 * sp
        relleno = (c % 4 == 3) and pet.complejidad > 0.3
        if g in ("house", "techno", "edm"):
            bombo, caja, hh = [0, 1, 2, 3], [1, 3], [0.5, 1.5, 2.5, 3.5]
        elif g == "reggaeton":
            bombo, caja, hh = [0, 1, 2, 3], [0.75, 1.5, 2.75, 3.5], [x * 0.5 for x in range(8)]
        elif g == "trap":
            bombo, caja = [0, 2.5] + ([1.75] if pet.complejidad > 0.5 else []), [2]
            hh = [x * 0.25 for x in range(16)] if pet.intensidad > 0.5 else [x * 0.5 for x in range(8)]
        elif g == "dnb":
            bombo, caja, hh = [0, 2.5], [1, 3], [x * 0.5 for x in range(8)]
        else:
            bombo, caja, hh = [0, 2] + ([2.5] if pet.complejidad > 0.5 else []), [1, 3], [x * 0.5 for x in range(8)]
        for b in bombo:
            n.append([t0 + b * sp, t0 + b * sp + 0.1, 36, _vel(pet, 100, rng, b == 0)])
        for s in caja:
            n.append([t0 + s * sp, t0 + s * sp + 0.1, 38 if g != "trap" else 39, _vel(pet, 96, rng)])
        for h in hh:
            if relleno and h >= 3:
                continue
            n.append([t0 + h * sp, t0 + h * sp + 0.05, 42, _vel(pet, 70 if h % 1 else 82, rng)])
        if g == "trap" and pet.complejidad > 0.6 and c % 2 == 1:      # redoble de hi-hat (tresillos de semicorchea)
            for k in range(6):
                t = t0 + (3 + k / 6) * sp
                n.append([t, t + 0.04, 42, _vel(pet, 60 + 6 * k, rng)])
        if relleno:
            for k, p in enumerate([50, 48, 45, 43]):
                t = t0 + (3 + k * 0.25) * sp
                n.append([t, t + 0.1, p, _vel(pet, 90, rng)])
        if c % 8 == 0:
            n.append([t0, t0 + 0.5, 49, _vel(pet, 100, rng)])
    return n


# ----------------------------------------------------------------------------- generación completa
_COMPOSITOR = None


def compositor():
    """Compositor instalado (o None si todavía no hay ninguno entrenado)."""
    global _COMPOSITOR
    if _COMPOSITOR is None:
        from . import entrenamiento as E
        if not E.RUTA_MODELO.exists():
            return None
        _COMPOSITOR = E.cargar_app(E.RUTA_MODELO)
    return _COMPOSITOR


def recargar_compositor():
    global _COMPOSITOR
    _COMPOSITOR = None


def progresion(pet: Peticion, rng) -> list[tuple[int, str]]:
    """Acordes (raiz absoluta, calidad) por compás."""
    if pet.progresion:
        acs = []
        for x in (pet.progresion if isinstance(pet.progresion, list) else str(pet.progresion).split()):
            a = T.leer_acorde(x)
            if a:
                acs.append((a[0], a[1]))
        if acs:
            return [acs[i % len(acs)] for i in range(pet.compases)]
    from .armonia import Progresiones, de_token
    modo = T.MODO_BASE[pet.escala]
    pm = Progresiones.cargar()
    if pm is not None:
        esc_rel = set(T.ESCALAS[pet.escala])

        def en_escala(t):
            if pet.cromatismo >= 0.5:
                return True
            r, cal = de_token(t, 0)
            return set(T.acorde_pcs(r, cal)[:3]) <= esc_rel
        toks = pm.generar(modo, pet.compases, rng, temperatura=0.8 + 0.4 * pet.complejidad,
                          variedad=0.25 + 0.5 * pet.complejidad, permitido=en_escala)
        acs = [de_token(t, pet.tonica) for t in toks]
    else:   # sin modelo aprendido: progresiones de referencia
        base = [(0, "maj"), (9, "min"), (5, "maj"), (7, "maj")] if modo == "mayor" else [(0, "min"), (8, "maj"), (3, "maj"), (10, "maj")]
        acs = [((pet.tonica + g) % 12, c) for g, c in base]
        acs = [acs[i % 4] for i in range(pet.compases)]
    # ajustar a la escala pedida (p. ej. dórica, frigia): calidad coherente con las notas de la escala
    esc = T.escala_pcs(pet.tonica, pet.escala)
    out = []
    for r, cal in acs:
        if not set(T.acorde_pcs(r, cal)[:3]) <= esc:
            for alt in ("min", "maj", "dim", "sus4", "sus2"):
                if set(T.acorde_pcs(r, alt)) <= esc:
                    cal = alt
                    break
        out.append((r, cal))
    return out


def generar_parte(rol: str, pet: Peticion, acordes: list, rng, usar_modelo: bool = True) -> tuple[list, str]:
    info = INSTRUMENTOS[rol]
    m = compositor() if usar_modelo else None
    bateria_real = not (rol == "percusion" and pet.genero in GENEROS_SIN_BATERIA_REAL)
    if m is not None and info["modelo"] and bateria_real:
        rm = info["modelo"]
        energia = (pet.intensidad + EMOCIONES.get(pet.emocion, EMOCIONES["neutra"])["energia"]) / 2
        dens = int(np.clip(round(energia * 3 + (0.5 if rol in ("pluck", "riff") else 0)), 0, 3))
        sinc = int(np.clip(round(pet.complejidad * 2 + (0.5 if "sincop" in pet.estilo.lower() else 0)), 0, 2))
        reg = {"bajo": 0, "acordes": 1, "contramelodia": 2, "percusion": 2}.get(rm, 2 if rol != "lead" else 3)
        modo = T.MODO_BASE[pet.escala]
        cond = K.condiciones(rm, pet.genero, modo, dens, sinc, reg)
        rel = [((r - pet.tonica) % 12, cal) for r, cal in acordes]
        mu = Muestreador(m, rm, pet, rel, info["rango"], rng, rm == "percusion")
        ev = mu.generar(cond, pet.compases)
        notas = K.notas_de_eventos(ev, pet.bpm, pet.tonica, bateria=rm == "percusion")
        notas = postproceso(rol, notas, pet)
        if len(notas) >= max(2, pet.compases // 2):
            return notas, "compositor"
    return arreglar(rol, pet, acordes, rng), "arreglista"


def postproceso(rol: str, notas: list, pet: Peticion) -> list:
    sp = 60.0 / pet.bpm
    if rol == "pluck":            # notas cortas
        notas = [[s, min(e, s + 0.35 * sp), p, v] for s, e, p, v in notas]
    if rol == "riff":             # el primer compás se repite (identidad del riff)
        c1 = [n for n in notas if n[0] < 4 * sp]
        notas = [[s + k * 4 * sp, e + k * 4 * sp, p, v] for k in range(pet.compases) for s, e, p, v in c1] or notas
    lo, hi = INSTRUMENTOS[rol]["rango"]
    out = []
    for s, e, p, v in notas:
        while p < lo and rol != "percusion":
            p += 12
        while p > hi and rol != "percusion":
            p -= 12
        out.append([s, e, p, v])
    return out


def generar(pet: Peticion, progreso=None, usar_modelo: bool = True) -> tuple[Pieza, dict]:
    t0 = time.time()
    semilla = pet.semilla if pet.semilla is not None else int(time.time() * 1000) % 2 ** 31
    rng = np.random.default_rng(semilla)
    emo = EMOCIONES.get(pet.emocion)
    if emo and emo["escala"] and pet.escala in ("", None):
        pet.escala = emo["escala"]
    acordes = progresion(pet, rng)
    pistas, motores = [], {}
    for k, rol in enumerate(pet.instrumentos):
        if progreso:
            progreso(k / len(pet.instrumentos), f"Generando {INSTRUMENTOS[rol]['nombre']}…")
        notas, motor = generar_parte(rol, pet, acordes, rng, usar_modelo)
        info = INSTRUMENTOS[rol]
        pistas.append(Pista(info["nombre"], sorted(notas), info["programa"], rol == "percusion", rol))
        motores[info["nombre"]] = motor
    pz = Pieza(pistas, rejilla_constante(pet.bpm, pet.compases * 4 + 1), 4, 0, "Generado", "generador")
    pz.anotaciones["acordes"] = [[round(c * 4 * 60 / pet.bpm, 4), round((c + 1) * 4 * 60 / pet.bpm, 4), r, cal]
                                 for c, (r, cal) in enumerate(acordes)]
    pz.anotaciones["tonalidad"] = {"tonica": pet.tonica, "modo": T.MODO_BASE[pet.escala]}
    info = {"peticion": pet.dict(), "semilla": semilla, "motores": motores, "segundos": round(time.time() - t0, 2),
            "progresion": [T.nombre_acorde(r, c) for r, c in acordes],
            "grados": [T.romano(r, c, pet.tonica) for r, c in acordes]}
    return pz, info


# ----------------------------------------------------------------------------- variaciones
def variar(pz: Pieza, indice_pista: int, grado: float = 0.3, semilla: int | None = None) -> Pieza:
    """Variación que conserva la identidad: mismo ritmo de base y mismo contorno; cambia algunas notas por
    vecinas de la escala o del acorde, desplaza algún ataque media corchea y añade notas de paso en saltos."""
    import copy
    rng = np.random.default_rng(semilla)
    nueva = copy.deepcopy(pz)
    p = nueva.pistas[indice_pista]
    if p.bateria:
        # batería: se mueven/añaden golpes débiles (ghost notes) y se conservan bombo y caja en tiempos fuertes
        sp = 60 / nueva.tempo
        extra = []
        for s, e, alt, v in p.notas:
            if alt in (42, 44) and rng.random() < grado * 0.5:
                extra.append([s + sp / 4, e + sp / 4, alt, max(20, v - 25)])
        p.notas = sorted(p.notas + extra)
        return nueva
    ton = nueva.anotaciones.get("tonalidad") or {"tonica": 0, "modo": "mayor"}
    esc = sorted(T.ESCALAS["mayor" if ton["modo"] == "mayor" else "menor"])
    acs = nueva.anotaciones.get("acordes") or []
    sp = 60 / nueva.tempo
    ns = sorted(p.notas)
    out = []
    for i, (s, e, alt, v) in enumerate(ns):
        ac = next((a for a in acs if a[0] <= s < a[1]), None)
        fuerte = abs((s / sp) % 1) < 0.02
        if rng.random() < grado and i not in (0, len(ns) - 1):
            # vecino en la escala (o tono del acorde en tiempo fuerte) en la misma dirección del contorno
            direccion = np.sign(ns[i + 1][2] - alt) if i + 1 < len(ns) else 0
            cands = [q for q in range(alt - 4, alt + 5) if q != alt and (q - ton["tonica"]) % 12 in esc]
            if fuerte and ac:
                cands = [q for q in cands if q % 12 in T.acorde_pcs(ac[2], ac[3])] or cands
            if direccion:
                cands = [q for q in cands if np.sign(q - alt) != -direccion] or cands
            if cands:
                alt = int(rng.choice(cands))
        if not fuerte and rng.random() < grado * 0.3:
            s2 = s + sp / 4
            if i + 1 >= len(ns) or s2 < ns[i + 1][0] - 0.02:
                e += s2 - s
                s = s2
        out.append([round(s, 4), round(e, 4), int(alt), int(v)])
        # nota de paso en saltos de tercera
        if i + 1 < len(ns) and rng.random() < grado * 0.4:
            sig = ns[i + 1]
            if abs(sig[2] - alt) in (3, 4) and sig[0] - e > -0.001 and sig[0] - s > sp * 0.5:
                medio = [q for q in range(min(alt, sig[2]) + 1, max(alt, sig[2])) if (q - ton["tonica"]) % 12 in esc]
                if medio:
                    m0 = s + (sig[0] - s) / 2
                    out[-1][1] = round(m0, 4)
                    out.append([round(m0, 4), round(sig[0] - 0.01, 4), int(medio[0]), int(max(20, v - 10))])
    p.notas = out
    nueva.nombre = f"{pz.nombre} (variación)"
    return nueva
