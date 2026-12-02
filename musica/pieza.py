"""
musica/pieza.py - Representación común de una pieza (de un MIDI, de una transcripción o generada).

Una Pieza guarda las notas en SEGUNDOS (como el resto de la app: [inicio, fin, altura, velocity]) y su rejilla
de PULSOS (instantes de cada pulso y cuáles empiezan compás). Con la rejilla se pasa a tiempo musical
(pulsos, compases, posiciones de semicorchea/tresillo) sin suponer tempo constante.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TICKS = 12          # divisiones por pulso: semicorcheas (3) y tresillos de corchea (4) caen exactos

ROLES = ["melodia", "lead", "contramelodia", "acordes", "pad", "arpegio", "pluck", "bajo", "sub", "808", "percusion"]


@dataclass
class Pista:
    nombre: str
    notas: list                     # [[s, e, p, v], ...] ordenadas por inicio
    programa: int = 0
    bateria: bool = False
    rol: str = ""

    def dict(self) -> dict:
        return {"nombre": self.nombre, "notas": self.notas, "programa": self.programa, "bateria": self.bateria,
                "rol": self.rol}


@dataclass
class Pieza:
    pistas: list
    pulsos: np.ndarray               # instante (s) de cada pulso
    numerador: int = 4               # pulsos por compás
    primer_compas: int = 0           # índice del pulso donde empieza el primer compás completo
    nombre: str = ""
    origen: str = ""
    anotaciones: dict = field(default_factory=dict)   # acordes/tonalidad "verdaderos" si el dataset los trae

    # ------------------------------------------------------------------ tiempo
    @property
    def tempo(self) -> float:
        d = np.diff(self.pulsos)
        return float(60 / np.median(d)) if len(d) else 120.0

    def a_pulsos(self, t):
        """Segundos -> pulsos (float), extrapolando con el tempo de los extremos."""
        b = self.pulsos
        t = np.asarray(t, float)
        idx = np.arange(len(b), dtype=float)
        out = np.interp(t, b, idx)
        d0, d1 = (b[1] - b[0]), (b[-1] - b[-2])
        out = np.where(t < b[0], (t - b[0]) / d0, out)
        return np.where(t > b[-1], len(b) - 1 + (t - b[-1]) / d1, out)

    def a_segundos(self, pulso):
        b = self.pulsos
        p = np.asarray(pulso, float)
        idx = np.arange(len(b), dtype=float)
        out = np.interp(p, idx, b)
        d0, d1 = (b[1] - b[0]), (b[-1] - b[-2])
        out = np.where(p < 0, b[0] + p * d0, out)
        return np.where(p > len(b) - 1, b[-1] + (p - len(b) + 1) * d1, out)

    def n_compases(self) -> int:
        return int(max(0, len(self.pulsos) - self.primer_compas) // self.numerador)

    def compas_de(self, pulso: float) -> int:
        return int(np.floor((pulso - self.primer_compas) / self.numerador))

    def notas(self, incluir_bateria: bool = False):
        for i, p in enumerate(self.pistas):
            if p.bateria and not incluir_bateria:
                continue
            for n in p.notas:
                yield i, n

    def dict(self) -> dict:
        return {"nombre": self.nombre, "origen": self.origen, "numerador": self.numerador, "tempo": round(self.tempo, 3),
                "primer_compas": self.primer_compas, "pulsos": [round(float(x), 6) for x in self.pulsos],
                "pistas": [p.dict() for p in self.pistas], "anotaciones": self.anotaciones}

    @staticmethod
    def desde_dict(d: dict) -> "Pieza":
        return Pieza([Pista(**p) for p in d["pistas"]], np.array(d["pulsos"]), d.get("numerador", 4),
                     d.get("primer_compas", 0), d.get("nombre", ""), d.get("origen", ""), d.get("anotaciones", {}))


def rejilla_constante(tempo: float, n_pulsos: int, inicio: float = 0.0) -> np.ndarray:
    return inicio + np.arange(n_pulsos + 1) * 60.0 / tempo


# ----------------------------------------------------------------------------- roles
_PALABRAS = [("percusion", r"drum|bater|perc|kit|kick|snare|hat"), ("808", r"808"), ("sub", r"\bsub"),
             ("bajo", r"bass|bajo"), ("pad", r"pad|string|cuerda|choir|coro"), ("arpegio", r"arp"),
             ("pluck", r"pluck"), ("lead", r"lead|synth lead"), ("melodia", r"melod|vocal|voz|voice|sing"),
             ("contramelodia", r"bridge|counter|contra|second"), ("acordes", r"chord|acorde|piano|keys|guitar|guitarra|organ")]


def rol_de(nombre: str, notas: list, programa: int = 0, bateria: bool = False) -> str:
    """Papel musical aproximado de una pista (por nombre, programa GM y comportamiento de sus notas)."""
    if bateria:
        return "percusion"
    n = nombre.lower()
    for rol, patron in _PALABRAS:
        if re.search(patron, n):
            if rol == "acordes" and notas and _polifonia(notas) < 1.3:
                break    # un "piano" que toca una sola línea
            return rol
    if not notas:
        return "acordes"
    alt = np.array([x[2] for x in notas])
    pol = _polifonia(notas)
    if 32 <= programa <= 39 or np.median(alt) < 48:
        return "bajo"
    if 88 <= programa <= 95:
        return "pad"
    if pol >= 2.2:
        return "acordes"
    return "melodia" if np.median(alt) >= 60 else "contramelodia"


def _polifonia(notas) -> float:
    """Media de notas sonando a la vez en los instantes en que suena algo."""
    if not notas:
        return 0.0
    ev = sorted([(n[0], 1) for n in notas] + [(n[1], -1) for n in notas])
    act, total, t0, ocup = 0, 0.0, ev[0][0], 0.0
    for t, d in ev:
        if act > 0:
            total += act * (t - t0)
            ocup += t - t0
        act += d
        t0 = t
    return total / ocup if ocup > 0 else 1.0


# ----------------------------------------------------------------------------- lectura
def cargar_midi(ruta: Path, nombre: str | None = None) -> Pieza:
    """MIDI cualquiera (Format 0/1, con cambios de tempo y compás) -> Pieza."""
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(str(ruta))
    pulsos = pm.get_beats()
    fin = pm.get_end_time()
    if len(pulsos) < 2:
        pulsos = rejilla_constante(120.0, int(fin * 2) + 2)
    # completar la rejilla hasta el final de la última nota
    while pulsos[-1] < fin:
        pulsos = np.append(pulsos, pulsos[-1] + (pulsos[-1] - pulsos[-2]))
    num = pm.time_signature_changes[0].numerator if pm.time_signature_changes else 4
    den = pm.time_signature_changes[0].denominator if pm.time_signature_changes else 4
    if den == 8 and num % 3 == 0 and num >= 6:      # 6/8, 12/8: pulso = negra con puntillo
        pulsos = pulsos[::3]
        num //= 3
    downs = pm.get_downbeats()
    primer = int(np.argmin(np.abs(pulsos - downs[0]))) if len(downs) else 0
    pistas = []
    for k, ins in enumerate(pm.instruments):
        ns = sorted([[round(n.start, 4), round(n.end, 4), int(n.pitch), int(n.velocity)] for n in ins.notes
                     if n.end > n.start])
        if not ns:
            continue
        nom = ins.name.strip() or (f"Batería {k + 1}" if ins.is_drum else f"Pista {k + 1}")
        pistas.append(Pista(nom, ns, int(ins.program), bool(ins.is_drum),
                            rol_de(nom, ns, int(ins.program), bool(ins.is_drum))))
    return Pieza(pistas, np.asarray(pulsos, float), int(num), primer, nombre or Path(ruta).stem, str(ruta))


def cargar_pop909(carpeta: Path) -> Pieza:
    """Una canción de POP909 con su rejilla de pulsos, acordes y tonalidad anotados (MIT, Wang et al. 2020)."""
    carpeta = Path(carpeta)
    pz = cargar_midi(carpeta / f"{carpeta.name}.mid")
    filas = [l.split() for l in (carpeta / "beat_midi.txt").read_text().splitlines() if l.strip()]
    pulsos = np.array([float(f[0]) for f in filas])
    downs4 = [i for i, f in enumerate(filas) if len(f) > 2 and float(f[2]) == 1.0]
    downs2 = [i for i, f in enumerate(filas) if float(f[1]) == 1.0]
    # compás: 4/4 si los inicios de compás de 4 son regulares; si no, 2/4 o 3/4 (raro en POP909)
    num = 4
    if downs4 and np.median(np.diff(downs4)) == 4:
        primer = downs4[0]
    elif downs2 and np.median(np.diff(downs2)) == 2:
        num, primer = 2, downs2[0]
    else:
        primer = 0
    fin = max(n[1] for p in pz.pistas for n in p.notas)
    while pulsos[-1] < fin:
        pulsos = np.append(pulsos, pulsos[-1] + (pulsos[-1] - pulsos[-2]))
    pz.pulsos, pz.numerador, pz.primer_compas = pulsos, num, primer
    roles = {"MELODY": "melodia", "BRIDGE": "contramelodia", "PIANO": "acordes"}
    for p in pz.pistas:
        p.rol = roles.get(p.nombre.upper(), p.rol)
    acordes = []
    for l in (carpeta / "chord_midi.txt").read_text().splitlines():
        f = l.split()
        if len(f) >= 3:
            from .teoria import leer_acorde
            a = leer_acorde(f[2])
            if a:
                acordes.append([float(f[0]), float(f[1]), a[0], a[1]])
    pz.anotaciones["acordes"] = acordes
    k = carpeta / "key_audio.txt"
    if k.exists():
        f = k.read_text().split()
        if len(f) >= 3:
            from .teoria import clase
            raiz, _, modo = f[2].partition(":")
            pz.anotaciones["tonalidad"] = {"tonica": clase(raiz), "modo": "menor" if modo.startswith("min") else "mayor"}
    pz.origen = f"POP909/{carpeta.name}"
    return pz


def guardar_midi(pz: Pieza, ruta: Path, tonalidad: dict | None = None) -> Path:
    """Escribe el MIDI con el exportador de la app (tempo = mediana de la rejilla; la rejilla de una pieza
    generada es constante, así que tiempos y duraciones se conservan exactos)."""
    import exportar
    pistas = [{"nombre": p.nombre, "notas": p.notas, "programa": p.programa, "bateria": p.bateria} for p in pz.pistas]
    return exportar.escribir(pistas, pz.tempo, ruta, formato=1, compas=(pz.numerador, 4), tonalidad=tonalidad,
                             nombre=pz.nombre or "AI MIDI Studio")


def cargar_json(ruta: Path) -> Pieza:
    return Pieza.desde_dict(json.loads(Path(ruta).read_text()))
