"""
synth/texto.py - Synth Preset Generator: instrucciones de texto -> parámetros.

Funciona sin internet: reconoce el tipo de sonido (inglés o español) y adjetivos, parte de una
plantilla de diseño sonoro para ese tipo y la modifica con cada adjetivo. Devuelve también la lista
de lo que entendió, para que se vea por qué salió ese preset.

  "Create a melodic future bass lead" · "Create a deep riddim bass" · "pad atmosférico future garage"
  "warm analog pluck" · "Reconstruct this synth sound" (-> usa el Sound Matcher)
"""
from __future__ import annotations

import re

from .motor import Parametros

PLANTILLAS = {
    "future bass lead": dict(forma=2.0, voces=7, detune=35, ancho_unison=0.9, cutoff=6000, resonancia=0.2,
                             env_filtro=12, decay_filtro=0.4, attack=0.01, decay=0.5, sustain=0.7, release=0.3,
                             lfo_hz=4, lfo_amp=0.0, reverb=0.25, delay=0.15, delay_t=0.375),
    "supersaw": dict(forma=2.0, voces=9, detune=50, ancho_unison=1.0, cutoff=9000, resonancia=0.1,
                     attack=0.01, decay=0.6, sustain=0.85, release=0.4, reverb=0.3),
    "riddim bass": dict(forma=2.6, voces=1, sub=0.6, cutoff=900, resonancia=0.6, env_filtro=6, decay_filtro=0.15,
                        attack=0.003, decay=0.3, sustain=0.9, release=0.08, lfo_hz=4, lfo_cutoff=20,
                        distorsion=0.6),
    "sub bass": dict(forma=0.0, voces=1, sub=0.0, cutoff=400, resonancia=0.0, attack=0.005, decay=0.3,
                     sustain=1.0, release=0.12),
    "bass": dict(forma=2.0, voces=1, sub=0.5, cutoff=1200, resonancia=0.25, env_filtro=18, decay_filtro=0.2,
                 attack=0.003, decay=0.35, sustain=0.7, release=0.1),
    "pluck": dict(forma=2.0, voces=3, detune=12, cutoff=1500, resonancia=0.3, env_filtro=36, decay_filtro=0.18,
                  attack=0.002, decay=0.35, sustain=0.0, release=0.25, reverb=0.25),
    "pad": dict(forma=2.0, voces=5, detune=25, ancho_unison=1.0, cutoff=2500, resonancia=0.15, env_filtro=6,
                decay_filtro=1.5, attack=0.8, decay=1.5, sustain=0.85, release=1.8, lfo_hz=0.3, lfo_cutoff=4,
                reverb=0.5, reverb_tam=0.8),
    "atmosphere": dict(forma=1.2, voces=5, detune=30, ancho_unison=1.0, ruido=0.15, cutoff=1800, resonancia=0.2,
                       attack=1.5, decay=2.0, sustain=0.8, release=3.0, lfo_hz=0.15, lfo_cutoff=10, reverb=0.7,
                       reverb_tam=0.95, delay=0.3, delay_t=0.5, delay_fb=0.5),
    "lead": dict(forma=2.4, voces=3, detune=15, cutoff=5000, resonancia=0.25, env_filtro=8, decay_filtro=0.3,
                 attack=0.005, decay=0.4, sustain=0.8, release=0.2, lfo_hz=5.5, lfo_pitch=12, delay=0.15),
    "arp": dict(forma=2.8, voces=1, cutoff=2200, resonancia=0.35, env_filtro=24, decay_filtro=0.12,
                attack=0.002, decay=0.18, sustain=0.1, release=0.12, delay=0.25, delay_t=0.1875),
    "chord": dict(forma=2.0, voces=5, detune=22, ancho_unison=0.9, cutoff=3500, resonancia=0.15, env_filtro=10,
                  decay_filtro=0.5, attack=0.01, decay=0.8, sustain=0.6, release=0.5, reverb=0.3),
    "fx": dict(forma=2.0, voces=3, detune=40, ruido=0.4, cutoff=600, resonancia=0.6, env_filtro=60,
               decay_filtro=2.5, attack=0.3, decay=2.0, sustain=0.5, release=1.5, reverb=0.6, delay=0.3),
}
ALIAS = [  # (expresión regular, plantilla) — el primer acierto manda
    (r"future\s*bass", "future bass lead"), (r"super\s*saw", "supersaw"), (r"riddim|wobble|dubstep", "riddim bass"),
    (r"sub[\s-]*bass|808", "sub bass"), (r"\bbass\b|\bbajo\b", "bass"), (r"pluck|pizz", "pluck"),
    (r"\bpads?\b|colch[oó]n", "pad"), (r"atmosph|atmosf|ambient|ambiente|texture|textura", "atmosphere"),
    (r"\blead\b|melod[ií]a principal|solista", "lead"), (r"arp", "arp"), (r"chord|acorde|stab", "chord"),
    (r"\bfx\b|riser|sweep|efecto|impact", "fx"),
]
ADJETIVOS = [  # (expresión, cambios, explicación)
    (r"warm|c[aá]lid", dict(cutoff=0.55, resonancia=-0.1, distorsion=+0.1), "cálido: filtro más cerrado"),
    (r"bright|brillante", dict(cutoff=1.8, env_filtro=+6), "brillante: filtro más abierto"),
    (r"dark|oscur", dict(cutoff=0.45), "oscuro: filtro cerrado"),
    (r"deep|profund", dict(sub=+0.4, cutoff=0.6), "profundo: más sub y menos agudos"),
    (r"analog|anal[oó]gic", dict(detune=+6, forma="saw", ruido=+0.03), "analógico: sierra algo desafinada"),
    (r"digital", dict(forma="square", detune=-10), "digital: onda cuadrada y afinada"),
    (r"wide|ancho|amplio|stereo|est[eé]reo", dict(ancho_unison=+0.4, ancho=+0.3, voces=+2), "ancho: más voces abiertas"),
    (r"aggressive|agresiv|distort|sucio|dirty", dict(distorsion=+0.4, resonancia=+0.2), "agresivo: distorsión"),
    (r"soft|suave", dict(attack=2.0, cutoff=0.7, distorsion=-0.3), "suave: ataque más lento"),
    (r"melodic|mel[oó]dic", dict(lfo_pitch=+6, delay=+0.1), "melódico: algo de vibrato y delay"),
    (r"garage", dict(reverb=+0.2, delay=+0.15, cutoff=0.8), "garage: espacio y delay"),
    (r"long|larg", dict(release=2.0, decay=1.6), "largo: más release"),
    (r"short|cort", dict(release=0.5, decay=0.5, sustain=-0.3), "corto: menos release"),
    (r"lush|exuberante|denso", dict(voces=+2, detune=+10, reverb=+0.2), "denso: más voces y reverb"),
    (r"vibrato", dict(lfo_pitch=+20, lfo_hz=5.5), "vibrato"),
    (r"atmospher|atmosf", dict(attack=2.0, release=1.5, reverb=+0.2), "atmosférico: ataque lento y más reverb"),
]
FORMAS = {"saw": 2.0, "square": 3.0, "sine": 0.0, "triangle": 1.0}
MULTIPLICATIVOS = {"cutoff", "attack", "release", "decay", "decay_filtro"}


def interpretar(texto: str) -> dict:
    """Devuelve {'reconstruir': bool, 'plantilla', 'parametros', 'entendido': [..]}."""
    t = texto.lower()
    if re.search(r"reconstru|recrea|match|igual a este|this (synth )?sound|este sonido", t):
        return {"reconstruir": True, "plantilla": None, "parametros": None,
                "entendido": ["reconstruir el sonido cargado con el Sound Matcher"]}
    plantilla = next((nombre for expr, nombre in ALIAS if re.search(expr, t)), "lead")
    d = Parametros().dict()
    d.update(PLANTILLAS[plantilla])
    entendido = [f"tipo: {plantilla}"]
    for expr, cambios, explica in ADJETIVOS:
        if not re.search(expr, t):
            continue
        for k, v in cambios.items():
            if k == "forma" and isinstance(v, str):
                d[k] = FORMAS[v]
            elif k in MULTIPLICATIVOS and not (k == "attack" and False):
                d[k] = d[k] * v if v > 0 else d[k]
            elif k == "voces":
                d[k] = int(min(9, max(1, d[k] + v)))
            elif k == "lfo_hz":
                d[k] = v
            else:
                d[k] = d[k] + v
        entendido.append(explica)
    p = Parametros.desde(d)
    p.resonancia = min(0.95, max(0.0, p.resonancia))
    for k in ("sub", "ruido", "distorsion", "reverb", "delay", "sustain", "ancho_unison"):
        setattr(p, k, float(min(1.0, max(0.0, getattr(p, k)))))
    p.detune = float(min(100, max(0, p.detune)))
    return {"reconstruir": False, "plantilla": plantilla, "parametros": p, "entendido": entendido}
