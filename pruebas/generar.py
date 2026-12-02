#!/usr/bin/env python3
"""
Genera un banco de pruebas: canciones con instrumentos reales (soundfont GM) y su
partitura exacta, para medir qué tan bien transcribe Desmezcla.

  python pruebas/generar.py carpeta_destino --n 12 --soundfont /usr/share/sounds/sf2/FluidR3_GM.sf2

Por cada canción crea:
  mezcla.wav, verdad.json (notas reales por categoría), verdad.mid, stems_reales/*.wav
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

SR = 44100
PROGRESIONES = [
    [0, 5, 3, 4], [0, 4, 5, 3], [5, 3, 0, 4], [0, 3, 4, 4], [1, 4, 0, 0],
    [0, 5, 1, 4], [0, 3, 0, 4], [5, 4, 3, 4],
]
MAYOR = [0, 2, 4, 5, 7, 9, 11]
MENOR = [0, 2, 3, 5, 7, 8, 10]

# (categoría del stem, programas GM posibles)
INSTRUMENTOS = {
    "bass": [33, 34, 32, 38],
    "piano": [0, 1, 4],
    "guitar": [25, 27, 24, 26],
    "vocals": [53, 52, 54],
    "lead": [73, 80, 65, 56, 71],
    "pad": [48, 49, 89, 50],
}
CATEGORIA = {"bass": "bass", "piano": "piano", "guitar": "guitar", "vocals": "vocals",
             "lead": "other", "pad": "other", "drums": "drums"}


def acorde(escala, tonica, grado, octava=4):
    notas = []
    for k in (0, 2, 4):
        g = grado + k
        notas.append(tonica + 12 * (octava + 1) + escala[g % 7] + 12 * (g // 7))
    return notas


def humanizar(t, rng, jit=0.008):
    return max(0.0, t + rng.normal(0, jit))


def cancion(semilla: int):
    rng = np.random.default_rng(semilla)
    random.seed(semilla)
    tempo = float(rng.integers(78, 140))
    beat = 60 / tempo
    compases = 10
    modo = random.choice(["mayor", "menor"])
    escala = MAYOR if modo == "mayor" else MENOR
    tonica = int(rng.integers(0, 12))
    prog = random.choice(PROGRESIONES)
    # qué instrumentos suenan (bajo y batería casi siempre)
    usar = {"bass", "drums"}
    usar |= set(random.sample(["piano", "guitar", "vocals", "lead", "pad"], k=int(rng.integers(2, 5))))
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    insts = {}
    for k in usar:
        if k == "drums":
            insts[k] = pretty_midi.Instrument(0, is_drum=True, name="drums")
        else:
            insts[k] = pretty_midi.Instrument(int(random.choice(INSTRUMENTOS[k])), name=k)

    estilo_bajo = random.choice(["corcheas", "negras", "raiz_quinta", "sincopa"])
    estilo_piano = random.choice(["bloque", "arpegio", "ritmo"])
    estilo_gtr = random.choice(["arpegio", "rasgueo"])
    melodia_prev = tonica + 60 + escala[0]

    def nota(k, p, s, e, v):
        insts[k].notes.append(pretty_midi.Note(int(np.clip(v, 20, 127)), int(p), float(s), float(e)))

    for c in range(compases):
        t0 = c * 4 * beat
        grado = prog[c % len(prog)]
        ac = acorde(escala, tonica, grado, 3)
        raiz = ac[0] - 12 if ac[0] - 12 >= 28 else ac[0]
        if "bass" in usar:
            if estilo_bajo == "corcheas":
                pasos = [(i * beat / 2, raiz) for i in range(8)]
            elif estilo_bajo == "negras":
                pasos = [(i * beat, raiz) for i in range(4)]
            elif estilo_bajo == "raiz_quinta":
                pasos = [(0, raiz), (beat, raiz + 7), (2 * beat, raiz + 12), (3 * beat, raiz + 7)]
            else:
                pasos = [(0, raiz), (1.5 * beat, raiz), (2.5 * beat, raiz + 7), (3 * beat, raiz)]
            for i, (o, p) in enumerate(pasos):
                fin = pasos[i + 1][0] if i + 1 < len(pasos) else 4 * beat
                s = humanizar(t0 + o, rng)
                nota("bass", p, s, t0 + fin - 0.03 * beat * 4, rng.normal(95, 10))
        if "piano" in usar:
            voz = sorted(ac + [ac[0] + 12])
            if estilo_piano == "bloque":
                for o in (0, 2 * beat):
                    s = humanizar(t0 + o, rng, 0.004)
                    for p in voz:
                        nota("piano", p, s + rng.normal(0, 0.003), t0 + o + 1.9 * beat, rng.normal(75, 8))
            elif estilo_piano == "arpegio":
                for i in range(8):
                    s = humanizar(t0 + i * beat / 2, rng, 0.005)
                    nota("piano", voz[i % 4], s, s + beat * 0.9, rng.normal(72, 10))
            else:
                for o in (0, 1.5 * beat, 2 * beat, 3.5 * beat):
                    s = humanizar(t0 + o, rng, 0.005)
                    for p in voz[1:]:
                        nota("piano", p, s, s + beat * 0.45, rng.normal(78, 8))
        if "guitar" in usar:
            voz = sorted([ac[0] - 12 + 12, ac[1] + 12 - 12, ac[2], ac[0] + 12])
            if estilo_gtr == "arpegio":
                patron = [0, 2, 1, 3, 2, 1, 3, 2]
                for i in range(8):
                    s = humanizar(t0 + i * beat / 2, rng, 0.006)
                    nota("guitar", voz[patron[i]] + 12, s, s + beat * 0.8, rng.normal(80, 8))
            else:
                for o in (0, beat, 1.5 * beat, 2.5 * beat, 3 * beat):
                    s = humanizar(t0 + o, rng, 0.006)
                    for j, p in enumerate(voz):
                        nota("guitar", p + 12, s + j * 0.012, s + beat * 0.45, rng.normal(76, 8))
        if "pad" in usar:
            for p in ac:
                nota("pad", p + 12, t0 + 0.01, t0 + 4 * beat - 0.02, rng.normal(60, 5))
        for k in ("vocals", "lead"):
            if k not in usar or (k == "lead" and "vocals" in usar and c % 2 == 0):
                continue
            ritmo = random.choice([[1, 1, 1, 1], [1.5, 0.5, 1, 1], [2, 1, 1], [1, 0.5, 0.5, 2], [0.5, 0.5, 1, 2]])
            o = 0.0
            base = 60 if k == "vocals" else 72
            for d in ritmo:
                tonos_ac = [x % 12 for x in ac]
                cand = [base - 12 + tonica + e + 12 * oc for oc in range(3) for e in escala]
                cand = [x for x in cand if base - 3 <= x <= base + 12 and abs(x - melodia_prev) <= 7]
                fuertes = [x for x in cand if x % 12 in tonos_ac]
                p = random.choice(fuertes if (o % 1 == 0 and fuertes) else cand or [melodia_prev])
                melodia_prev = p
                if rng.random() < 0.12:  # silencio
                    o += d
                    continue
                s = humanizar(t0 + o * beat, rng, 0.01)
                nota(k, p, s, t0 + (o + d) * beat - 0.04, rng.normal(88, 8))
                o += d
        if "drums" in usar:
            patron_bombo = random.choice([[0, 2], [0, 1.5, 2], [0, 2.5], [0, 1, 2, 3]]) if c % 4 == 0 else patron_bombo
            for o in patron_bombo:
                nota("drums", 36, humanizar(t0 + o * beat, rng, 0.004), t0 + o * beat + 0.1, rng.normal(105, 8))
            for o in (1, 3):
                nota("drums", 38, humanizar(t0 + o * beat, rng, 0.004), t0 + o * beat + 0.1, rng.normal(100, 8))
            for i in range(8):
                p = 46 if (i == 7 and c % 2 == 1) else 42
                nota("drums", p, humanizar(t0 + i * beat / 2, rng, 0.004), t0 + i * beat / 2 + 0.05, rng.normal(70, 12))
            if c % 4 == 0:
                nota("drums", 49, t0 + 0.002, t0 + 0.5, 100)
    for k, ins in insts.items():
        pm.instruments.append(ins)
    meta = {"semilla": semilla, "tempo": tempo, "tonalidad": f"{tonica} {modo}", "instrumentos":
            {k: (v.program if not v.is_drum else "kit") for k, v in insts.items()}}
    return pm, meta


def renderizar(pm: pretty_midi.PrettyMIDI, sf2: str, destino: Path):
    tmp = destino.with_suffix(".mid")
    pm.write(str(tmp))
    subprocess.run(["fluidsynth", "-ni", "-g", "0.6", "-r", str(SR), "-F", str(destino), sf2, str(tmp)],
                   check=True, capture_output=True)
    tmp.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("destino", type=Path)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--inicio", type=int, default=0)
    ap.add_argument("--soundfont", default="/usr/share/sounds/sf2/FluidR3_GM.sf2")
    a = ap.parse_args()
    for i in range(a.inicio, a.inicio + a.n):
        d = a.destino / f"cancion_{i:02d}"
        (d / "stems_reales").mkdir(parents=True, exist_ok=True)
        pm, meta = cancion(1000 + i)
        pm.write(str(d / "verdad.mid"))
        verdad = {}
        pistas = []
        for ins in pm.instruments:
            cat = CATEGORIA[ins.name]
            verdad.setdefault(cat, []).extend([[n.start, n.end, n.pitch] for n in ins.notes])
            solo = pretty_midi.PrettyMIDI(initial_tempo=meta["tempo"])
            solo.instruments.append(ins)
            ruta = d / "stems_reales" / f"{ins.name}.wav"
            renderizar(solo, a.soundfont, ruta)
            pistas.append(ruta)
        señales = [sf.read(str(p))[0] for p in pistas]
        largo = max(len(x) for x in señales)
        mezcla = sum(np.pad(x, ((0, largo - len(x)), (0, 0))) for x in señales)
        mezcla = mezcla / (np.abs(mezcla).max() + 1e-9) * 0.9
        sf.write(str(d / "mezcla.wav"), mezcla, SR)
        meta["verdad"] = verdad
        (d / "verdad.json").write_text(json.dumps(meta))
        print(d.name, meta["tempo"], meta["tonalidad"], meta["instrumentos"])


if __name__ == "__main__":
    main()
