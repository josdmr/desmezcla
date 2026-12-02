#!/usr/bin/env python3
"""
3.16 · Experimentos controlados A–G (reescritos de la fase de polifonía 3.15), con los DOS transcriptores:
Basic Pitch de producción y el transcriptor propio actual. Acordes renderizados con FluidSynth (sin reverb ni chorus).

  A  dos notas a 3.ª/5.ª/8.ª/12.ª/15.ª: ¿aparece la de arriba?      E  nota nueva sobre un acorde sostenido
  B  capa de octava en el mismo timbre (sierra, pad, piano)          F  grave + aguda a 3 octavas frente a juntas
  C  acordes de 2 a 6 notas                                          G  triadas en 8 timbres
  D  una nota del acorde más suave (−0/−20/−40/−60 de velocity)

  python experimentos_AG.py --soundfont GU.sf2 --salida /ruta/exp [--ensayos 40]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pretty_midi

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(Path(__file__).resolve().parent))
PASO, DUR = 1.6, 1.0


def render(eventos, programa, nombre, sf2, out: Path):
    pm = pretty_midi.PrettyMIDI(); ins = pretty_midi.Instrument(program=programa)
    for s, e, p, v in eventos:
        ins.notes.append(pretty_midi.Note(velocity=int(v), pitch=int(p), start=s, end=e))
    pm.instruments.append(ins)
    mid, wav = out / f"{nombre}.mid", out / f"{nombre}.wav"
    pm.write(str(mid))
    subprocess.run(["fluidsynth", "-ni", "-g", "0.6", "-R", "0", "-C", "0", "-r", "22050", "-F", str(wav), sf2, str(mid)],
                   check=True, capture_output=True)
    return wav


def transcribir(wav, cat, modelo):
    import ia_a_midi
    if modelo == "bp":
        return [(n.inicio, n.tono) for n in ia_a_midi.transcribir_melodico(wav, cat, 1.0)]
    from linea_base import propio
    return [(n.inicio, n.tono) for n in propio(wav, cat)[0]]


def medir(eventos, notas):
    E = list(notas); usado = set(); ok = []
    for s, _, p, _ in eventos:
        c = [k for k, (t, q) in enumerate(E) if k not in usado and abs(t - s) <= 0.05 and q == p]
        if c:
            usado.add(c[0])
        ok.append(bool(c))
    return np.array(ok), len(E) - len(usado)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soundfont", required=True); ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--ensayos", type=int, default=40); ap.add_argument("--semilla", type=int, default=7)
    a = ap.parse_args(); a.salida.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.semilla)
    raiz = lambda lo=48, hi=67: int(rng.integers(lo, hi))
    pruebas = {}
    def def_(nombre, gen, programa=0, cat="piano"):
        evs, obj = [], []
        for i in range(a.ensayos):
            e, o = gen(1.0 + i * PASO)
            if o is not None:
                obj.append(len(evs) + o)
            evs += e
        pruebas[nombre] = (evs, obj, programa, cat)
    for d in (4, 7, 12, 19, 24):
        def_(f"A_intervalo_{d}", lambda t, d=d: ([(t, t + DUR, (r := raiz()), 90), (t, t + DUR, r + d, 90)], 1))
    def_("A_nota_sola", lambda t: ([(t, t + DUR, raiz(), 90)], 0))
    for prog, nom in ((81, "sierra"), (89, "pad"), (0, "piano")):
        def_(f"B_capa_octava_{nom}", lambda t: ([(t, t + DUR, (r := raiz()), 90), (t, t + DUR, r + 12, 70)], 1), prog, "other")
        def_(f"B_sin_capa_{nom}", lambda t: ([(t, t + DUR, raiz(), 90)], 0), prog, "other")
    formas = {2: [(0, 7), (0, 4)], 3: [(0, 4, 7), (0, 3, 7), (0, 7, 16)], 4: [(0, 4, 7, 11), (0, 3, 7, 10), (0, 7, 10, 16)],
              5: [(0, 4, 7, 11, 14), (0, 3, 7, 10, 14)], 6: [(0, 4, 7, 11, 14, 21), (0, 7, 10, 15, 19, 24)]}
    for k, fs in formas.items():
        def_(f"C_acorde_{k}", lambda t, fs=fs: ([(t, t + DUR, (r := raiz(45, 60)) + x, 85) for x in fs[rng.integers(len(fs))]], None))
    for dv in (0, 20, 40, 60):
        def_(f"D_suave_{dv}", lambda t, dv=dv: ([(t, t + DUR, (r := raiz()), 100), (t, t + DUR, r + 4, 100 - dv), (t, t + DUR, r + 7, 100)], 1))
    def_("E_simultanea", lambda t: ([(t, t + DUR, (r := raiz()), 85), (t, t + DUR, r + 7, 85), (t, t + DUR, r + 4, 85)], 2))
    def_("E_sobre_sostenida", lambda t: ([(t, t + DUR, (r := raiz()), 85), (t, t + DUR, r + 7, 85), (t + 0.5, t + DUR, r + 4, 85)], 2))
    def_("F_grave_aguda_36", lambda t: ([(t, t + DUR, (r := raiz(36, 45)), 90), (t, t + DUR, r + 36 + int(rng.integers(0, 6)), 90)], 1))
    def_("F_juntas_3_5", lambda t: ([(t, t + DUR, (r := raiz(36, 45)), 90), (t, t + DUR, r + int(rng.integers(3, 6)), 90)], 1))
    for prog, nom in ((0, "piano"), (4, "epiano"), (19, "organo"), (25, "guitarra"), (48, "cuerdas"), (61, "metales"), (81, "sierra"), (89, "pad")):
        def_(f"G_{nom}", lambda t: ([(t, t + DUR, (r := raiz()), 85), (t, t + DUR, r + 4, 85), (t, t + DUR, r + 7, 85)], None), prog, "other")
    res = {}
    for nombre, (evs, obj, prog, cat) in pruebas.items():
        wav = render(evs, prog, nombre, a.soundfont, a.salida)
        res[nombre] = {}
        for modelo in ("bp", "propio"):
            ok, falsas = medir(evs, transcribir(wav, cat, modelo))
            res[nombre][modelo] = {"recall": float(ok.mean()), "recall_objetivo": float(ok[obj].mean()) if obj else None,
                                   "falsas_por_ensayo": falsas / a.ensayos}
        r = res[nombre]
        print(f"{nombre:24s} BP recall {r['bp']['recall']:.2f} obj {r['bp']['recall_objetivo']} falsas {r['bp']['falsas_por_ensayo']:.2f} · "
              f"propio recall {r['propio']['recall']:.2f} obj {r['propio']['recall_objetivo']} falsas {r['propio']['falsas_por_ensayo']:.2f}", flush=True)
    (a.salida / "resultados.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
