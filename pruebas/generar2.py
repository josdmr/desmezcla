#!/usr/bin/env python3
"""
Banco de pruebas v2: canciones con estructura, varios soundfonts y una mezcla
"tipo IA" (reverb, compresión, saturación, ecualización, limitador y mp3).

  python pruebas/generar2.py destino --n 40 --inicio 200 --soundfonts A.sf2,B.sf2 [--sin-efectos]

Por canción: mezcla.wav (ya procesada), verdad.json (notas por categoría + partes),
verdad.mid y stems_reales/*.wav (sin efectos de máster).
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pretty_midi
import soundfile as sf

SR = 44100
MAYOR = [0, 2, 4, 5, 7, 9, 11]
MENOR = [0, 2, 3, 5, 7, 8, 10]
PROG = {
    "verso": [[0, 5, 3, 4], [0, 3, 0, 4], [5, 3, 0, 4], [0, 4, 5, 3]],
    "coro": [[3, 4, 0, 5], [0, 4, 5, 3], [5, 3, 0, 4], [3, 0, 4, 4]],
    "otra": [[0, 3, 4, 3], [5, 4, 3, 4], [0, 5, 3, 4]],
}
PLANTILLAS = [
    [("Intro", 4), ("Verso", 8), ("Pre-coro", 4), ("Coro", 8), ("Verso", 8), ("Coro", 8), ("Outro", 4)],
    [("Intro", 4), ("Verso", 8), ("Coro", 8), ("Break", 4), ("Build-up", 4), ("Drop", 8), ("Coro", 8), ("Outro", 4)],
    [("Intro", 4), ("Build-up", 4), ("Drop", 8), ("Break", 4), ("Verso", 8), ("Build-up", 4), ("Drop", 8)],
    [("Verso", 8), ("Pre-coro", 4), ("Coro", 8), ("Puente", 4), ("Coro", 8), ("Outro", 4)],
    [("Intro", 4), ("Verso", 4), ("Coro", 8), ("Verso", 4), ("Coro", 8), ("Drop", 8), ("Outro", 4)],
]
# qué suena en cada parte
PAPEL = {
    "Intro":    dict(bat="hats", bajo=False, voz=False, lead=False, pad=True, acordes="suave"),
    "Verso":    dict(bat="ligera", bajo=True, voz=True, lead=False, pad=False, acordes="ritmo"),
    "Pre-coro": dict(bat="subida", bajo=True, voz=True, lead=False, pad=True, acordes="bloque"),
    "Coro":     dict(bat="llena", bajo=True, voz=True, lead=False, pad=True, acordes="bloque"),
    "Drop":     dict(bat="llena", bajo=True, voz=False, lead=True, pad=False, acordes="ritmo"),
    "Build-up": dict(bat="subida", bajo=False, voz=False, lead=True, pad=True, acordes="ninguno"),
    "Break":    dict(bat="nada", bajo=False, voz=False, lead=False, pad=True, acordes="suave"),
    "Puente":   dict(bat="ligera", bajo=True, voz=True, lead=False, pad=True, acordes="suave"),
    "Outro":    dict(bat="nada", bajo=False, voz=False, lead=False, pad=True, acordes="suave"),
}
INSTR = {"bass": [33, 34, 38, 39, 32, 35], "piano": [0, 1, 2, 4, 5], "guitar": [24, 25, 26, 27, 28, 29],
         "vocals": [52, 53, 54], "lead": [80, 81, 73, 65, 56, 62, 84], "pad": [48, 49, 50, 88, 89, 91, 95]}
CATEGORIA = {"bass": "bass", "piano": "piano", "guitar": "guitar", "vocals": "vocals", "lead": "other",
             "pad": "other", "drums": "drums"}


def cancion(semilla: int):
    rng = np.random.default_rng(semilla)
    random.seed(semilla)
    tempo = float(rng.integers(84, 150))
    beat = 60 / tempo
    modo = random.choice(["mayor", "menor"])
    esc = MAYOR if modo == "mayor" else MENOR
    tonica = int(rng.integers(0, 12))
    plantilla = random.choice(PLANTILLAS)
    acordes_inst = random.choice(["piano", "guitar"])
    usar = {"bass", "drums", "vocals", "lead", "pad", acordes_inst}
    kit = random.choice([0, 0, 8, 16, 24, 25])
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    ins = {k: (pretty_midi.Instrument(kit, is_drum=True, name="drums") if k == "drums"
               else pretty_midi.Instrument(int(random.choice(INSTR[k])), name=k)) for k in usar}
    progs = {t: random.choice(v) for t, v in PROG.items()}

    def nota(k, p, s, e, v):
        if k in ins and e > s:
            ins[k].notes.append(pretty_midi.Note(int(np.clip(v, 15, 127)), int(p), float(max(0, s)), float(e)))

    def hum(t, j=0.006):
        return t + rng.normal(0, j)

    def acorde(grado, octava):
        return [tonica + 12 * (octava + 1) + esc[(grado + k) % 7] + 12 * ((grado + k) // 7) for k in (0, 2, 4)]

    partes, t_compas, melodia = [], 0, tonica + 64
    estilo_bajo = random.choice(["corcheas", "negras", "sincopa"])
    for tipo, n in plantilla:
        papel = PAPEL[tipo]
        prog = progs["coro"] if tipo in ("Coro", "Drop") else progs["verso"] if tipo in ("Verso", "Pre-coro") else progs["otra"]
        ini = t_compas * 4 * beat
        partes.append({"tipo": tipo, "inicio": round(ini, 4), "fin": round((t_compas + n) * 4 * beat, 4),
                       "compas_inicio": t_compas + 1, "compas_fin": t_compas + n})
        for c in range(n):
            t0 = (t_compas + c) * 4 * beat
            ac = acorde(prog[c % 4], 3)
            raiz = ac[0] - 12 if ac[0] - 12 >= 28 else ac[0]
            fuerza = 1.0 if tipo in ("Coro", "Drop") else 0.85
            # batería
            b = papel["bat"]
            if b != "nada":
                for i in range(8):
                    if b in ("llena", "ligera", "hats", "subida") and (b != "subida" or c >= n // 2 or i % 2 == 0):
                        nota("drums", 46 if (i == 7 and c % 2) else 42, hum(t0 + i * beat / 2, .004), t0 + i * beat / 2 + .05,
                             rng.normal(65, 12) * fuerza)
                if b in ("llena", "ligera"):
                    for o in ([0, 2.5] if b == "ligera" else [0, 1.5, 2, 3] if c % 2 else [0, 2]):
                        nota("drums", 36, hum(t0 + o * beat, .003), t0 + o * beat + .1, rng.normal(105, 8))
                    for o in (1, 3):
                        nota("drums", 38, hum(t0 + o * beat, .003), t0 + o * beat + .1, rng.normal(98, 8) * fuerza)
                if b == "subida":  # redoble que se acelera
                    pasos = 4 if c < n - 1 else 16
                    for i in range(pasos):
                        nota("drums", 38, hum(t0 + i * 4 * beat / pasos, .003), t0 + i * 4 * beat / pasos + .05,
                             60 + 50 * (c * pasos + i) / (n * pasos))
                if c == 0 and tipo in ("Coro", "Drop"):
                    nota("drums", 49, t0, t0 + 1, 110)
            # bajo
            if papel["bajo"]:
                pas = ([(i * beat / 2, raiz) for i in range(8)] if estilo_bajo == "corcheas" else
                       [(i * beat, raiz) for i in range(4)] if estilo_bajo == "negras" else
                       [(0, raiz), (1.5 * beat, raiz), (2.5 * beat, raiz + 7), (3 * beat, raiz + 12)])
                for i, (o, p) in enumerate(pas):
                    fin = pas[i + 1][0] if i + 1 < len(pas) else 4 * beat
                    nota("bass", p, hum(t0 + o), t0 + fin - .04, rng.normal(96, 8))
            # acordes
            modo_ac = papel["acordes"]
            voz_ac = sorted(ac + [ac[0] + 12])
            if modo_ac == "bloque":
                for o in (0, 2 * beat):
                    s = hum(t0 + o, .004)
                    for p in voz_ac:
                        nota(acordes_inst, p, s, t0 + o + 1.9 * beat, rng.normal(74, 7))
            elif modo_ac == "ritmo":
                for o in (0, 1.5 * beat, 2 * beat, 3.5 * beat):
                    s = hum(t0 + o, .004)
                    for p in voz_ac[1:]:
                        nota(acordes_inst, p + (12 if acordes_inst == "guitar" else 0), s, s + beat * .45, rng.normal(76, 7))
            elif modo_ac == "suave":
                for i in range(4):
                    s = hum(t0 + i * beat, .005)
                    nota(acordes_inst, voz_ac[i % 4] + 12, s, s + beat * .95, rng.normal(62, 8))
            # pad
            if papel["pad"]:
                for p in ac:
                    nota("pad", p + 12, t0 + .01, t0 + 4 * beat - .02, rng.normal(58, 5))
            # melodía (voz) y lead
            for k, activo, base in (("vocals", papel["voz"], 60 + (5 if tipo == "Coro" else 0)), ("lead", papel["lead"], 72)):
                if not activo:
                    continue
                ritmo = random.choice([[1, 1, 1, 1], [1.5, .5, 1, 1], [2, 1, 1], [.5, .5, 1, 2], [1, 1, 2]])
                o = 0.0
                for d in ritmo:
                    tonos = [x % 12 for x in ac]
                    cand = [tonica + e + 12 * oc for oc in range(3, 8) for e in esc]
                    cand = [x for x in cand if base - 3 <= x <= base + 12 and abs(x - melodia) <= 7]
                    fuertes = [x for x in cand if x % 12 in tonos]
                    p = random.choice(fuertes if (o % 1 == 0 and fuertes) else cand or [melodia])
                    melodia = p
                    if rng.random() > 0.1:
                        s = hum(t0 + o * beat, .01)
                        nota(k, p, s, t0 + (o + d) * beat - .04, rng.normal(88, 7))
                    o += d
        t_compas += n
    for v in ins.values():
        pm.instruments.append(v)
    return pm, {"semilla": semilla, "tempo": tempo, "tonalidad": f"{tonica} {modo}", "partes": partes,
                "instrumentos": {k: ("kit" if v.is_drum else v.program) for k, v in ins.items()}}


# ----------------------------------------------------------------------------- efectos tipo "IA"
def biquad(x, b, a):
    from scipy.signal import lfilter
    return lfilter(b, a, x, axis=0)


def estante(x, f, ganancia_db, tipo):
    A = 10 ** (ganancia_db / 40)
    w = 2 * np.pi * f / SR
    al = np.sin(w) / 2 * np.sqrt(2)
    c = np.cos(w)
    if tipo == "graves":
        b = [A * ((A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al), 2 * A * ((A - 1) - (A + 1) * c),
             A * ((A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al)]
        a = [(A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al, -2 * ((A - 1) + (A + 1) * c),
             (A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al]
    else:
        b = [A * ((A + 1) + (A - 1) * c + 2 * np.sqrt(A) * al), -2 * A * ((A - 1) + (A + 1) * c),
             A * ((A + 1) + (A - 1) * c - 2 * np.sqrt(A) * al)]
        a = [(A + 1) - (A - 1) * c + 2 * np.sqrt(A) * al, 2 * ((A - 1) - (A + 1) * c),
             (A + 1) - (A - 1) * c - 2 * np.sqrt(A) * al]
    return biquad(x, np.array(b) / a[0], np.array(a) / a[0])


def reverb(x, rng, mezcla):
    from scipy.signal import fftconvolve
    largo = rng.uniform(0.6, 2.2)
    n = int(largo * SR)
    t = np.arange(n) / SR
    ir = rng.standard_normal((n, 2)) * np.exp(-6.9 * t / largo)[:, None]
    ir[: int(0.01 * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(0))
    mojado = np.stack([fftconvolve(x[:, k], ir[:, k])[: len(x)] for k in range(2)], 1)
    return x * (1 - mezcla) + mojado * mezcla * 1.5


def compresor(x, umbral_db, ratio, ataque=0.01, suelta=0.15):
    env = np.abs(x).max(1)
    a1, a2 = np.exp(-1 / (ataque * SR)), np.exp(-1 / (suelta * SR))
    from scipy.signal import lfilter
    # seguidor de envolvente aproximado (vectorizado por tramos)
    e = lfilter([1 - a2], [1, -a2], env)
    e = np.maximum(e, lfilter([1 - a1], [1, -a1], env))
    db = 20 * np.log10(e + 1e-9)
    gan = np.minimum(0, (umbral_db - db) * (1 - 1 / ratio))
    return x * (10 ** (gan / 20))[:, None]


def master_ia(x, rng):
    """Cadena de mezcla/máster parecida a la de una canción generada por IA."""
    x = reverb(x, rng, rng.uniform(0.08, 0.3))
    x = estante(x, rng.uniform(80, 200), rng.uniform(-2, 5), "graves")
    x = estante(x, rng.uniform(4000, 9000), rng.uniform(-6, 4), "agudos")
    x = x / (np.abs(x).max() + 1e-9) * 0.7
    x = compresor(x, rng.uniform(-22, -12), rng.uniform(2, 5))
    x = np.tanh(x * rng.uniform(1.2, 3.0)) / np.tanh(rng.uniform(1.2, 3.0))   # saturación
    x = x / (np.abs(x).max() + 1e-9) * 0.97
    return np.clip(x * rng.uniform(1.0, 1.5), -0.98, 0.98)                    # limitador


def mp3_ida_vuelta(ruta: Path, rng):
    kbps = random.choice(["128k", "160k", "192k", "256k"])
    with tempfile.TemporaryDirectory() as tmp:
        m = Path(tmp) / "a.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(ruta), "-b:a", kbps, str(m)], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(m), "-ar", str(SR), str(ruta)], check=True)


def renderizar(pm, sf2, destino):
    mid = destino.with_suffix(".mid")
    pm.write(str(mid))
    subprocess.run(["fluidsynth", "-ni", "-g", "0.6", "-r", str(SR), "-F", str(destino), sf2, str(mid)],
                   check=True, capture_output=True)
    mid.unlink()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("destino", type=Path)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--inicio", type=int, default=200)
    ap.add_argument("--soundfonts", required=True)
    ap.add_argument("--sin-efectos", action="store_true")
    a = ap.parse_args()
    sfs = a.soundfonts.split(",")
    for i in range(a.inicio, a.inicio + a.n):
        d = a.destino / f"cancion_{i:03d}"
        (d / "stems_reales").mkdir(parents=True, exist_ok=True)
        pm, meta = cancion(7000 + i)
        rng = np.random.default_rng(9000 + i)
        sf2 = sfs[i % len(sfs)]
        meta["soundfont"] = Path(sf2).name
        pm.write(str(d / "verdad.mid"))
        verdad, señales = {}, []
        for ins in pm.instruments:
            verdad.setdefault(CATEGORIA[ins.name], []).extend([[n.start, n.end, n.pitch] for n in ins.notes])
            solo = pretty_midi.PrettyMIDI(initial_tempo=meta["tempo"])
            solo.instruments.append(ins)
            ruta = d / "stems_reales" / f"{ins.name}.wav"
            renderizar(solo, sf2, ruta)
            y, _ = sf.read(str(ruta), always_2d=True)
            if not a.sin_efectos and ins.name in ("guitar", "lead") and rng.random() < 0.5:
                y = np.tanh(y * rng.uniform(2, 6)) * 0.3   # distorsión en guitarra/lead
                sf.write(str(ruta), y, SR)
            señales.append(y)
        largo = max(len(x) for x in señales)
        mezcla = sum(np.pad(x, ((0, largo - len(x)), (0, 0))) for x in señales)
        mezcla = mezcla / (np.abs(mezcla).max() + 1e-9) * 0.9
        if not a.sin_efectos:
            mezcla = master_ia(mezcla, rng)
        sf.write(str(d / "mezcla.wav"), mezcla.astype(np.float32), SR)
        if not a.sin_efectos:
            mp3_ida_vuelta(d / "mezcla.wav", rng)
        meta["verdad"] = verdad
        (d / "verdad.json").write_text(json.dumps(meta))
        print(d.name, meta["soundfont"], meta["tempo"], [p["tipo"] for p in meta["partes"]], flush=True)


if __name__ == "__main__":
    main()
