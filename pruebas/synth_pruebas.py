#!/usr/bin/env python3
"""
Pruebas objetivas del AI Synth Designer (ida y vuelta con verdad conocida).

  1. Se crean N sonidos con presets ALEATORIOS conocidos del sintetizador de referencia.
  2. Se reconstruyen solo a partir del audio (analizador + Sound Matcher).
  3. Se mide: parecido (0-1) del preset reconstruido frente a referencias tontas (preset por defecto y
     presets al azar), y el error de parámetros clave (forma, cutoff en octavas, ataque, release).

  python pruebas/synth_pruebas.py [n] [evaluaciones]
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from synth import emparejar as E  # noqa: E402
from synth.motor import Parametros, render  # noqa: E402


def preset_al_azar(rng) -> Parametros:
    return Parametros(
        forma=float(rng.uniform(0, 3)), voces=int(rng.choice([1, 1, 3, 5, 7])), detune=float(rng.uniform(0, 50)),
        ancho_unison=float(rng.uniform(0, 1)), sub=float(rng.choice([0, 0, rng.uniform(0, 0.8)])),
        ruido=float(rng.choice([0, 0, rng.uniform(0, 0.3)])), filtro=str(rng.choice(["lp", "lp", "bp", "hp"])),
        cutoff=float(np.exp(rng.uniform(np.log(300), np.log(12000)))), resonancia=float(rng.uniform(0, 0.7)),
        env_filtro=float(rng.choice([0, rng.uniform(0, 36)])), decay_filtro=float(np.exp(rng.uniform(np.log(0.05), np.log(1.5)))),
        attack=float(np.exp(rng.uniform(np.log(0.002), np.log(0.6)))), decay=float(np.exp(rng.uniform(np.log(0.05), np.log(1.5)))),
        sustain=float(rng.uniform(0, 1)), release=float(np.exp(rng.uniform(np.log(0.03), np.log(1.0)))),
        lfo_hz=float(rng.uniform(2, 8)), lfo_pitch=float(rng.choice([0, 0, rng.uniform(5, 40)])),
        lfo_amp=float(rng.choice([0, 0, rng.uniform(0.1, 0.6)])), distorsion=float(rng.choice([0, 0, rng.uniform(0, 0.6)])),
        reverb=float(rng.choice([0, 0, rng.uniform(0.1, 0.4)])))


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    evals = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    rng = np.random.default_rng(7)
    filas = []
    for k in range(n):
        verdad = preset_al_azar(rng)
        midi = int(rng.integers(40, 76))
        dur = float(rng.uniform(0.4, 1.2))
        audio = render(verdad, [(0, dur, midi, 0.8)], sr=44100, cola=0.0)
        t = time.time()
        r = E.emparejar(audio, 44100, midi=midi, dur_nota=dur, evaluaciones=evals)
        obj = E.Objetivo(audio, 44100)

        def par(p):
            x = render(p, [(0, dur, midi, 0.8)], sr=E.SR, cola=0.0)
            return E.parecido(obj.rasgos, E.rasgos(np.pad(x, ((0, 0), (0, max(0, obj.n - x.shape[1]))))[:, :obj.n]))
        defecto = par(Parametros())
        azar = float(np.mean([par(preset_al_azar(rng)) for _ in range(4)]))
        p = r["parametros"]
        filas.append({
            "defecto": defecto, "azar": azar, "inicial": r["parecido_inicial"], "final": r["parecido"],
            "err_forma": abs(p.forma - verdad.forma), "err_cutoff_oct": abs(np.log2(p.cutoff / verdad.cutoff)),
            "err_attack_x": max(p.attack, verdad.attack) / min(p.attack, verdad.attack),
            "err_release_x": max(p.release, verdad.release) / min(p.release, verdad.release),
            "filtro_ok": p.filtro == verdad.filtro, "seg": time.time() - t})
        f = filas[-1]
        print(f"{k + 1:2d}  parecido: por defecto {f['defecto']:.3f} · al azar {f['azar']:.3f} · análisis {f['inicial']:.3f}"
              f" · reconstruido {f['final']:.3f}   ({f['seg']:.0f} s)", flush=True)
    m = {k: float(np.mean([f[k] for f in filas])) for k in filas[0]}
    md = {k: float(np.median([f[k] for f in filas])) for k in ("err_forma", "err_cutoff_oct", "err_attack_x", "err_release_x")}
    print(f"\nMEDIA parecido: por defecto {m['defecto']:.3f} · al azar {m['azar']:.3f} · solo análisis {m['inicial']:.3f}"
          f" · reconstruido {m['final']:.3f}")
    print(f"errores (mediana): forma {md['err_forma']:.2f} (de 0-3) · cutoff {md['err_cutoff_oct']:.2f} octavas · "
          f"ataque x{md['err_attack_x']:.2f} · release x{md['err_release_x']:.2f} · tipo de filtro acertado "
          f"{m['filtro_ok']:.0%} · {m['seg']:.0f} s por sonido")


if __name__ == "__main__":
    main()
