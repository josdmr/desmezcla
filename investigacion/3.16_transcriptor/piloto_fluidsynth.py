#!/usr/bin/env python3
"""
3.16 · Banco PILOTO con FluidSynth (instrumentos GM), mismos escenarios y formato de etiquetas que piloto_vital.py.

Las capas de cada nota salen de la configuración REAL del soundfont: las zonas (preset -> instrumento -> muestra) que
responden a esa tecla y velocity, con su transposición (generadores 51 coarseTune + 52 fineTune, sumados en preset e
instrumento) y su seguimiento de teclado (56 scaleTuning: 0 = altura fija, no tonal).

  python piloto_fluidsynth.py --soundfont GU.sf2 --salida /ruta/piloto_fs [--clips-por-programa 4]
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from piloto_vital import ESCENARIOS, escenario, limitar_polifonia, escribir_midi  # noqa: E402

PROGRAMAS = {0: ("piano", "Piano"), 4: ("piano_electrico", "Piano"), 19: ("organo", "Teclados"), 24: ("guitarra_nylon", "Guitarra"),
             25: ("guitarra_acero", "Guitarra"), 27: ("guitarra_electrica", "Guitarra"), 30: ("guitarra_distorsion", "Guitarra"),
             33: ("bajo_dedos", "Bajo"), 38: ("bajo_sint", "Bajo"), 48: ("cuerdas", "Cuerdas"), 49: ("cuerdas_lentas", "Cuerdas"),
             52: ("coro_aahs", "Voz"), 53: ("voz_oohs", "Voz"), 54: ("voz_sint", "Voz"), 56: ("trompeta", "Viento"),
             61: ("metales", "Viento"), 65: ("saxo_alto", "Viento"), 73: ("flauta", "Viento"), 81: ("lead_sierra", "Sinte"),
             89: ("pad_calido", "Sinte")}
CENTRO = {"Bajo": 40, "Voz": 64, "Viento": 67, "Guitarra": 60, "Cuerdas": 62, "Piano": 60, "Teclados": 60, "Sinte": 62}


def _s16(x):
    return x - 65536 if x > 32767 else x


def _rango(g, num, defecto=(0, 127)):
    if num not in g:
        return defecto
    v = g[num].amount
    return v & 0xFF, (v >> 8) & 0xFF


def capas_sf2(sf, programa: int, tecla: int, vel: int, banco: int = 0) -> list[dict]:
    """Zonas que suenan para (programa, tecla, velocity), con su altura real."""
    pr = next((p for p in sf.presets if getattr(p, "bank", None) == banco and getattr(p, "preset", None) == programa), None)
    if pr is None:
        return []
    capas = []
    pglob = next((b.gens for b in pr.bags if b.instrument is None), {})
    for pb in pr.bags:
        if pb.instrument is None:
            continue
        g = pb.gens
        k0, k1 = _rango(g, 43); v0, v1 = _rango(g, 44)
        if not (k0 <= tecla <= k1 and v0 <= vel <= v1):
            continue
        p_coarse = _s16(g[51].amount) if 51 in g else (_s16(pglob[51].amount) if 51 in pglob else 0)
        p_fine = _s16(g[52].amount) if 52 in g else (_s16(pglob[52].amount) if 52 in pglob else 0)
        ins = pb.instrument
        iglob = next((b.gens for b in ins.bags if b.sample is None), {})
        for ib in ins.bags:
            if ib.sample is None:
                continue
            h = ib.gens
            k0, k1 = _rango(h, 43); v0, v1 = _rango(h, 44)
            if not (k0 <= tecla <= k1 and v0 <= vel <= v1):
                continue
            get = lambda n, d=0: _s16(h[n].amount) if n in h else (_s16(iglob[n].amount) if n in iglob else d)
            escala = get(56, 100)
            semitonos = p_coarse + get(51) + (p_fine + get(52)) / 100.0
            capas.append({"instrumento_sf2": ins.name, "muestra": ib.sample.name, "transposicion": round(semitonos, 2),
                          "sigue_teclado": escala != 0, "atenuacion_cb": get(48)})
    return capas


def clasificar(capas, tecla):
    tonales = [c for c in capas if c["sigue_teclado"]]
    if not tonales:
        return None, capas
    # principal: la capa tonal menos atenuada; a igualdad, la más grave
    principal = min(tonales, key=lambda c: (c["atenuacion_cb"], c["transposicion"]))
    for c in capas:
        if not c["sigue_teclado"]:
            c["clase"] = "E_no_tonal_o_altura_modulada"
        else:
            d = round(c["transposicion"] - principal["transposicion"])
            c["clase"] = ("A_principal" if c is principal else "D_unison_misma_altura" if d == 0 else
                          "C_capa_de_octava" if d % 12 == 0 else "C2_capa_de_intervalo")
        # GM: la tecla ES la nota que suena (así se afinan los sets GM). La transposición de una zona no se puede traducir a
        # altura absoluta porque la altura real grabada de la muestra no está en ningún parámetro (p. ej. el órgano de
        # GeneralUser compensa con coarseTune -12 una muestra con cabecera desplazada). Solo se usa RELATIVA a la principal.
        c["altura"] = tecla + int(round(c["transposicion"] - principal["transposicion"]))
    return principal, capas


def render(midi: Path, sf2: str, wav: Path):
    subprocess.run(["fluidsynth", "-ni", "-g", "0.6", "-R", "0", "-C", "0", "-r", "44100", "-F", str(wav), sf2, str(midi)],
                   check=True, capture_output=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--soundfont", required=True); ap.add_argument("--salida", required=True, type=Path)
    ap.add_argument("--clips-por-programa", type=int, default=4); ap.add_argument("--semilla", type=int, default=3160)
    a = ap.parse_args()
    from sf2utils.sf2parse import Sf2File
    sf = Sf2File(open(a.soundfont, "rb"))
    for sub in ("audio", "midi", "etiquetas"):
        (a.salida / sub).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(a.semilla)
    procedencia = {"fuente": Path(a.soundfont).name, "renderizador": "FluidSynth 2.4.0 (sin reverb ni chorus)", "semilla": a.semilla}
    indice = []
    for ip, (prog, (nombre_prog, familia)) in enumerate(PROGRAMAS.items()):
        for k in range(a.clips_por_programa):
            esc = ESCENARIOS[(k + 4 * ip) % len(ESCENARIOS)]
            notas = limitar_polifonia(escenario(esc, rng, CENTRO[familia]), 16)
            nombre = f"{familia}_{nombre_prog}_{esc}"
            mid = a.salida / "midi" / f"{nombre}.mid"; wav = a.salida / "audio" / f"{nombre}.wav"
            escribir_midi(notas, mid, programa=prog); render(mid, a.soundfont, wav)
            filas = []
            for s, e, p, v in notas:
                principal, capas = clasificar(capas_sf2(sf, prog, p, v), p)
                if principal is None:
                    continue
                filas.append({"nota_midi": p, "inicio": s, "fin": e, "velocity": v, "altura_principal": p,
                              "capas": [{"altura": c["altura"], "clase": c["clase"], "fuente": c["muestra"],
                                         "atenuacion_cb": c["atenuacion_cb"]} for c in capas]})
            et = {"clip": nombre, "escenario": esc, "preset": f"GM {prog} ({nombre_prog})", "familia": familia,
                  "procedencia": procedencia, "preset_capas": {"ataque_s": 0.0}, "notas": filas, "procesado": "limpio"}
            (a.salida / "etiquetas" / f"{nombre}.json").write_text(json.dumps(et, ensure_ascii=False, indent=1))
            indice.append({"clip": nombre, "programa": prog, "familia": familia, "escenario": esc})
            print(nombre, len(filas), "notas", flush=True)
    (a.salida / "indice.json").write_text(json.dumps({"procedencia": procedencia, "clips": indice}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
