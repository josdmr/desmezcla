#!/usr/bin/env python3
"""
3.16 · Línea base: Basic Pitch tal como lo usa producción (ia_a_midi.transcribir_melodico) frente al transcriptor
propio actual SIN cambios (modelos/transcriptor.joblib, sus umbrales guardados, el rango por instrumento y la monofonía de
voz y bajo, igual que ia_a_midi.transcribir_ia), sobre los MISMOS stems de Demucs de cada canción.

  python linea_base.py transcribir carpeta_banco [...]     guarda salida/linea_base.json en cada canción
  python linea_base.py medir carpeta_banco [...] [--json res.json]

Métricas por canción y por instrumento (mir_eval, inicio ±50 ms, misma altura):
F1, precisión, recall, notas falsas, notas faltantes, notas correctas «destruidas» (las acierta un modelo y el otro no),
error de inicio y error de duración (mediana) en las acertadas.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE / "pruebas"))
CATS = ("bass", "piano", "guitar", "vocals", "other")


def cat_de(st):
    b = st.split("_")[0]
    return b if b in CATS else "other"


def propio(ruta, cat):
    import ia_a_midi, transcriptor
    u = transcriptor.umbrales(cat)
    X = transcriptor.entradas(ruta, cat)
    on, fr = transcriptor.probabilidades(X)
    crudas = transcriptor.decodificar(on, fr, u[0], u[1])
    lo, hi = ia_a_midi.RANGO_NOTAS.get(cat, (21, 108))
    notas = [ia_a_midi.Nota(s, e, p, v) for s, e, p, v in crudas if lo <= p <= hi]
    if cat in ("vocals", "bass"):
        notas = ia_a_midi.forzar_monofonia(notas)
    return notas, on, fr


def transcribir(d: Path):
    import ia_a_midi
    dest = d / "salida" / "linea_base.json"
    if dest.exists():
        return
    res = {}
    for st in sorted((d / "salida" / "stems").glob("*.wav")):
        if st.stem.startswith("drums"):
            continue
        cat = cat_de(st.stem)
        if ia_a_midi.es_silencio(st):
            res[st.stem] = {"cat": cat, "silencio": True, "bp": [], "propio": []}
            continue
        bp = ia_a_midi.transcribir_melodico(st, cat, 1.0)
        pr, on, fr = propio(st, cat)
        res[st.stem] = {"cat": cat, "bp": [[float(n.inicio), float(n.fin), int(n.tono), int(n.velocidad)] for n in bp],
                        "propio": [[float(n.inicio), float(n.fin), int(n.tono), int(n.velocidad)] for n in pr],
                        "prob_ataque_p99": float(np.percentile(on.max(1), 99)), "prob_nota_p99": float(np.percentile(fr.max(1), 99))}
    dest.write_text(json.dumps(res))


def medir_cancion(d: Path) -> dict:
    from metricas import emparejar
    v = json.loads((d / "verdad.json").read_text())
    ref = [[n[0], n[1], int(n[2]), c] for c, x in v["verdad"].items() if c != "drums" for n in x]
    lb = json.loads((d / "salida" / "linea_base.json").read_text())
    out = {}
    aciertos = {}
    for m in ("bp", "propio"):
        est = [[n[0], n[1], int(n[2]), x["cat"]] for x in lb.values() for n in x[m]]
        par = emparejar([e[:3] for e in est], [r[:3] for r in ref])
        tp = len(par); p = tp / max(1, len(est)); r = tp / max(1, len(ref))
        on = [abs(est[j][0] - ref[i][0]) * 1000 for i, j in par]
        du = [abs((est[j][1] - est[j][0]) - (ref[i][1] - ref[i][0])) * 1000 for i, j in par]
        por = {}
        for c in sorted({x[3] for x in ref}):
            rc = [i for i, x in enumerate(ref) if x[3] == c]
            ok = {i for i, _ in par}
            por[c] = {"notas": len(rc), "recall": sum(1 for i in rc if i in ok) / max(1, len(rc))}
        for c in CATS:
            ec = [j for j, e in enumerate(est) if e[3] == c]
            if ec:
                okj = {j for _, j in par}
                por.setdefault(c, {})["precision_stem"] = sum(1 for j in ec if j in okj) / len(ec)
                por[c]["notas_stem"] = len(ec)
        out[m] = {"f1": 2 * p * r / max(1e-9, p + r), "precision": p, "recall": r, "falsas": len(est) - tp,
                  "faltantes": len(ref) - tp, "notas": len(est), "onset_ms_mediana": float(np.median(on)) if on else None,
                  "duracion_ms_mediana": float(np.median(du)) if du else None, "por_instrumento": por}
        aciertos[m] = {i for i, _ in par}
    out["destruidas_por_propio"] = len(aciertos["bp"] - aciertos["propio"])   # BP la acierta, el propio no
    out["recuperadas_por_propio"] = len(aciertos["propio"] - aciertos["bp"])
    out["referencia"] = len(ref)
    return out


def main():
    orden, *args = sys.argv[1:]
    salida_json = None
    if "--json" in args:
        i = args.index("--json"); salida_json = Path(args[i + 1]); args = args[:i] + args[i + 2:]
    canciones = [d for b in args for d in sorted(Path(b).iterdir()) if (d / "verdad.json").exists() and (d / "salida" / "stems").exists()]
    if orden == "transcribir":
        for d in canciones:
            transcribir(d); print("transcrita", d.name, flush=True)
    elif orden == "medir":
        res = {f"{d.parent.name}/{d.name}": medir_cancion(d) for d in canciones if (d / "salida" / "linea_base.json").exists()}
        for k, r in res.items():
            print(f"{k:28s} BP F1 {r['bp']['f1']:.3f} (P {r['bp']['precision']:.2f} R {r['bp']['recall']:.2f}) · "
                  f"propio F1 {r['propio']['f1']:.3f} (P {r['propio']['precision']:.2f} R {r['propio']['recall']:.2f}) · "
                  f"destruidas {r['destruidas_por_propio']} · recuperadas {r['recuperadas_por_propio']}")
        if salida_json:
            salida_json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
