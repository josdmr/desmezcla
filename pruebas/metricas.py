#!/usr/bin/env python3
"""
metricas.py - Evaluación completa de una conversión contra su partitura real.

Métricas (las estándar de MIR, con mir_eval):
  - Note F1          nota correcta = misma altura e inicio a ±50 ms (sin mirar dónde termina)
  - Note+Offset F1   además termina donde debe (±20 % de la duración o 50 ms)
  - Onset F1         solo el inicio, sin mirar la altura (¿están los golpes en su sitio?)
  - Pitch accuracy   precisión multitono cuadro a cuadro (10 ms): ¿suenan las alturas correctas?
  - Offset accuracy  de las notas acertadas, % que también termina bien
  - BPM accuracy     tempo a ±4 % (y admitiendo doble/mitad)
  - Key accuracy     tonalidad exacta (tónica y modo)
  - Chord accuracy   % del tiempo en que el acorde detectado (sus notas) coincide con el real
  - Note precision / recall   de las notas detectadas, cuántas existen; de las reales, cuántas se detectaron
  - Onset error      error medio y mediano (ms) del inicio en las notas acertadas
  - Offset error     error mediano (ms) del final en las notas acertadas
  - Velocity error   en las notas acertadas: correlación con la velocity real y error medio tras igualar escala
                     (la velocity absoluta depende del instrumento; lo que importa es la dinámica relativa).
                     Solo si la partitura trae velocity.

  python pruebas/metricas.py banco [archivo.json] [--corregir]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))

PLANTILLAS = [(r, q, {(r + i) % 12 for i in iv}) for r in range(12)
              for q, iv in (("mayor", (0, 4, 7)), ("menor", (0, 3, 7)))]


def _arr(notas):
    ref = [[max(0.0, n[0]), max(n[1], n[0] + 0.01), n[2]] for n in notas]
    i = np.array([[n[0], n[1]] for n in ref]).reshape(-1, 2)
    p = np.array([440 * 2 ** ((n[2] - 69) / 12) for n in ref])
    return i, p


def notas_f1(est, ref, offset=False):
    import mir_eval
    if not est or not ref:
        return 0.0, 0.0, 0.0
    ri, rp = _arr(ref)
    ei, ep = _arr(est)
    return mir_eval.transcription.precision_recall_f1_overlap(
        ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=0.2 if offset else None)[:3]


def onset_f1(est, ref):
    import mir_eval
    if not est or not ref:
        return 0.0, 0.0, 0.0
    ri, _ = _arr(ref)
    ei, _ = _arr(est)
    return mir_eval.transcription.onset_precision_recall_f1(ri, ei, onset_tolerance=0.05)


def pitch_accuracy(est, ref, paso=0.01):
    """Exactitud multitono por cuadros (mir_eval.multipitch): TP / (TP + FP + FN)."""
    import mir_eval
    fin = max([n[1] for n in ref + est] + [1.0])
    t = np.arange(0, fin, paso)

    def cuadros(notas):
        f = [[] for _ in t]
        for s, e, p in notas:
            for k in range(int(s / paso), min(len(t), int(e / paso) + 1)):
                f[k].append(440 * 2 ** ((p - 69) / 12))
        return [np.array(x) for x in f]
    r = mir_eval.multipitch.evaluate(t, cuadros(ref), t, cuadros(est))
    return float(r["Accuracy"])


def acorde_de(pcs: dict) -> frozenset:
    """Triada que mejor explica un croma (pesos por clase de altura)."""
    if not pcs or sum(pcs.values()) <= 0:
        return frozenset()
    mejor = max(PLANTILLAS, key=lambda t: sum(pcs.get(c, 0) for c in t[2]) - 0.5 * sum(
        v for c, v in pcs.items() if c not in t[2]))
    return frozenset(mejor[2])


def acordes_de_notas(notas, tempo, fin):
    """Acorde por pulso a partir de notas (para la partitura real)."""
    pulso = 60 / tempo
    res = []
    for a in np.arange(0, fin, pulso):
        pcs = {}
        for s, e, p in notas:
            ov = min(e, a + pulso) - max(s, a)
            if ov > 0:
                pcs[p % 12] = pcs.get(p % 12, 0) + ov
        res.append((a, a + pulso, acorde_de(pcs)))
    return res


def chord_accuracy(ref_acordes, est_acordes, paso=0.1):
    """% del tiempo (donde hay acorde real) en que las notas del acorde detectado coinciden."""
    def en(lista, t):
        for a, b, c in lista:
            if a <= t < b:
                return c
        return frozenset()
    fin = max(b for a, b, c in ref_acordes) if ref_acordes else 0
    ok = tot = 0
    for t in np.arange(0, fin, paso):
        r = en(ref_acordes, t)
        if not r:
            continue
        tot += 1
        ok += en(est_acordes, t) == r
    return ok / tot if tot else 0.0


def tempo_ok(est, ref):
    if not est or not ref:
        return 0.0, 0.0
    a1 = abs(est - ref) / ref <= 0.04
    a2 = any(abs(est * k - ref) / ref <= 0.04 for k in (1, 2, 0.5, 3, 1 / 3))
    return float(a1), float(a2)


def emparejar(est, ref):
    """Pares (i_est, i_ref) de notas acertadas: misma altura e inicio a ±50 ms (como Note F1)."""
    import mir_eval
    if not est or not ref:
        return []
    ri, rp = _arr(ref)
    ei, ep = _arr(est)
    return mir_eval.transcription.match_notes(ri, rp, ei, ep, onset_tolerance=0.05, offset_ratio=None)


def errores_finos(est, ref) -> dict:
    """Precisión, recall y errores de inicio, final y velocity sobre las notas acertadas."""
    m = emparejar(est, ref)
    out = {"note_precision": len(m) / max(1, len(est)), "note_recall": len(m) / max(1, len(ref)), "acertadas": len(m)}
    if not m:
        return {**out, "onset_err_ms": None, "onset_err_med_ms": None, "offset_err_med_ms": None,
                "velocity_corr": None, "velocity_err": None}
    on = np.array([est[j][0] - ref[i][0] for i, j in m]) * 1000
    off = np.array([est[j][1] - ref[i][1] for i, j in m]) * 1000
    out.update(onset_err_ms=float(np.mean(np.abs(on))), onset_err_med_ms=float(np.median(np.abs(on))),
               onset_sesgo_ms=float(np.median(on)), offset_err_med_ms=float(np.median(np.abs(off))))
    if all(len(ref[i]) > 3 for i, _ in m) and all(len(est[j]) > 3 for _, j in m) and len(m) > 5:
        vr = np.array([ref[i][3] for i, _ in m], float); ve = np.array([est[j][3] for _, j in m], float)
        if vr.std() > 0 and ve.std() > 0:
            out["velocity_corr"] = float(np.corrcoef(vr, ve)[0, 1])
            ve2 = (ve - ve.mean()) / ve.std() * vr.std() + vr.mean()          # misma escala que la real
            out["velocity_err"] = float(np.mean(np.abs(ve2 - vr)))
        else:
            out["velocity_corr"] = out["velocity_err"] = None
    else:
        out["velocity_corr"] = out["velocity_err"] = None
    return out


def evaluar(d: Path, archivo: str = "correccion.json") -> dict:
    v = json.loads((d / "verdad.json").read_text())
    verdad = v["verdad"]
    res = json.loads((d / "salida" / archivo).read_text())
    resumen = json.loads((d / "salida" / "resumen.json").read_text())
    ref4 = [list(n[:4]) for c, x in verdad.items() if c != "drums" for n in x]
    est4 = [list(n[:4]) for p in res["pistas"] if not p["bateria"] for n in p["notas"]]
    ref = [n[:3] for n in ref4]
    est = [n[:3] for n in est4]
    out = {}
    out["note_f1"] = notas_f1(est, ref)[2]
    p, r, f = notas_f1(est, ref, offset=True)
    out["note_offset_f1"] = f
    out["onset_f1"] = onset_f1(est, ref)[2]
    out["pitch_acc"] = pitch_accuracy(est, ref)
    # offset accuracy: de las notas acertadas por inicio y altura, cuántas acaban bien
    out["offset_acc"] = (f / out["note_f1"]) if out["note_f1"] else 0.0
    out["bpm_acc"], out["bpm_acc2"] = tempo_ok(resumen.get("tempo"), v.get("tempo"))
    ton = res.get("tonalidad") or {}
    try:
        t_ref, m_ref = v["tonalidad"].split()
        out["key_acc"] = float(int(t_ref) == ton.get("tonica") and m_ref == ton.get("modo"))
    except Exception:
        out["key_acc"] = 0.0
    fin = max(n[1] for n in ref) if ref else 0
    ref_ac = acordes_de_notas(ref, v["tempo"], fin)
    est_ac = [(a["inicio"], a["fin"], frozenset(a.get("tonos", []))) for a in res.get("acordes", [])] \
        if res.get("acordes") else acordes_de_notas(est, resumen.get("tempo") or v["tempo"], fin)
    out["chord_acc"] = chord_accuracy(ref_ac, est_ac)
    out.update(errores_finos(est4, ref4))
    rec = d / "salida" / "escucha" / "escucha.json"
    if rec.exists():
        try:
            out["reconstruccion"] = json.loads(rec.read_text()).get("global")
        except ValueError:
            pass
    return out


NOMBRES = {"note_f1": "Note F1", "note_offset_f1": "Note+Offset F1", "onset_f1": "Onset F1",
           "pitch_acc": "Pitch accuracy", "offset_acc": "Offset accuracy", "bpm_acc": "BPM accuracy",
           "bpm_acc2": "BPM (doble/mitad)", "key_acc": "Tonalidad", "chord_acc": "Chord accuracy",
           "note_precision": "Note precision", "note_recall": "Note recall", "onset_err_med_ms": "Onset error (ms, mediana)",
           "offset_err_med_ms": "Offset error (ms, mediana)", "velocity_corr": "Velocity (correlación)",
           "velocity_err": "Velocity error (tras escalar)"}


def main():
    banco = Path(sys.argv[1])
    archivo = next((a for a in sys.argv[2:] if a.endswith(".json")), "correccion.json")
    filas = {}
    for d in sorted(banco.glob("cancion_*")):
        if not (d / "salida" / "resumen.json").exists():
            continue
        if "--corregir" in sys.argv:
            import corrector
            corrector.corregir(d / "salida", {}, audio_mezcla=d / "mezcla.wav", silencioso=True)
        if (d / "salida" / archivo).exists():
            filas[d.name] = evaluar(d, archivo)
    medias = {k: float(np.mean([f[k] for f in filas.values() if f.get(k) is not None]))
              if any(f.get(k) is not None for f in filas.values()) else None for k in NOMBRES}
    for k, nom in NOMBRES.items():
        print(f"  {nom:30} {'—' if medias[k] is None else f'{medias[k]:.3f}'}")
    (banco / f"metricas_{Path(archivo).stem}.json").write_text(json.dumps({"medias": medias, "filas": filas}, indent=1))
    return medias


if __name__ == "__main__":
    main()
