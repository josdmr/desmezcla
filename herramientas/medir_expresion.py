"""Mide la altura que SUENA según el MIDI exportado frente a la altura tocada (verdad exacta por síntesis).

Compara, con la misma detección (articulacion.analizar) y las mismas notas reparadas:
- «modelo» (3.14): bends de articulacion.bends (coseno para el glide, senoide ajustada para el vibrato);
- «medida» (3.15): bends de expresion.py (curva medida en el audio).
Y como referencia «sin bend»: las mismas notas sin pitch bend.

El MIDI se escribe con exportar.escribir y se LEE con pruebas/midi_lector.py (lector independiente): notas, bend y
rango vigente → altura que sonaría cuadro a cuadro (5 ms).

Banco: frases sintetizadas por fase continua con glides (1-7 semitonos, 60-250 ms, sobrepaso 0-50 cents) y vibratos
(4-7 Hz, 15-60 cents, entrada gradual). Timbres de «desarrollo» (sierra) y de «prueba» (FM, supersaw, pulso con
ruido), que no se usaron para elegir ninguna constante de expresion.py.

Uso: python herramientas/medir_expresion.py [--frases 40] [--salida informe.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(RAIZ / "pruebas"))

import articulacion  # noqa: E402
import expresion  # noqa: E402
import exportar  # noqa: E402
import midi_lector  # noqa: E402

SR = articulacion.SR
TIMBRES = {"sierra": "desarrollo", "fm": "prueba", "supersaw": "prueba", "pulso_ruido": "prueba"}


def sintetizar(cents: np.ndarray, env: np.ndarray, timbre: str, rng) -> np.ndarray:
    f0 = 440.0 * 2 ** ((cents / 100 - 69) / 12)
    fase = 2 * np.pi * np.cumsum(f0) / SR
    if timbre == "sierra":
        y = sum(np.sin(k * fase) / k * ((k * f0) < 9000) for k in range(1, 25))
    elif timbre == "fm":
        y = np.sin(fase + 1.5 * np.sin(2 * fase))
    elif timbre == "supersaw":
        y = 0
        for d in (-12, -5, 0, 6, 11):
            fd = fase * 2 ** (d / 1200)
            y = y + sum(np.sin(k * fd) / k * ((k * f0) < 9000) for k in range(1, 16))
        y = y / 3
    else:
        duty = 0.3
        y = sum(np.sin(np.pi * k * duty) * np.cos(k * fase) / k * ((k * f0) < 9000) for k in range(1, 25))
        y = y + 0.05 * rng.standard_normal(len(fase))
    return (0.3 * y * env).astype(np.float32)


def frase(rng):
    """(cents por muestra, envolvente, notas troceadas como las daría el transcriptor, máscaras de verdad)."""
    dur = 3.0
    t = np.arange(int(dur * SR)) / SR
    p0 = int(rng.integers(52, 64))
    salto = int(rng.choice([-1, 1])) * int(rng.integers(1, 8))
    p1 = p0 + salto
    tg = float(rng.uniform(0.9, 1.1))
    T = float(rng.uniform(0.06, 0.25))
    ov = float(rng.uniform(0, 50)) * np.sign(salto)
    c = np.full(len(t), 100.0 * p0)
    g = (t >= tg) & (t < tg + T)
    c[g] = 100 * p0 + 100 * salto * (0.5 - 0.5 * np.cos(np.pi * (t[g] - tg) / T))
    d = t >= tg + T
    c[d] = 100.0 * p1 + ov * np.exp(-(t[d] - tg - T) / 0.04) * np.sin(np.pi * np.clip((t[d] - tg - T) / 0.02, 0, 0.5))
    hz, prof, tv = float(rng.uniform(4, 7)), float(rng.uniform(15, 60)), tg + T + float(rng.uniform(0.3, 0.6))
    v = t >= tv
    c[v] += prof * np.sin(2 * np.pi * hz * (t[v] - tv)) * np.clip((t[v] - tv) / 0.25, 0, 1)
    env = np.minimum(1, np.maximum(0, (t - 0.2) / 0.01)) * np.where(t > 2.8, np.maximum(0, 1 - (t - 2.8) / 0.05), 1)
    # el transcriptor trocea el glide: trozos cortos en semitonos intermedios
    notas = [[0.2, round(tg + 0.03, 3), p0, 90]]
    paso = 1 if salto > 0 else -1
    inter = list(range(p0 + paso, p1, paso))
    for k, pi in enumerate(inter):
        a = tg + T * (k + 1) / (len(inter) + 1)
        notas.append([round(a, 3), round(a + T / (len(inter) + 1), 3), pi, 70])
    notas.append([round(tg + T, 3), 2.8, p1, 90])
    mascaras = {"glide": (t >= tg) & (t < tg + T + 0.08), "vibrato": t >= tv + 0.25}
    return c, env, notas, mascaras, t


def altura_midi(ruta: Path, ts: np.ndarray) -> np.ndarray:
    """Altura (cents) que sonaría en cada instante según el MIDI: nota activa + bend con su rango."""
    m = midi_lector.leer(ruta)
    ns = midi_lector.notas(m)
    out = np.full(len(ts), np.nan)
    for a, b, n, _, canal in ns:
        sel = (ts >= a) & (ts < b)
        out[sel] = 100.0 * n
    canal = ns[0][4] if ns else 0
    dv = midi_lector.desviacion_canal(m, canal)
    if dv:
        tb = np.array([x for x, _ in dv])
        vb = np.array([v for _, v in dv])
        k = np.searchsorted(tb, ts, side="right") - 1
        bend = np.where(k >= 0, vb[np.clip(k, 0, len(vb) - 1)], 0.0)
        out = out + bend
    return out


def medir(frases: int, semilla: int = 315) -> dict:
    rng = np.random.default_rng(semilla)
    filas = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(frases):
            timbre = list(TIMBRES)[i % len(TIMBRES)]
            c, env, notas, masc, t = frase(rng)
            y = sintetizar(c, env, timbre, rng)
            p = {"nombre": "Lead", "stem": "other", "programa": 81, "bateria": False, "notas": notas}
            ns, arts, _ = articulacion.analizar([list(n) for n in notas], y)
            q = expresion.expresar_pista(p, y, SR)
            variantes = {"sin_bend": {**p, "notas": ns},
                         "modelo": {**p, "notas": ns, "articulaciones": arts},
                         "medida": q if q is not None else {**p, "notas": ns}}
            ts = np.arange(0.25, 2.75, 0.005)
            verdad = np.interp(ts, t, c)
            fila = {"timbre": timbre, "conjunto": TIMBRES[timbre], "glide_detectado": any(a["tipo"] == "glide" for a in arts),
                    "vibrato_detectado": any(a["tipo"] == "vibrato" for a in arts)}
            for nombre, pista in variantes.items():
                ruta = Path(tmp) / f"{i}_{nombre}.mid"
                exportar.escribir([pista], 120.0, ruta)
                au = midi_lector.auditar(midi_lector.leer(ruta))
                h = altura_midi(ruta, ts)
                err = np.abs(h - verdad)
                r = {"midi_ok": au["ok"]}
                for zona, tol in (("glide", 50), ("vibrato", 25), ("toda", 25)):
                    m = np.interp(ts, t, masc[zona].astype(float)) > 0.5 if zona != "toda" else np.ones(len(ts), bool)
                    e = err[m & ~np.isnan(err)]
                    r[zona] = {"dentro": float(np.mean(e <= tol)) if len(e) else None,
                               "mediana": float(np.median(e)) if len(e) else None}
                fila[nombre] = r
            filas.append(fila)
    return {"frases": frases, "semilla": semilla, "filas": filas, "resumen": resumir(filas)}


def resumir(filas: list) -> dict:
    out = {}
    for conj in ("desarrollo", "prueba"):
        fs = [f for f in filas if f["conjunto"] == conj]
        res = {"frases": len(fs), "glides_detectados": sum(f["glide_detectado"] for f in fs),
               "vibratos_detectados": sum(f["vibrato_detectado"] for f in fs)}
        for var in ("sin_bend", "modelo", "medida"):
            res[var] = {"midi_ok": all(f[var]["midi_ok"] for f in fs)}
            for zona in ("toda", "glide", "vibrato"):
                # solo frases en las que se detectó la articulación (las demás no cambian entre modelo y medida)
                sel = [f for f in fs if zona == "toda" or f[f"{zona}_detectado"]]
                vals = [f[var][zona]["dentro"] for f in sel if f[var][zona]["dentro"] is not None]
                meds = [f[var][zona]["mediana"] for f in sel if f[var][zona]["mediana"] is not None]
                res[var][zona] = {"dentro": round(float(np.mean(vals)), 3) if vals else None,
                                  "mediana_cents": round(float(np.median(meds)), 1) if meds else None, "n": len(vals)}
        out[conj] = res
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--frases", type=int, default=40)
    ap.add_argument("--semilla", type=int, default=315)
    ap.add_argument("--salida", type=Path)
    a = ap.parse_args()
    r = medir(a.frases, a.semilla)
    print(json.dumps(r["resumen"], ensure_ascii=False, indent=1))
    if a.salida:
        a.salida.write_text(json.dumps(r, ensure_ascii=False, indent=1))
