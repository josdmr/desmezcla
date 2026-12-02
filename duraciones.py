#!/usr/bin/env python3
"""
duraciones.py - Dónde TERMINA cada nota.

Medido en los bancos: el inicio y la altura salen bien, pero solo ~40 % de las notas acertadas acaba
donde debe (el bajo queda largo por la cola/reverb; voz y sintes quedan cortados). Este modelo mira,
para cada nota:
  - cómo se apaga la energía de esa tecla en su stem (cuándo cae 6, 12, 18 y 24 dB desde el pico)
  - cuándo vuelve a sonar la misma tecla y cuándo empieza la siguiente nota de la pista (legato)
  - la duración actual, el pulso de la canción, la altura y el instrumento
y predice la duración real. Nunca alarga una nota por encima de la siguiente de la misma tecla.

  python duraciones.py preparar banco1 ...   (con correccion.json ya hecho)
  python duraciones.py validar banco1 ...    (validación cruzada por canción)
  python duraciones.py entrenar banco1 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUTA_MODELO = BASE / "modelos" / "duraciones.joblib"
CATS = ["bass", "piano", "guitar", "vocals", "other"]
N_RASGOS = 20 + len(CATS)


def cat_de(stem: str) -> str:
    c = stem.split("_")[0]
    return c if c in CATS else "other"


def rasgos_pista(notas: list, origen: list, evid: dict, tempo: float) -> np.ndarray:
    """notas [s, e, p, ...] de una pista; origen = stem de cada nota; evid = stem -> corrector.Evidencia."""
    from corrector import FPS, MIDI_MIN, NB
    pulso = 60 / max(40.0, tempo or 120.0)
    starts = np.array([n[0] for n in notas]) if notas else np.zeros(0)
    F = []
    for i, n in enumerate(notas):
        s, e, p = float(n[0]), float(n[1]), int(n[2])
        d0 = max(0.02, e - s)
        st = origen[i] if i < len(origen) else None
        ev = evid.get(st)
        caidas = [4.0] * 4
        pico = -120.0
        if ev is not None and 0 <= p - MIDI_MIN < NB:
            fila = ev.db[p - MIDI_MIN]
            a = int(s * FPS)
            if a < len(fila):
                ventana = fila[a:a + int(4 * FPS)]
                k = int(np.argmax(ventana[:8])) if ventana.size else 0
                pico = float(ventana[k]) if ventana.size else -120.0
                for j, umbral in enumerate((6, 12, 18, 24)):
                    debajo = np.where(ventana[k:] < pico - umbral)[0]
                    caidas[j] = (k + debajo[0]) / FPS if debajo.size else len(ventana) / FPS
        misma = [m[0] for m in notas if int(m[2]) == p and m[0] > s + 0.03]
        sig_misma = (min(misma) - s) if misma else 4.0
        sig = starts[starts > s + 0.03]
        sig_cualquiera = (sig.min() - s) if sig.size else 4.0
        sonando = int(np.sum((starts <= s + 0.01) & (np.array([m[1] for m in notas]) > s + 0.01)))
        F.append([d0, np.log(d0), d0 / pulso, p, pico, *caidas, *[c / d0 for c in caidas],
                  min(sig_misma, 4.0), min(sig_cualquiera, 4.0), min(sig_misma, 4.0) / d0,
                  min(sig_cualquiera, 4.0) / d0, sonando, pulso, float(len(misma) > 0),
                  *[1.0 if cat_de(st or "") == c else 0.0 for c in CATS]])
    return np.array(F, np.float32).reshape(-1, N_RASGOS)


def aplicar_prediccion(notas: list, pred_log_ratio: np.ndarray, max_ratio=4.0, F=None, es_bajo=False):
    """Nueva duración = actual × ratio predicho, sin pisar la siguiente nota de la misma tecla.
    Bajo: nunca se acorta mientras sigue sonando a menos de 6 dB de su pico (medido: bajo 0.770 -> 0.777,
    y evita cortar bajos sintéticos sostenidos de canciones reales)."""
    out = []
    for i, (n, lr) in enumerate(zip(notas, pred_log_ratio)):
        s, e, p = n[0], n[1], int(n[2])
        d0 = max(0.02, e - s)
        d = d0 * float(np.clip(np.exp(lr), 1 / max_ratio, max_ratio))
        if es_bajo and F is not None:
            d = max(d, min(d0, float(F[i, 5])))
        misma = [m[0] for m in notas if int(m[2]) == p and m[0] > s + 0.03]
        if misma:
            d = min(d, min(misma) - s - 0.005)
        m = list(n)
        m[1] = round(s + max(0.03, d), 4)
        out.append(m)
    return out


# ----------------------------------------------------------------------------- datos
def _evidencias(sal: Path, stems):
    from corrector import Evidencia
    return {st: Evidencia(sal / "stems" / f"{st}.wav") for st in stems if (sal / "stems" / f"{st}.wav").exists()}


def preparar(banco: Path, archivo="correccion.json"):
    for d in sorted(Path(banco).glob("cancion_*")):
        sal = d / "salida"
        dest = sal / "duraciones.npz"
        if dest.exists() or not (sal / archivo).exists():
            continue
        v = json.loads((d / "verdad.json").read_text())
        res = json.loads((sal / archivo).read_text())
        tempo = json.loads((sal / "resumen.json").read_text()).get("tempo", 120)
        ref = {}
        for c, x in v["verdad"].items():
            if c != "drums":
                for s, e, p in x:
                    ref.setdefault(int(p), []).append((s, e))
        stems = {o for p in res["pistas"] if not p["bateria"] for o in (p.get("origen") or [p["stem"]])}
        evid = _evidencias(sal, stems)
        Fs, ys = [], []
        for p in res["pistas"]:
            if p["bateria"] or not p["notas"]:
                continue
            origen = p.get("origen") if p.get("origen") and len(p["origen"]) == len(p["notas"]) else [p["stem"]] * len(p["notas"])
            F = rasgos_pista(p["notas"], origen, evid, tempo)
            for n, f in zip(p["notas"], F):
                r = [x for x in ref.get(int(n[2]), []) if abs(x[0] - n[0]) <= 0.05]
                if r:
                    Fs.append(f)
                    ys.append(np.log(max(0.02, r[0][1] - r[0][0]) / max(0.02, n[1] - n[0])))
        if Fs:
            np.savez_compressed(dest, F=np.array(Fs), y=np.array(ys, np.float32))
            print("preparada", d.name, len(ys), flush=True)


def cargar(bancos):
    out = []
    for b in bancos:
        for d in sorted(Path(b).glob("cancion_*")):
            f = d / "salida" / "duraciones.npz"
            if f.exists():
                z = np.load(f)
                out.append((d, z["F"], z["y"]))
    return out


def crear_modelo():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_leaf_nodes=32,
                                         l2_regularization=1.0, loss="absolute_error", random_state=0)


def validar(bancos):
    """Validación cruzada por canción: % de notas que terminan bien (±20 % o 50 ms) antes y después."""
    from sklearn.model_selection import GroupKFold
    datos = cargar(bancos)
    g = np.arange(len(datos))
    antes, despues = [], []
    for tr, te in GroupKFold(n_splits=min(5, len(datos))).split(g, groups=g):
        m = crear_modelo().fit(np.concatenate([datos[i][1] for i in tr]), np.concatenate([datos[i][2] for i in tr]))
        for i in te:
            F, y = datos[i][1], datos[i][2]
            d0 = F[:, 0]
            real = d0 * np.exp(y)
            tol = np.maximum(0.05, 0.2 * real)
            antes.append(np.mean(np.abs(d0 - real) <= tol))
            pred = d0 * np.exp(np.clip(m.predict(F), -np.log(4), np.log(4)))
            despues.append(np.mean(np.abs(pred - real) <= tol))
    print(f"notas que terminan bien: {np.mean(antes):.3f} -> {np.mean(despues):.3f}  ({len(datos)} canciones)")
    return np.mean(antes), np.mean(despues)


def entrenar(bancos):
    import joblib
    datos = cargar(bancos)
    m = crear_modelo().fit(np.concatenate([x[1] for x in datos]), np.concatenate([x[2] for x in datos]))
    joblib.dump({"modelo": m, "version": 1, "canciones": len(datos)}, RUTA_MODELO)
    print("guardado", RUTA_MODELO)


# ----------------------------------------------------------------------------- uso en el corrector
_MOD = None


def disponible() -> bool:
    return RUTA_MODELO.exists()


def ajustar(pistas: list, evid: dict, tempo: float) -> int:
    """Corrige el final de las notas de las pistas melódicas (in situ). Devuelve cuántas cambiaron."""
    global _MOD
    import joblib
    if _MOD is None:
        _MOD = joblib.load(RUTA_MODELO)["modelo"]
    cambiadas = 0
    for p in pistas:
        if p["bateria"] or not p["notas"]:
            continue
        origen = p.get("origen") if p.get("origen") and len(p["origen"]) == len(p["notas"]) else [p["stem"]] * len(p["notas"])
        F = rasgos_pista(p["notas"], origen, evid, tempo)
        nuevas = aplicar_prediccion(p["notas"], _MOD.predict(F), F=F, es_bajo=cat_de(p["stem"]) == "bass")
        cambiadas += sum(1 for a, b in zip(p["notas"], nuevas) if abs(a[1] - b[1]) > 0.02)
        p["notas"] = nuevas
    return cambiadas


if __name__ == "__main__":
    orden, *args = sys.argv[1:]
    bancos = [Path(a) for a in args]
    if orden == "preparar":
        for b in bancos:
            preparar(b)
    elif orden == "validar":
        validar(bancos)
    elif orden == "entrenar":
        entrenar(bancos)


# ----------------------------------------------------------------------------- estilo «Electrónica hecha en FL»
# En la música producida en FL la nota del piano roll es más corta que lo que suena (release y reverb de los
# presets) y el sidechain corta las largas. Modelo que predice la duración REAL a partir de lo que oye la app.
# Medido dejando cada canción fuera (8 canciones reales con su .flp): error mediano del final 195 -> 63 ms,
# Note+Offset F1 0,082 -> 0,175 (mejora 6 de 8).
RUTA_ESTILO = Path(__file__).resolve().parent / "modelos" / "duraciones_electronica.joblib"
_STEMS_E = ["bass", "piano", "guitar", "vocals", "other"]


def rasgos_estilo(pistas: list, evid: dict, tempo: float):
    """Una fila por nota no-batería: [(i_pista, k_nota)], X."""
    beat = 60 / max(30.0, float(tempo or 120))
    pos, X = [], []
    for pi, p in enumerate(pistas):
        if p.get("bateria"):
            continue
        st = p.get("stem", "other")
        ev = evid.get(st)
        orden = sorted(range(len(p["notas"])), key=lambda k: p["notas"][k][0])
        ns = [p["notas"][k] for k in orden]
        ons = np.array([n[0] for n in ns]) if ns else np.zeros(0)
        for idx, (k, n) in enumerate(zip(orden, ns)):
            s, e, h, v = n[0], n[1], int(n[2]), n[3]
            dur = max(0.01, e - s)
            sig = ons[ons > s + 0.01]
            gap = (sig[0] - s) if len(sig) else 8.0
            igual = [m[0] for m in ns[idx + 1:] if int(m[2]) == h]
            gap_igual = (igual[0] - s) if igual else 8.0
            f = [np.log(dur), dur / beat, (dur / (beat / 4)) % 1, np.log(gap), gap / beat, np.log(gap_igual), h, v / 127,
                 tempo / 100] + [float(st.split("_")[0] == x) for x in _STEMS_E]
            if ev is not None:
                e0 = ev.energia_rango(h, s, s + 0.05, 0.3)
                f += [ev.energia_rango(h, s + a, s + a + 0.05, 0.3) - e0 for a in (0.05, 0.1, 0.2, 0.35, 0.6, 1.0)]
            else:
                f += [0.0] * 6
            pos.append((pi, k))
            X.append(f)
    return pos, np.nan_to_num(np.array(X, float).reshape(-1, 20), nan=0, neginf=-80, posinf=0)


def ajustar_estilo(pistas: list, evid: dict, tempo: float) -> int:
    """Cambia el final de cada nota por la duración predicha (sin pasar de la siguiente nota igual). Devuelve cuántas."""
    if not RUTA_ESTILO.exists():
        return 0
    import joblib
    m = joblib.load(RUTA_ESTILO)
    pos, X = rasgos_estilo(pistas, evid, tempo)
    if not pos:
        return 0
    pred = np.exp(m["modelo"].predict(X))
    n_cambio = 0
    for (pi, k), dur in zip(pos, pred):
        n = pistas[pi]["notas"][k]
        siguiente = min((x[0] for x in pistas[pi]["notas"] if int(x[2]) == int(n[2]) and x[0] > n[0] + 0.01), default=1e9)
        fin = round(min(n[0] + max(0.03, float(dur)), siguiente - 0.005), 4)
        if fin > n[0] + 0.01 and abs(fin - n[1]) > 0.005:
            n[1] = fin
            n_cambio += 1
    return n_cambio
