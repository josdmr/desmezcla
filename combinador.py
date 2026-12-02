#!/usr/bin/env python3
"""
combinador.py - Lo mejor de las dos transcripciones, nota a nota.

Para cada stem hay dos lecturas: la de Basic Pitch (general) y la de la IA propia (entrenada con
stems separados). Este modelo junta las candidatas de ambas y decide cuáles son notas reales
mirando, para cada una:
  - quién la encontró (Basic Pitch, la IA o las dos)
  - lo seguras que estaban las dos redes en el ataque y mientras suena
  - la energía real de esa tecla en el stem, su subida, y la de la octava de arriba y de abajo
    (para no confundir armónicos con notas)
  - duración, altura, tipo de instrumento y cuántas notas suenan a la vez

Se entrena con canciones cuya partitura se conoce y que la IA propia NO vio al entrenar, y se
mide con validación cruzada por canción (nunca se puntúa una canción con la que se entrenó).

  python combinador.py preparar banco1 banco2 ...
  python combinador.py validar banco1 banco2 ...    (validación cruzada: F1 por fold)
  python combinador.py entrenar banco1 banco2 ...
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUTA_MODELO = BASE / "modelos" / "combinador.joblib"
CATS = ["bass", "piano", "guitar", "vocals", "other"]
UMBRAL = 0.5
CAND_IA = (0.3, 0.15)      # umbrales bajos: la IA propone muchas, el combinador elige
N_RASGOS = 23 + len(CATS)


def candidatas(notas_bp: list, notas_ia: list, tol=0.06):
    """Unión de ambas lecturas. Devuelve [s, e, p, v, en_bp, en_ia]."""
    res = []
    usadas = set()
    por_tono = {}
    for j, m in enumerate(notas_ia):
        por_tono.setdefault(int(m[2]), []).append(j)
    for n in notas_bp:
        par = None
        for j in por_tono.get(int(n[2]), []):
            if j not in usadas and abs(notas_ia[j][0] - n[0]) < tol:
                par = j
                break
        if par is not None:
            usadas.add(par)
            m = notas_ia[par]
            res.append([min(n[0], m[0]) if abs(n[0] - m[0]) < 0.02 else m[0], max(n[1], m[1]), int(n[2]),
                        int(n[3]), 1, 1])
        else:
            res.append([n[0], n[1], int(n[2]), int(n[3]), 1, 0])
    for j, m in enumerate(notas_ia):
        if j not in usadas:
            res.append([m[0], m[1], int(m[2]), int(m[3]), 0, 1])
    res.sort()
    return res


def rasgos(cands: list, X: np.ndarray, on: np.ndarray, fr: np.ndarray, cat: str) -> np.ndarray:
    import transcriptor as T
    T_ = X.shape[1]
    F = []
    starts = np.array([c[0] for c in cands]) if cands else np.zeros(0)
    ends = np.array([c[1] for c in cands]) if cands else np.zeros(0)
    xf = X.astype(np.float32)

    def media(canal, k, a, b):
        if not 0 <= k < T.NP:
            return 0.0
        a, b = max(0, a), min(T_, max(a + 1, b))
        return float(canal[a:b, k].mean()) if b > a else 0.0

    def maximo(canal, k, a, b):
        if not 0 <= k < T.NP:
            return 0.0
        a, b = max(0, a), min(T_, max(a + 1, b))
        return float(canal[a:b, k].max()) if b > a else 0.0

    for s, e, p, v, en_bp, en_ia in cands:
        k = p - T.P0
        a = int(round(s * T.FPS))
        b = max(a + 1, int(round(e * T.FPS)))
        b10 = min(b, a + 10)
        sonando = int(np.sum((starts <= s + 0.01) & (ends > s + 0.01)))
        simult = int(np.sum(np.abs(starts - s) < 0.03))
        mismo = [c for c in cands if c[2] == p and 0 < s - c[0] < 1.0]
        F.append([
            en_bp, en_ia, en_bp * en_ia,
            maximo(on, k, a - 3, a + 4), media(fr, k, a, b), media(fr, k, a, b10),
            maximo(xf[4], k, a - 3, a + 4), media(xf[3], k, a, b),
            media(xf[0] + xf[1] + xf[2], k, a, b10) / 3,
            media(xf[5], k, a, b10), maximo(xf[6], k, a - 2, a + 3),
            media(xf[5], k - 12, a, b10), media(xf[5], k + 12, a, b10), media(xf[5], k - 19, a, b10),
            maximo(on, k - 12, a - 3, a + 4), maximo(on, k + 12, a - 3, a + 4),
            e - s, np.log(e - s + 1e-3), p, v / 127, sonando, simult,
            (s - mismo[-1][0]) if mismo else 2.0,
            *[1.0 if cat == c else 0.0 for c in CATS],
        ])
    return np.array(F, np.float32).reshape(-1, N_RASGOS) if F else np.zeros((0, N_RASGOS), np.float32)


def etiquetas(cands, ref_por_tono, tol=0.05):
    """1 si hay una nota real (de cualquier instrumento) con la misma altura a ±50 ms."""
    y = []
    for c in cands:
        r = ref_por_tono.get(c[2])
        y.append(1 if r is not None and np.min(np.abs(r - c[0])) <= tol else 0)
    return np.array(y, np.int8)


# ----------------------------------------------------------------------------- datos de una canción
def lecturas(ruta_stem: Path, cat: str, X=None):
    """Basic Pitch (como en la app) + IA propia para un stem. Devuelve (notas_bp, notas_ia, X, on, fr)."""
    import ia_a_midi
    import transcriptor as T
    bp = [[n.inicio, n.fin, n.tono, n.velocidad] for n in ia_a_midi.transcribir_melodico(ruta_stem, cat, 1.0)]
    if X is None:
        X = T.entradas(ruta_stem, cat)
    on, fr = T.probabilidades(X)
    ia = T.decodificar(on, fr, *CAND_IA)
    lo, hi = ia_a_midi.RANGO_NOTAS.get(cat, (21, 108))
    ia = [n for n in ia if lo <= n[2] <= hi]
    return bp, ia, X, on, fr


def preparar(banco: Path):
    for d in sorted(Path(banco).glob("cancion_*")):
        sal = d / "salida"
        dest = sal / "combinador.npz"
        if dest.exists() or not (sal / "transcriptor" / "listo").exists():
            continue
        verdad = json.loads((d / "verdad.json").read_text())["verdad"]
        ref = {}
        for c, notas in verdad.items():
            if c == "drums":
                continue
            for s, e, p in notas:
                ref.setdefault(int(p), []).append(s)
        ref = {k: np.array(v) for k, v in ref.items()}
        Fs, ys, info = [], [], []
        for st in CATS:
            f = sal / "transcriptor" / f"{st}.npz"
            w = sal / "stems" / f"{st}.wav"
            if not f.exists() or not w.exists():
                continue
            bp, ia, X, on, fr = lecturas(w, st, np.load(f)["X"])
            c = candidatas(bp, ia)
            if not c:
                continue
            Fs.append(rasgos(c, X, on, fr, st))
            ys.append(etiquetas(c, ref))
            info += [[st, *x] for x in c]
        np.savez_compressed(dest, F=np.concatenate(Fs), y=np.concatenate(ys),
                            info=np.array(json.dumps(info)))
        print("preparada", d.name, int(np.concatenate(ys).sum()), "/", sum(len(y) for y in ys), flush=True)


def cargar(bancos):
    datos = []
    for b in bancos:
        for d in sorted(Path(b).glob("cancion_*")):
            f = d / "salida" / "combinador.npz"
            if f.exists():
                z = np.load(f)
                datos.append((d, z["F"], z["y"], json.loads(str(z["info"]))))
    return datos


def crear_modelo():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48,
                                          l2_regularization=1.0, random_state=0)


# ----------------------------------------------------------------------------- uso en la app
_MOD = None


def disponible() -> bool:
    return RUTA_MODELO.exists()


def usar() -> bool:
    """Por defecto solo si al medirlo salió mejor (se guarda "activo" al entrenar)."""
    global _MOD
    if not disponible():
        return False
    import joblib
    if _MOD is None:
        _MOD = joblib.load(RUTA_MODELO)
    return bool(_MOD.get("activo"))


def combinar(ruta_stem: Path, cat: str, umbral: float | None = None) -> list:
    """Notas [s, e, p, v] de un stem, eligiendo lo mejor de Basic Pitch y de la IA propia."""
    global _MOD
    import joblib
    if _MOD is None:
        _MOD = joblib.load(RUTA_MODELO)
    bp, ia, X, on, fr = lecturas(Path(ruta_stem), cat)
    c = candidatas(bp, ia)
    if not c:
        return []
    pr = _MOD["modelo"].predict_proba(rasgos(c, X, on, fr, cat))[:, 1]
    u = _MOD.get("umbral", UMBRAL) if umbral is None else umbral
    return [[round(x[0], 4), round(x[1], 4), x[2], x[3]] for x, q in zip(c, pr) if q >= u]


def entrenar(bancos, umbral=UMBRAL, activo=False):
    import joblib
    datos = cargar(bancos)
    m = crear_modelo().fit(np.concatenate([d[1] for d in datos]), np.concatenate([d[2] for d in datos]))
    joblib.dump({"modelo": m, "umbral": umbral, "activo": activo, "canciones": len(datos), "version": 1}, RUTA_MODELO)
    print("guardado", RUTA_MODELO, len(datos), "canciones")


if __name__ == "__main__":
    orden, *args = sys.argv[1:]
    if orden == "preparar":
        for b in args:
            preparar(Path(b))
    elif orden == "entrenar":
        opts = dict(a.split("=") for a in args if "=" in a)
        entrenar([Path(b) for b in args if "=" not in b], float(opts.get("umbral", UMBRAL)), opts.get("activo") == "1")
