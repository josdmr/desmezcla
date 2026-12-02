#!/usr/bin/env python3
"""
modelo_notas.py - Modelo aprendido que decide qué hacer con cada nota transcrita.

Para cada nota calcula ~45 medidas del audio y del contexto musical y un modelo de
gradient boosting (entrenado con canciones cuya partitura se conoce) decide:

    0 = mantener   1 = borrar   2 = bajar una octava   3 = subir una octava

Entrenamiento:   python modelo_notas.py entrenar carpeta_banco_entreno
El modelo se guarda en modelos/notas.joblib y el corrector lo usa si existe.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUTA_MODELO = BASE / "modelos" / "notas.joblib"
RUTA_ESTILO = BASE / "modelos" / "notas_electronica.joblib"   # corrector del estilo «Electrónica hecha en FL»
STEMS = ["bass", "piano", "guitar", "vocals", "other"]
CLASES = ["mantener", "borrar", "bajar", "subir"]
INTERVALOS_ABAJO = [12, 19, 24, 28, 31]


def _energia_db(ev, p, s, e, dur_max=0.3):
    return ev.energia_rango(p, s, e, dur_max)


def caracteristicas(notas: list[dict], evid: dict, tonalidad: set[int] | None = None) -> np.ndarray:
    """notas: dicts con s, e, p, v, stem. evid: stem -> Evidencia."""
    por_stem: dict[str, list[dict]] = {}
    for n in notas:
        por_stem.setdefault(n["stem"], []).append(n)
    for lst in por_stem.values():
        lst.sort(key=lambda n: n["s"])
    filas = []
    for n in notas:
        st, p, s, e, v = n["stem"], n["p"], n["s"], n["e"], n["v"]
        ev = evid.get(st)
        base = st.split("_")[0]
        f = [float(base == x) for x in STEMS]
        dur = max(0.01, e - s)
        f += [p, np.log(dur), v / 127]
        if ev is None:                    # sin el audio del stem: las medidas de audio a 0 (mismo número de columnas)
            f += [0.0] * (22 + 2 * len(INTERVALOS_ABAJO))
            filas.append(f)
            continue
        E = lambda q, a=s, b=e: ev.energia_rango(q, a, b, 0.3)
        e0 = E(p)
        f += [e0, ev.saliencia(p, s, e)]
        for d in (-24, -19, -12, -7, -1, 1, 7, 12, 19, 24):
            f.append(E(p + d) - e0)
        # energía de la propia nota después del ataque (sostiene o se apaga)
        f.append(ev.energia_rango(p, s + 0.15, e, 0.4) - e0 if dur > 0.2 else 0.0)
        # subida de energía en el ataque: en su tono y en total
        f.append(ev.subida_tono(p, s))
        f.append(ev.subida_energia(s))
        # contexto dentro del mismo stem
        vecinas = [m for m in por_stem[st] if m is not n and m["s"] < e and m["e"] > s]
        simult = [m for m in vecinas if abs(m["s"] - s) < 0.06]
        f.append(len(vecinas))
        f.append(sum(1 for m in vecinas if m["p"] < p))
        for d in INTERVALOS_ABAJO:
            base = [m for m in vecinas if m["p"] == p - d]
            f.append(float(bool(base)))
            f.append(max((m["v"] - v for m in base), default=0) / 127)
        f.append(float(any(m["p"] == p + 12 for m in simult)))
        f.append(float(any(m["p"] == p + 19 for m in simult)))
        # duplicado en otro stem y energía de este tono en los otros stems
        otros = [x for x in STEMS if x != st and x in evid]
        f.append(float(any(m["p"] == p and abs(m["s"] - s) < 0.05
                           for o in otros for m in por_stem.get(o, []))))
        f.append(max((evid[o].energia_rango(p, s, e, 0.3) for o in otros), default=-120) - e0)
        # armonía
        f.append(float(tonalidad is not None and p % 12 in tonalidad))
        filas.append(f)
    return np.nan_to_num(np.array(filas, dtype=float), nan=0.0, posinf=0.0, neginf=-120.0)


def medidas_ritmo(notas: list[dict], tempo: float) -> np.ndarray:
    """Medidas para el sidechain y los re-ataques de la música electrónica: hueco y duración de la nota igual
    anterior (mismo stem y altura), cuántas veces se atacó en los últimos 2 s y fase dentro del pulso."""
    beat = 60.0 / max(30.0, float(tempo or 120))
    por: dict = {}
    for i, n in enumerate(notas):
        por.setdefault((n["stem"], n["p"]), []).append(i)
    F = np.zeros((len(notas), 6))
    for idx in por.values():
        idx = sorted(idx, key=lambda i: notas[i]["s"])
        for a, i in enumerate(idx):
            n = notas[i]
            if a:
                q = notas[idx[a - 1]]
                F[i, 0] = min(2.0, n["s"] - q["e"])
                F[i, 1] = min(4.0, q["e"] - q["s"])
            else:
                F[i, 0] = 2.0
            F[i, 2] = sum(1 for j in idx[max(0, a - 12):a] if n["s"] - notas[j]["s"] < 2.0)
    for i, n in enumerate(notas):
        f = (n["s"] / beat) % 1.0
        F[i, 3] = np.sin(2 * np.pi * f)
        F[i, 4] = np.cos(2 * np.pi * f)
        F[i, 5] = float(((n["s"] / beat) % 0.25 < 0.04) or ((n["s"] / beat) % 0.25 > 0.21))
    return F


def caracteristicas_estilo(notas: list[dict], evid: dict, tonalidad, tempo: float) -> np.ndarray:
    return np.hstack([caracteristicas(notas, evid, tonalidad), medidas_ritmo(notas, tempo)])


def etiquetas(notas: list[dict], ref: list, tol=0.05) -> np.ndarray:
    """Etiqueta cada nota estimada comparando con la partitura real."""
    ref = sorted(ref, key=lambda r: r[0])
    on = np.array([r[0] for r in ref]) if ref else np.zeros(0)
    usados = set()
    y = np.ones(len(notas), dtype=int)  # borrar por defecto
    orden = sorted(range(len(notas)), key=lambda i: -notas[i]["v"])
    def buscar(p, s):
        if not on.size:
            return None
        a, b = np.searchsorted(on, s - tol), np.searchsorted(on, s + tol, "right")
        mejor = None
        for j in range(a, b):
            if j not in usados and ref[j][2] == p and (mejor is None or abs(on[j] - s) < abs(on[mejor] - s)):
                mejor = j
        return mejor
    # primero las notas correctas
    for i in orden:
        j = buscar(notas[i]["p"], notas[i]["s"])
        if j is not None:
            usados.add(j)
            y[i] = 0
    # luego las que serían correctas una octava más abajo/arriba
    for i in orden:
        if y[i] == 0:
            continue
        for d, clase in ((-12, 2), (12, 3)):
            j = buscar(notas[i]["p"] + d, notas[i]["s"])
            if j is not None:
                usados.add(j)
                y[i] = clase
                break
    # octavas que faltan: hay una nota real una octava abajo/arriba que nadie detectó
    abajo = np.zeros(len(notas), dtype=int)
    arriba = np.zeros(len(notas), dtype=int)
    for i in orden:
        if y[i] == 1:
            continue
        p_final = notas[i]["p"] + {0: 0, 2: -12, 3: 12}[y[i]]
        for d, arr in ((-12, abajo), (12, arriba)):
            j = buscar(p_final + d, notas[i]["s"])
            if j is not None:
                usados.add(j)
                arr[i] = 1
    return y, abajo, arriba


RUTA_PERSONAL: Path | None = None   # modelo que aprendió de tus ediciones (lo pone la app: Centro de aprendizaje)


def velocidad_musical(notas: list[dict], stems_dir: Path) -> np.ndarray:
    """Velocity musical (motor de velocity, velocidad.py) de cada nota, a partir del audio de su stem.
    Sin motor o sin audio: la de decisión (así la columna nunca queda vacía)."""
    vm = np.array([float(n["v"]) for n in notas])
    try:
        import velocidad
        if not velocidad.disponible():
            return vm
        import librosa
        por: dict = {}
        for k, n in enumerate(notas):
            por.setdefault(n["stem"], []).append(k)
        for st, idx in por.items():
            w = Path(stems_dir) / f"{st}.wav"
            if not w.exists():
                continue
            y, _ = librosa.load(str(w), sr=velocidad.SR, mono=True)
            vs = velocidad.predecir([[notas[k]["s"], notas[k]["e"], notas[k]["p"]] for k in idx], y, velocidad.SR,
                                    velocidad._cat(st)) or []
            for k, v in zip(idx, vs):
                vm[k] = v
    except Exception as e:  # noqa: BLE001
        print("      Aviso: velocity musical no disponible para el modelo de notas:", e)
    return vm


def columnas_velocidad(notas: list[dict], vm: np.ndarray) -> np.ndarray:
    """3.14: la velocity musical como DATO PROPIO del modelo (no sustituye a la de decisión): su valor y su nivel
    relativo a la mediana de su stem (una nota mucho más floja que las de su instrumento es sospechosa)."""
    rel = np.zeros(len(notas))
    por: dict = {}
    for k, n in enumerate(notas):
        por.setdefault(n["stem"], []).append(k)
    for idx in por.values():
        rel[idx] = vm[idx] - np.median(vm[idx])
    return np.stack([vm / 127, rel / 127], axis=1) if len(notas) else np.zeros((0, 2))


def medidas_modelo(modelo: dict | None, notas: list[dict], evid: dict, tonalidad, stems_dir: Path | None) -> np.ndarray:
    """Medidas que espera ESTE modelo: las de siempre y, si se entrenó con ellas, las de velocity musical."""
    X = caracteristicas(notas, evid, tonalidad)
    if modelo and modelo.get("vel_musical") and stems_dir is not None:
        X = np.hstack([X, columnas_velocidad(notas, velocidad_musical(notas, stems_dir))])
    return X


def cargar_modelo(personal: bool = True):
    import os
    ruta = Path(os.environ.get("DESMEZCLA_MODELO_NOTAS") or RUTA_MODELO)   # para medir un modelo candidato
    if not ruta.exists():
        return None
    import joblib
    m = joblib.load(ruta)
    if personal and RUTA_PERSONAL is not None and Path(RUTA_PERSONAL).exists():
        try:
            m = {**m, "personal": joblib.load(RUTA_PERSONAL)}
        except Exception:   # noqa: BLE001 - un archivo personal dañado no debe romper la corrección
            pass
    return m


def predecir(modelo: dict, X: np.ndarray) -> np.ndarray:
    """Probabilidades [mantener, borrar, bajar, subir]. Con modelo personal: este decide usando las medidas de
    la nota + la opinión del modelo base (así aprende tus criterios sin olvidar lo general)."""
    P = modelo["modelo"].predict_proba(X)
    per = modelo.get("personal")
    if per is None or not len(X):
        return P
    Q = np.zeros_like(P)
    n_x = per["modelo"].n_features_in_ - P.shape[1]      # el personal usa las medidas de siempre (sin columnas nuevas)
    Q[:, per["clases"]] = per["modelo"].predict_proba(np.hstack([X[:, :n_x], P]))
    # el personal aprendió con las notas que el modelo base deja pasar: solo decide sobre esas
    oc = np.maximum(P[:, 2], P[:, 3])
    base_cambia = (P[:, 1] >= 0.85) | (oc >= 0.70)
    Q[base_cambia] = P[base_cambia]
    return Q


# ----------------------------------------------------------------------------- entrenamiento
def datos_de_cancion(d: Path):
    import corrector
    sal = d / "salida"
    verdad = json.loads((d / "verdad.json").read_text())["verdad"]
    # notas tras la limpieza y la división de repetidas (lo que verá el modelo)
    solo = {k: False for k in corrector.OPCIONES_POR_DEFECTO}
    solo.update({"limpieza": True, "faltantes": False, "cuantizar": 0.0, "modelo": False, "reparto": False, "perfil": "mezcla"})
    c = corrector.corregir(sal, solo, audio_mezcla=d / "mezcla.wav", silencioso=True)
    notas = [{"s": n[0], "e": n[1], "p": n[2], "v": n[3], "stem": p["stem"]}
             for p in c["pistas"] if not p["bateria"] for n in p["notas"]]
    evid = {st: corrector.Evidencia(sal / "stems" / f"{st}.wav") for st in STEMS if (sal / "stems" / f"{st}.wav").exists()}
    X = caracteristicas(notas, evid, set(c["tonalidad"]["escala"]))
    ref = [r for k, v in verdad.items() if k != "drums" for r in v]
    y, abajo, arriba = etiquetas(notas, ref)
    return X, y, abajo, arriba


def entrenar(carpetas: list[Path]):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold

    Xs, ys, gs, As, Us = [], [], [], [], []
    canciones = sorted(d for c in carpetas for d in c.glob("cancion_*") if (d / "salida" / "resumen.json").exists())
    for k, d in enumerate(canciones):
        X, y, ab, ar = datos_de_cancion(d)
        Xs.append(X); ys.append(y); gs.append(np.full(len(y), k)); As.append(ab); Us.append(ar)
        print(f"  {d.name}: {len(y)} notas  {np.bincount(y, minlength=4)}", flush=True)
    X, y, g = np.vstack(Xs), np.concatenate(ys), np.concatenate(gs)
    A, U = np.concatenate(As), np.concatenate(Us)
    print("Total:", len(y), dict(zip(CLASES, np.bincount(y, minlength=4))))

    def nuevo():
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                              l2_regularization=1.0, class_weight=None, random_state=0)
    # validación cruzada por canciones para elegir umbrales sin mirar el banco de prueba
    proba = np.zeros((len(y), 4))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        m = nuevo().fit(X[tr], y[tr])
        proba[te] = m.predict_proba(X[te])
    mejor = None
    for tb in np.arange(0.30, 0.81, 0.05):
        for to in np.arange(0.30, 0.81, 0.05):
            f = f1_simulado(y, proba, tb, to)
            if mejor is None or f > mejor[0]:
                mejor = (f, tb, to)
    base = f1_simulado(y, np.tile([1, 0, 0, 0], (len(y), 1)), 2, 2)
    print(f"F1 validación cruzada: sin modelo {base:.3f} -> con modelo {mejor[0]:.3f} "
          f"(umbral borrar {mejor[1]:.2f}, octava {mejor[2]:.2f})")
    modelo = nuevo().fit(X, y)
    # modelos para añadir la octava que falta (solo sobre notas que se quedan)
    extra = {}
    for nombre, lab in (("añadir_abajo", A), ("añadir_arriba", U)):
        if lab.sum() < 30:
            continue
        from sklearn.ensemble import HistGradientBoostingClassifier as H
        pr = np.zeros(len(lab))
        for tr, te in GroupKFold(n_splits=5).split(X, lab, g):
            pr[te] = H(max_iter=300, learning_rate=0.06, random_state=0).fit(X[tr], lab[tr]).predict_proba(X[te])[:, 1]
        # umbral: precisión de lo añadido >= 0.6 (así sube el F1 sin meter ruido)
        umbral = 0.95
        for u in np.arange(0.3, 0.96, 0.05):
            sel = pr >= u
            if sel.sum() >= 10 and lab[sel].mean() >= 0.6:
                umbral = float(u)
                break
        sel = pr >= umbral
        print(f"  {nombre}: {lab.sum()} casos, umbral {umbral:.2f}, añadiría {sel.sum()} con precisión "
              f"{lab[sel].mean() if sel.any() else 0:.2f}")
        extra[nombre] = (H(max_iter=300, learning_rate=0.06, random_state=0).fit(X, lab), umbral)
    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump({"modelo": modelo, "umbral_borrar": float(mejor[1]), "umbral_octava": float(mejor[2]),
                 "f1_cv": float(mejor[0]), "extra": extra}, RUTA_MODELO)
    print("Modelo guardado en", RUTA_MODELO)


def f1_simulado(y, proba, tb, to):
    """F1 aproximado si se aplican las decisiones (las notas movidas cuentan como aciertos si y==clase)."""
    dec = np.zeros(len(y), dtype=int)
    dec[proba[:, 1] >= tb] = 1
    oc = np.maximum(proba[:, 2], proba[:, 3])
    mover = (oc >= to) & (oc > proba[:, 1])
    dec[mover] = np.where(proba[mover, 2] >= proba[mover, 3], 2, 3)
    quedan = dec != 1
    tp = np.sum(quedan & (dec == np.where(y == 0, 0, y)) & (y != 1))
    tp = np.sum((dec == 0) & (y == 0)) + np.sum((dec == 2) & (y == 2)) + np.sum((dec == 3) & (y == 3))
    n_est = np.sum(quedan)
    n_ref = np.sum(y != 1)  # aproximación: referencias alcanzables
    p = tp / n_est if n_est else 0
    r = tp / n_ref if n_ref else 0
    return 2 * p * r / (p + r) if p + r else 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "entrenar":
        entrenar([Path(x) for x in sys.argv[2:]])
    else:
        print(__doc__)
