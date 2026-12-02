#!/usr/bin/env python3
"""
Reparto de notas por instrumento (IA).

Demucs separa por "familias" de sonido y con canciones hechas por IA se equivoca mucho:
un sintetizador de bajo acaba repartido entre "bass", "other" y "piano", una guitarra
acaba en "other"... El resultado es que una misma línea salta de pista en pista.

Este módulo mira cada nota con todo el contexto:
  - cuánto suena ese tono en CADA stem en ese momento (no solo en el que la detectó)
  - el timbre (MFCC) del stem de origen
  - el registro, la duración, la fuerza
  - la polifonía (¿es parte de un acorde? ¿la voz más grave? ¿la más aguda?)
  - el contexto de la línea (densidad, notas vecinas, salto con la nota anterior)
  - la posición en el compás
y un modelo aprendido (gradient boosting) decide a qué instrumento pertenece.

Después, `organizar` construye pistas ordenadas por papel musical:
  Voz · Melodía · Acordes · Arpegio/Guitarra · Piano · Bajo
cada una con el stem del que sale su sonido.

  python reparto.py entrenar banco1 [banco2 ...]
  python reparto.py medir banco [--umbral 0.5]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUTA_MODELO = BASE / "modelos" / "reparto.joblib"
CATS = ["bass", "piano", "guitar", "vocals", "other"]
SR = 22050


def cat(stem: str) -> str:
    b = stem.split("_")[0]
    return b if b in CATS or b == "drums" else "other"


# --------------------------------------------------------------------------- timbre
class Timbre:
    """MFCC + brillo del stem, para preguntar '¿cómo suena este stem en t?'."""
    HOP = 512

    def __init__(self, ruta: Path):
        import librosa
        y, _ = librosa.load(str(ruta), sr=SR, mono=True)
        m = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, hop_length=self.HOP)
        c = librosa.feature.spectral_centroid(y=y, sr=SR, hop_length=self.HOP)
        f = librosa.feature.spectral_flatness(y=y, hop_length=self.HOP)
        self.f = np.vstack([m, np.log(c + 1) , np.log(f + 1e-6)]).T  # (T, 15)

    def en(self, s: float, dur: float = 0.12) -> np.ndarray:
        a = int(s * SR / self.HOP)
        z = max(a + 1, int((s + dur) * SR / self.HOP))
        seg = self.f[a:z]
        return seg.mean(0) if len(seg) else np.zeros(self.f.shape[1])


def preparar_audio(stems: dict[str, Path]):
    """stems: {nombre_stem: ruta}. Devuelve evidencia (CQT) y timbre por categoría."""
    from corrector import Evidencia
    evid, timb = {}, {}
    for st, ruta in stems.items():
        c = cat(st)
        if c == "drums" or not Path(ruta).exists() or c in evid:
            continue
        evid[c] = Evidencia(Path(ruta))
        timb[c] = Timbre(Path(ruta))
    return evid, timb


# --------------------------------------------------------------------------- rasgos
def rasgos(notas: list, evid: dict, timb: dict, tempo: float) -> np.ndarray:
    """notas: lista de (s, e, p, v, cat_origen). Devuelve la matriz de rasgos."""
    if not notas:
        return np.zeros((0, 1))
    S = np.array([n[0] for n in notas]); E = np.array([n[1] for n in notas])
    Pt = np.array([n[2] for n in notas]); V = np.array([n[3] for n in notas], float)
    O = [n[4] for n in notas]
    orden = np.argsort(S)
    S_ord = S[orden]
    beat = 60.0 / max(40.0, tempo or 120.0)
    por_origen: dict[str, np.ndarray] = {}
    for c in set(O):
        idx = np.array([i for i in range(len(notas)) if O[i] == c])
        por_origen[c] = idx[np.argsort(S[idx])]
    filas = []
    for i, (s, e, p, v, o) in enumerate(notas):
        dur = max(0.01, e - s)
        # energía de este tono en cada stem
        en = [evid[c].energia(p, s, e) if c in evid else -120.0 for c in CATS]
        mx = max(en)
        rel = [x - mx for x in en]
        sal = evid[o].saliencia(p, s, e) if o in evid else -60.0
        oct_abajo = evid[o].energia(p - 12, s, e) - en[CATS.index(o)] if o in evid and p - 12 >= 24 else 0.0
        sube = evid[o].subida_tono(p, s) if o in evid else 0.0
        # polifonía en el instante de inicio (todas las pistas)
        a = np.searchsorted(S_ord, s - 8.0); z = np.searchsorted(S_ord, s + 0.03)
        cand = orden[a:z]
        sonando = cand[(E[cand] > s + 0.01)]
        juntas = cand[np.abs(S[cand] - s) <= 0.03]
        n_son = len(sonando); n_jun = len(juntas)
        mas_grave = Pt[sonando].min() if n_son else p
        mas_aguda = Pt[sonando].max() if n_son else p
        rango_j = np.sort(Pt[juntas]) if n_jun else np.array([p])
        rank = float(np.searchsorted(rango_j, p)) / max(1, n_jun - 1) if n_jun > 1 else 0.5
        # contexto dentro del mismo stem de origen
        io = por_origen[o]
        so = S[io]
        k = int(np.searchsorted(so, s))
        lo, hi = np.searchsorted(so, s - 2.0), np.searchsorted(so, s + 2.0)
        vec = io[lo:hi]
        dens = len(vec) / 4.0
        dur_med = float(np.median(E[vec] - S[vec])) if len(vec) else dur
        alt_med = float(np.median(Pt[vec])) if len(vec) else p
        prev = io[k - 1] if k - 1 >= 0 and io[k - 1] != i else (io[k - 2] if k - 2 >= 0 else None)
        sig = io[k + 1] if k + 1 < len(io) else None
        salto_a = abs(p - Pt[prev]) if prev is not None else 24
        hueco_a = s - E[prev] if prev is not None else 4.0
        salto_s = abs(Pt[sig] - p) if sig is not None else 24
        # misma nota en otras pistas a la vez
        fase = (s / beat) % 1.0
        fase4 = (s / beat) % 4.0 / 4.0
        tim = timb[o].en(s) if o in timb else np.zeros(15)
        filas.append([p, p % 12, np.log(dur), v, dur / beat, *en, *rel, sal, oct_abajo, sube,
                      n_son, n_jun, p - mas_grave, mas_aguda - p, rank, float(p == mas_grave), float(p == mas_aguda),
                      dens, np.log(max(0.01, dur_med)), p - alt_med, min(salto_a, 24), min(hueco_a, 4.0), min(salto_s, 24),
                      fase, fase4, *[float(o == c) for c in CATS], *tim])
    return np.nan_to_num(np.array(filas, dtype=np.float32), nan=0.0, posinf=0.0, neginf=-120.0)


# --------------------------------------------------------------------------- datos de entrenamiento
def notas_de_pistas(pistas: list) -> list:
    return [(n[0], n[1], int(n[2]), int(n[3]), cat(p["stem"])) for p in pistas if not p["bateria"]
            for n in p["notas"] if cat(p["stem"]) in CATS]


def etiquetas(notas: list, verdad: dict) -> np.ndarray:
    idx: dict[int, list] = {}
    for c, ns in verdad.items():
        if c in CATS:
            for n in ns:
                idx.setdefault(int(n[2]), []).append((n[0], c))
    y = []
    for s, e, p, v, o in notas:
        mejor, dm = None, 0.05
        for t, c in idx.get(p, []):
            d = abs(t - s)
            if d <= dm:
                mejor, dm = c, d
        y.append(mejor or "")
    return np.array(y)


def datos_de_cancion(d: Path, archivo="correccion.json"):
    sal = d / "salida"
    res = json.loads((sal / archivo).read_text())
    verdad = json.loads((d / "verdad.json").read_text())["verdad"]
    tempo = json.loads((sal / "resumen.json").read_text()).get("tempo", 120)
    stems = {p.stem: p for p in (sal / "stems").glob("*.wav")}
    evid, timb = preparar_audio(stems)
    notas = notas_de_pistas(res["pistas"])
    return rasgos(notas, evid, timb, tempo), etiquetas(notas, verdad), np.array([n[4] for n in notas])


def cargar_banco(banco: Path, cache=True):
    out = []
    for d in sorted(Path(banco).glob("cancion_*")):
        if not (d / "salida" / "correccion.json").exists():
            continue
        c = d / "salida" / "reparto_rasgos.npz"
        if cache and c.exists() and c.stat().st_mtime > (d / "salida" / "correccion.json").stat().st_mtime:
            z = np.load(c, allow_pickle=True)
            X, y, o = z["X"], z["y"], z["o"]
        else:
            X, y, o = datos_de_cancion(d)
            np.savez(c, X=X, y=y, o=o)
        out.append((d.name, X, y, o))
    return out


def entrenar(bancos: list[Path]):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    import joblib
    filas = [f for b in bancos for f in cargar_banco(b)]
    X = np.vstack([f[1] for f in filas]); y = np.concatenate([f[2] for f in filas])
    o = np.concatenate([f[3] for f in filas])
    g = np.concatenate([[k] * len(f[2]) for k, f in enumerate(filas)])
    m = y != ""
    X, y, o, g = X[m], y[m], o[m], g[m]
    print(f"{len(filas)} canciones, {len(y)} notas con instrumento conocido")
    print("  acierto del stem de Demucs:", round(float(np.mean(o == y)), 3))
    def nuevo():
        return HistGradientBoostingClassifier(max_iter=400, learning_rate=0.06, max_leaf_nodes=48,
                                              l2_regularization=1.0, class_weight="balanced", random_state=0)
    pred = np.empty(len(y), dtype=object)
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        pred[te] = nuevo().fit(X[tr], y[tr]).predict(X[te])
    print("  acierto del modelo (validación cruzada por canción):", round(float(np.mean(pred == y)), 3))
    mod = nuevo().fit(X, y)
    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump({"modelo": mod, "clases": list(mod.classes_), "version": 1}, RUTA_MODELO)
    print("Modelo guardado en", RUTA_MODELO)


def cargar_modelo():
    if not RUTA_MODELO.exists():
        return None
    import joblib
    try:
        return joblib.load(RUTA_MODELO)
    except Exception as e:  # versión de scikit-learn distinta, archivo dañado...
        print("No se pudo cargar el modelo de reparto:", e)
        return None


# --------------------------------------------------------------------------- decisión
UMBRAL = 0.50   # probabilidad mínima para mover una nota de stem (ajustado en dev)
MARGEN = 0.10   # ventaja mínima sobre el stem de origen


SUAVIZADO = None  # medido: suavizar baja la exactitud y los saltos reales entre capas son ~35 %


def suavizar(prob: np.ndarray, notas: list, escala=SUAVIZADO) -> np.ndarray:
    """Promedia la probabilidad de cada nota con las vecinas del mismo stem cercanas en
    tiempo y altura, para que una misma línea no salte de pista nota a nota."""
    if escala is None or not len(notas):
        return prob
    dt, dp = escala
    S = np.array([n[0] for n in notas]); Pt = np.array([n[2] for n in notas], float)
    O = np.array([n[4] for n in notas])
    out = np.empty_like(prob)
    for c in set(O):
        idx = np.where(O == c)[0]
        idx = idx[np.argsort(S[idx])]
        s = S[idx]
        for j, i in enumerate(idx):
            a, z = np.searchsorted(s, s[j] - 2 * dt), np.searchsorted(s, s[j] + 2 * dt)
            v = idx[a:z]
            w = np.exp(-((S[v] - S[i]) / dt) ** 2 - ((Pt[v] - Pt[i]) / dp) ** 2)
            out[i] = (w[:, None] * prob[v]).sum(0) / w.sum()
    return out


def decidir(prob: np.ndarray, clases: list, origen: np.ndarray, umbral=UMBRAL, margen=MARGEN,
            fija_voz: bool = True) -> np.ndarray:
    """Instrumento final de cada nota. Reglas de prudencia (pensadas para canciones reales):
      - la voz real la separa muy bien Demucs: nada entra en "voz" si no venía de ahí
        y lo que viene del stem de voz se queda en la voz
      - no se inventa un piano: solo si Demucs encontró notas en ese stem (bajo y
        rítmica sí se buscan siempre: Demucs a menudo los mezcla con "otros")
      - solo se mueve si el modelo está seguro y claramente por encima del origen
    """
    P = prob.copy()
    ci = {c: k for k, c in enumerate(clases)}
    if "vocals" in ci:
        P[origen != "vocals", ci["vocals"]] = 0.0
    n = len(origen)
    presentes = {c for c in set(origen) if np.sum(origen == c) >= max(10, 0.02 * n)} | {"other", "bass", "guitar"}
    for c, k in ci.items():
        if c not in presentes:
            P[:, k] = 0.0
    dest = np.array(clases)[P.argmax(1)]
    pmax = P.max(1)
    p_or = np.array([P[i, ci[o]] if o in ci else 0.0 for i, o in enumerate(origen)])
    mover = (pmax >= umbral) & (pmax - p_or >= margen)
    if fija_voz:
        mover &= origen != "vocals"
    return np.where(mover, dest, origen)


def reasignar(pistas: list, stems: dict, tempo: float, modelo=None, umbral=UMBRAL, margen=MARGEN,
              audio=None) -> np.ndarray | None:
    """Devuelve el instrumento final de cada nota melódica (en el orden de notas_de_pistas)."""
    modelo = modelo or cargar_modelo()
    notas = notas_de_pistas(pistas)
    if modelo is None or not notas:
        return None
    evid, timb = audio or preparar_audio(stems)
    X = rasgos(notas, evid, timb, tempo)
    prob = modelo["modelo"].predict_proba(X)
    return decidir(prob, modelo["clases"], np.array([n[4] for n in notas]), umbral, margen)


# --------------------------------------------------------------------------- pistas por papel
PAPELES = {
    # papel: (nombre, programa GM, categoría/stem para colores y exportación)
    "voz": ("Voz", 53, "vocals"),
    "melodia": ("Melodía", 81, "other"),
    "acordes": ("Acordes", 89, "other"),
    "guitarra": ("Guitarra", 27, "guitar"),
    "arpegio": ("Arpegio / rítmica", 28, "guitar"),
    "piano": ("Piano", 0, "piano"),
    "bajo": ("Bajo", 38, "bass"),
}
ORDEN_PAPELES = ["voz", "melodia", "acordes", "guitarra", "arpegio", "piano", "bajo"]


def _en_acorde(notas: list) -> np.ndarray:
    """True si la nota forma parte de un acorde: empieza con otras 2+ de la misma pista
    o suena larga junto a otras 2+."""
    if not notas:
        return np.zeros(0, bool)
    S = np.array([n[0] for n in notas]); E = np.array([n[1] for n in notas])
    res = np.zeros(len(notas), bool)
    for i, (s, e) in enumerate(zip(S, E)):
        juntas = np.sum(np.abs(S - s) <= 0.04)
        sonando = np.sum((S < s + 0.02) & (E > s + 0.05))
        res[i] = juntas >= 3 or (sonando >= 3 and e - s > 0.35)
    # suavizado: una nota suelta dentro de una zona de acordes es acorde (y al revés)
    orden = np.argsort(S)
    r = res[orden].astype(float)
    if len(r) >= 5:
        from scipy.ndimage import uniform_filter1d
        r = uniform_filter1d(r, size=5, mode="nearest") > 0.5
        res[orden] = r
    return res


def organizar(notas: list, destino: np.ndarray) -> list[dict]:
    """notas: (s, e, p, v, origen, extra). destino: instrumento final de cada una.
    Devuelve pistas [{papel, nombre, programa, stem, fuente, idx}] ordenadas."""
    grupos: dict[str, list[int]] = {}
    for i, c in enumerate(destino):
        grupos.setdefault(str(c), []).append(i)
    papeles: dict[str, list[int]] = {}
    for c, idx in grupos.items():
        if c == "vocals":
            papeles.setdefault("voz", []).extend(idx)
        elif c == "bass":
            papeles.setdefault("bajo", []).extend(idx)
        elif c == "piano":
            papeles.setdefault("piano", []).extend(idx)
        elif c == "guitar":
            de_guitarra = np.mean([notas[i][4] == "guitar" for i in idx])
            papeles.setdefault("guitarra" if de_guitarra >= 0.5 else "arpegio", []).extend(idx)
        else:
            sub = [notas[i] for i in idx]
            acorde = _en_acorde(sub)
            a = [i for i, k in zip(idx, acorde) if k]
            m = [i for i, k in zip(idx, acorde) if not k]
            if len(a) >= 30 and len(m) >= 30 and min(len(a), len(m)) >= 0.12 * len(idx):
                papeles.setdefault("acordes", []).extend(a)
                papeles.setdefault("melodia", []).extend(m)
            else:
                papeles.setdefault("acordes" if len(a) > len(m) else "melodia", []).extend(idx)
    out = []
    for pap in ORDEN_PAPELES:
        idx = papeles.get(pap)
        if not idx:
            continue
        nombre, prog, stem = PAPELES[pap]
        origenes = [notas[i][4] for i in idx]
        fuente = max(set(origenes), key=origenes.count)
        out.append({"papel": pap, "nombre": nombre, "programa": prog, "stem": stem, "fuente": fuente,
                    "idx": sorted(idx, key=lambda i: (notas[i][0], notas[i][2]))})
    return out


def reconstruir(pistas: list, P: list, salida: Path, tempo: float, evid_stems: dict | None = None,
                modelo=None, umbral=UMBRAL, margen=MARGEN):
    """Usado por el corrector. pistas: las originales; P: notas de trabajo (corrector.N) por pista.
    Devuelve (nuevas_pistas, notas_por_pista, mapa_pista_vieja->nueva) o None si no hay modelo."""
    modelo = modelo or cargar_modelo()
    if modelo is None:
        return None
    salida = Path(salida)
    mel = [i for i, p in enumerate(pistas) if not p["bateria"] and cat(p["stem"]) in CATS]
    vivas = [(n, cat(pistas[i]["stem"])) for i in mel for n in P[i] if not n.borrada]
    if len(vivas) < 20:
        return None
    # audio por categoría (se reutiliza la evidencia del corrector)
    evid, timb = {}, {}
    for st in {pistas[i]["stem"] for i in mel}:
        c = cat(st)
        if c in evid:
            continue
        ruta = salida / "stems" / f"{st}.wav"
        if evid_stems and st in evid_stems:
            evid[c] = evid_stems[st]
        elif ruta.exists():
            from corrector import Evidencia
            evid[c] = Evidencia(ruta)
        if ruta.exists():
            timb[c] = Timbre(ruta)
    notas = [(n.s, n.e, n.p, n.v, c) for n, c in vivas]
    X = rasgos(notas, evid, timb, tempo)
    prob = suavizar(modelo["modelo"].predict_proba(X), notas, SUAVIZADO)
    origen = np.array([c for _, c in vivas])
    destino = decidir(prob, modelo["clases"], origen, umbral, margen)
    nuevas = organizar(notas, destino)
    # stem real de cada categoría (para el audio de los sonidos)
    stem_de = {}
    for i in mel:
        stem_de.setdefault(cat(pistas[i]["stem"]), pistas[i]["stem"])
    out_p, out_n = [], []
    nueva_de_nota = {}
    for k, t in enumerate(nuevas):
        ns, vistos = [], {}
        for i in t["idx"]:
            n = vivas[i][0]
            u = vistos.get(n.p)
            if u is not None and abs(n.s - u.s) < 0.03:  # la misma nota venía de dos stems
                if n.v > u.v:
                    u.v = n.v
                u.e = max(u.e, n.e)
                nueva_de_nota[id(n)] = k
                continue
            vistos[n.p] = n
            ns.append(n)
            nueva_de_nota[id(n)] = k
        origenes = [vivas[i][1] for i in t["idx"]]
        out_p.append({"stem": stem_de.get(t["stem"], t["stem"]) if t["stem"] in stem_de else t["stem"],
                      "nombre": t["nombre"], "programa": t["programa"], "bateria": False, "papel": t["papel"],
                      "fuente": stem_de.get(t["fuente"], t["fuente"]),
                      "movidas": int(sum(1 for i in t["idx"] if vivas[i][1] != t["stem"]))})
        out_n.append(ns)
    # la batería y lo que no se toca se queda igual, al final
    for i, p in enumerate(pistas):
        if i not in mel:
            out_p.append(dict(p))
            out_n.append([n for n in P[i] if not n.borrada])
            for n in P[i]:
                nueva_de_nota[id(n)] = len(out_p) - 1
    # pista vieja -> nueva más frecuente (para los cambios de notas borradas)
    mapa = {}
    for i in range(len(pistas)):
        destinos = [nueva_de_nota[id(n)] for n in P[i] if id(n) in nueva_de_nota]
        mapa[i] = max(set(destinos), key=destinos.count) if destinos else 0
    return out_p, out_n, mapa, nueva_de_nota


# --------------------------------------------------------------------------- medir
SUAVES = [None]


def medir(banco: Path, umbrales=(UMBRAL,), margenes=(MARGEN,)):
    """F1 por instrumento con y sin reparto, sobre las correcciones ya hechas."""
    sys.path.insert(0, str(BASE / "pruebas"))
    from evaluar import f1_notas
    import joblib
    modelo = cargar_modelo()
    filas = cargar_banco(banco)
    res = {}
    for d, (nombre, X, y, o) in zip(sorted(Path(banco).glob("cancion_*")), filas):
        dd = Path(banco) / nombre
        verdad = json.loads((dd / "verdad.json").read_text())["verdad"]
        notas = notas_de_pistas(json.loads((dd / "salida" / "correccion.json").read_text())["pistas"])
        prob = modelo["modelo"].predict_proba(X) if len(X) else None
        configs = [("sin reparto", None, None, None)] + [(f"u{u} m{m} s{sv}", u, m, sv) for u in umbrales
                                                          for m in margenes for sv in SUAVES]
        for nom, u, m, sv in configs:
            pr = suavizar(prob, notas, sv) if prob is not None and sv else prob
            dest = o if u is None or prob is None else decidir(pr, modelo["clases"], o, u, m)
            r = res.setdefault(nom, {c: [] for c in CATS + ["orden"]})
            for c in CATS:
                if c in verdad:
                    est = [n[:3] for n, k in zip(notas, dest) if k == c]
                    r[c].append(f1_notas(est, verdad[c])[2])
            ok = y != ""
            r["orden"].append(float(np.mean(dest[ok] == y[ok])) if ok.any() else 0)
            ev = sorted(zip([n[0] for n in notas], dest, o))
            r.setdefault("saltos", []).append(np.mean([a[1] != b[1] for a, b in zip(ev, ev[1:]) if a[2] == b[2]]))
    cols = CATS + ["orden", "saltos"]
    print(f"{'config':24}" + "".join(f"{c:>8}" for c in cols))
    for nom, r in res.items():
        print(f"{nom:24}" + "".join(f"{np.mean(r[c]):8.3f}" if r.get(c) else f"{'-':>8}" for c in cols))
    return res


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "entrenar":
        entrenar([Path(x) for x in sys.argv[2:]])
    elif len(sys.argv) > 2 and sys.argv[1] == "medir":
        us = [float(x) for x in sys.argv[sys.argv.index("--umbral") + 1].split(",")] if "--umbral" in sys.argv else [UMBRAL]
        ms = [float(x) for x in sys.argv[sys.argv.index("--margen") + 1].split(",")] if "--margen" in sys.argv else [MARGEN]
        if "--suave" in sys.argv:
            SUAVES[:] = [None if x == "no" else tuple(float(v) for v in x.split("/"))
                         for x in sys.argv[sys.argv.index("--suave") + 1].split(",")]
        medir(Path(sys.argv[2]), us, ms)
    else:
        print(__doc__)
