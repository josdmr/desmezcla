#!/usr/bin/env python3
"""
bateria_ia.py - Transcripción de batería con un modelo aprendido.

1. Detecta TODOS los golpes candidatos del stem de batería (umbral bajo, por bandas).
2. Para cada golpe calcula su "huella" espectral (bandas mel antes/durante/después).
3. Un clasificador por pieza decide qué suena en ese golpe (pueden ser varias a la vez):
   bombo, caja, hi-hat cerrado, hi-hat abierto, platos, toms.

Entrenar:  python bateria_ia.py generar carpeta --n 80     (patrones con 7 kits distintos)
           python bateria_ia.py entrenar carpeta
El modelo se guarda en modelos/bateria.joblib; ia_a_midi.py lo usa si existe.
"""
from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUTA_MODELO = BASE / "modelos" / "bateria.joblib"
SR = 22050
HOP = 128
PIEZAS = ["bombo", "caja", "hh_cerrado", "hh_abierto", "plato", "tom"]
GM = {"bombo": 36, "caja": 38, "hh_cerrado": 42, "hh_abierto": 46, "plato": 49, "tom": 45}
GRUPO = {35: "bombo", 36: "bombo", 37: "caja", 38: "caja", 39: "caja", 40: "caja",
         42: "hh_cerrado", 44: "hh_cerrado", 46: "hh_abierto",
         49: "plato", 51: "plato", 52: "plato", 53: "plato", 55: "plato", 57: "plato", 59: "plato",
         41: "tom", 43: "tom", 45: "tom", 47: "tom", 48: "tom", 50: "tom"}
KITS = [0, 8, 16, 24, 25, 32, 40]


# ----------------------------------------------------------------------------- análisis
def analizar(y: np.ndarray):
    import librosa
    M = librosa.feature.melspectrogram(y=y, sr=SR, n_fft=1024, hop_length=HOP, n_mels=48, fmin=30, fmax=11000)
    L = librosa.power_to_db(M, ref=np.max(M) + 1e-12)
    return L


def candidatos(y: np.ndarray, L: np.ndarray) -> np.ndarray:
    """Golpes candidatos: unión de detectores por banda con umbral bajo."""
    import librosa
    marcos = []
    bandas = [(0, 10), (10, 28), (28, 48), (0, 48)]
    for a, b in bandas:
        flujo = np.maximum(0, np.diff(L[a:b], axis=1, prepend=L[a:b, :1])).mean(0)
        on = librosa.onset.onset_detect(onset_envelope=flujo, sr=SR, hop_length=HOP, units="frames",
                                        backtrack=False, delta=0.03, wait=4, pre_max=3, post_max=3)
        marcos.extend(on.tolist())
    marcos = sorted(set(marcos))
    unidos = []
    for f in marcos:  # une candidatos a menos de 25 ms
        if unidos and f - unidos[-1] < int(0.025 * SR / HOP):
            continue
        unidos.append(f)
    return np.array(unidos, dtype=int)


def huella(L: np.ndarray, f: int) -> np.ndarray:
    n = L.shape[1]
    def media(a, b):
        a, b = max(0, a), min(n, b)
        return L[:, a:b].mean(1) if b > a else np.full(L.shape[0], -80.0)
    antes = media(f - 4, f)
    pico = media(f, f + 4)          # 0-23 ms
    cuerpo = media(f + 4, f + 14)   # 23-80 ms
    cola = media(f + 14, f + 40)    # 80-230 ms
    larga = media(f + 40, f + 90)   # 230-520 ms
    def reducir(v):  # 48 mel -> 16 bandas
        return v.reshape(16, 3).mean(1)
    sub = pico - antes
    return np.concatenate([reducir(pico), reducir(sub), reducir(cuerpo - pico), reducir(cola - pico),
                           reducir(larga - pico), [pico.max(), sub.max(), sub.mean()]])


def transcribir(ruta: Path, modelo=None):
    """Devuelve lista de (tiempo, nota_GM, velocidad)."""
    import librosa
    modelo = modelo or cargar_modelo()
    y, _ = librosa.load(str(ruta), sr=SR, mono=True)
    L = analizar(y)
    cand = candidatos(y, L)
    if not len(cand):
        return []
    X = np.array([huella(L, f) for f in cand])
    res = []
    for pieza in PIEZAS:
        m = modelo["piezas"].get(pieza)
        if m is None:
            continue
        pr = m.predict_proba(X)[:, 1]
        u = modelo["umbrales"].get(pieza, 0.5)
        for f, p, x in zip(cand, pr, X):
            if p >= u:
                vel = int(np.clip(40 + (x[-3] + 40) * 2.2, 20, 127))
                res.append((float(f * HOP / SR), GM[pieza], vel))
    res.sort()
    return res


def cargar_modelo():
    if not RUTA_MODELO.exists():
        return None
    import joblib
    return joblib.load(RUTA_MODELO)


# ----------------------------------------------------------------------------- datos de entrenamiento
def generar(carpeta: Path, n: int, sf2="/usr/share/sounds/sf2/FluidR3_GM.sf2", inicio=0):
    import pretty_midi
    import soundfile as sf
    carpeta.mkdir(parents=True, exist_ok=True)
    for i in range(inicio, inicio + n):
        rng = np.random.default_rng(5000 + i)
        random.seed(5000 + i)
        tempo = float(rng.integers(70, 175))
        beat = 60 / tempo
        kit = KITS[i % len(KITS)]
        pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        ins = pretty_midi.Instrument(program=kit, is_drum=True)
        golpes = []
        for c in range(8):
            t0 = c * 4 * beat
            sub = random.choice([2, 4])
            bombo = random.choice([[0, 2], [0, 1.5, 2], [0, 2.5, 3], [0, 1, 2, 3], [0, 0.75, 2, 2.5]])
            caja = random.choice([[1, 3], [1, 3, 3.75], [2], [1, 2.5, 3]])
            for o in bombo:
                golpes.append((t0 + o * beat, random.choice([36, 35]), rng.normal(100, 15)))
            for o in caja:
                golpes.append((t0 + o * beat, random.choice([38, 38, 40, 37]), rng.normal(95, 18)))
            hat = random.choice([42, 42, 44, 51])
            for k in range(4 * sub):
                if rng.random() < 0.9:
                    p = 46 if (rng.random() < 0.12 and hat != 51) else hat
                    golpes.append((t0 + k * beat / sub, p, rng.normal(72, 20)))
            if c % 4 == 0 or rng.random() < 0.15:
                golpes.append((t0, random.choice([49, 57, 52, 55]), rng.normal(105, 10)))
            if c % 4 == 3 and rng.random() < 0.7:  # redoble de toms
                for k, p in enumerate(random.sample([50, 48, 47, 45, 43, 41], 4)):
                    golpes.append((t0 + (3 + k / 4) * beat, p, rng.normal(100, 12)))
        for t, p, v in golpes:
            t = max(0.0, t + rng.normal(0, 0.004))
            ins.notes.append(pretty_midi.Note(int(np.clip(v, 15, 127)), int(p), t, t + 0.1))
        pm.instruments.append(ins)
        d = carpeta / f"bat_{i:03d}"
        d.mkdir(exist_ok=True)
        pm.write(str(d / "bateria.mid"))
        subprocess.run(["fluidsynth", "-ni", "-g", "0.7", "-r", str(SR), "-F", str(d / "seco.wav"), sf2,
                        str(d / "bateria.mid")], check=True, capture_output=True)
        # simula lo que deja la separación: un poco de otros instrumentos y ruido
        y, _ = sf.read(str(d / "seco.wav"))
        y = y.mean(1) if y.ndim > 1 else y
        t = np.arange(len(y)) / SR
        resto = 0.02 * rng.random() * np.sin(2 * np.pi * rng.uniform(50, 120) * t) + \
            0.004 * rng.random() * rng.standard_normal(len(y))
        sf.write(str(d / "drums.wav"), (y + resto).astype(np.float32), SR)
        (d / "verdad.json").write_text(json.dumps([[n.start, n.pitch] for n in ins.notes]))
    print("generados", n)


def datos(d: Path, verdad: list, ruta_audio: Path, tol=0.03):
    import librosa
    y, _ = librosa.load(str(ruta_audio), sr=SR, mono=True)
    L = analizar(y)
    cand = candidatos(y, L)
    X = np.array([huella(L, f) for f in cand]) if len(cand) else np.zeros((0, 83))
    t = cand * HOP / SR
    Y = np.zeros((len(cand), len(PIEZAS)), dtype=int)
    for s, p in verdad:
        g = GRUPO.get(p)
        if g is None or not len(t):
            continue
        j = np.argmin(np.abs(t - s))
        if abs(t[j] - s) <= tol:
            Y[j, PIEZAS.index(g)] = 1
    return X, Y


def entrenar(carpetas: list[Path]):
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    Xs, Ys, G = [], [], []
    k = 0
    for c in carpetas:
        for d in sorted(c.iterdir()):
            if (d / "verdad.json").exists() and (d / "drums.wav").exists():  # patrones generados
                v = json.loads((d / "verdad.json").read_text())
                X, Y = datos(d, v, d / "drums.wav")
            elif (d / "verdad.json").exists() and (d / "stems_demucs" / "drums.wav").exists():  # canciones
                vv = json.loads((d / "verdad.json").read_text())["verdad"].get("drums", [])
                X, Y = datos(d, [[n[0], n[2]] for n in vv], d / "stems_demucs" / "drums.wav")
            else:
                continue
            Xs.append(X); Ys.append(Y); G.append(np.full(len(X), k)); k += 1
    X, Y, G = np.vstack(Xs), np.vstack(Ys), np.concatenate(G)
    print("candidatos:", len(X), "positivos por pieza:", dict(zip(PIEZAS, Y.sum(0))))
    modelos, umbrales = {}, {}
    for i, pieza in enumerate(PIEZAS):
        y = Y[:, i]
        if y.sum() < 20:
            continue
        proba = np.zeros(len(y))
        for tr, te in GroupKFold(n_splits=5).split(X, y, G):
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.07, random_state=0).fit(X[tr], y[tr])
            proba[te] = m.predict_proba(X[te])[:, 1]
        mejor = (0, 0.5)
        for u in np.arange(0.2, 0.81, 0.05):
            tp = np.sum((proba >= u) & (y == 1)); fp = np.sum((proba >= u) & (y == 0)); fn = np.sum((proba < u) & (y == 1))
            f = 2 * tp / (2 * tp + fp + fn) if tp else 0
            if f > mejor[0]:
                mejor = (f, float(u))
        print(f"  {pieza:11} F1 (validación cruzada) {mejor[0]:.3f}  umbral {mejor[1]:.2f}")
        modelos[pieza] = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.07, random_state=0).fit(X, y)
        umbrales[pieza] = mejor[1]
    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump({"piezas": modelos, "umbrales": umbrales}, RUTA_MODELO)
    print("Modelo guardado en", RUTA_MODELO)


if __name__ == "__main__":
    if sys.argv[1:2] == ["generar"]:
        n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 80
        generar(Path(sys.argv[2]), n)
    elif sys.argv[1:2] == ["entrenar"]:
        entrenar([Path(x) for x in sys.argv[2:]])
    else:
        print(__doc__)
