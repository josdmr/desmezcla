#!/usr/bin/env python3
"""
transcriptor.py - Transcriptor propio de Desmezcla (red neuronal entrenada con partituras reales).

Basic Pitch es un modelo general. Este modelo se entrena SOBRE STEMS SEPARADOS POR DEMUCS de
canciones con mezcla tipo IA (reverb, compresión, mp3...) cuya partitura se conoce, así que aprende
lo que pasa de verdad en Desmezcla: fugas entre stems, armónicos, ataques borrosos.

Entrada por cuadro (~11.6 ms) y por tecla (88 teclas):
  - el "contorno" de Basic Pitch (3 bins por semitono), su probabilidad de nota y de ataque
  - la energía de la tecla en el stem (CQT), su subida, y el tipo de stem
Salida: probabilidad de ataque y de nota sonando, para cada tecla.

La red es convolucional en (tiempo, tecla) y comparte pesos entre teclas (lo que aprende en Do
sirve en Re), con convoluciones dilatadas que ven la octava y los armónicos.

Se entrena con torch y se exporta a ONNX: la app solo necesita onnxruntime.

  python transcriptor.py preparar banco1 banco2 ...     (calcula entradas y objetivos)
  python transcriptor.py entrenar banco1 banco2 ...
  python transcriptor.py medir banco                    (F1 frente a Basic Pitch)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent
RUTA_ONNX = BASE / "modelos" / "transcriptor.onnx"          # se genera al entrenar
RUTA_MODELO = BASE / "modelos" / "transcriptor.joblib"      # el mismo ONNX empaquetado (lo que se distribuye)
RUTA_INFO = BASE / "modelos" / "transcriptor.json"
SR = 22050
HOP = 256
FPS = SR / HOP
P0 = 21                 # La0
NP = 88
CATS = ["bass", "piano", "guitar", "vocals", "other"]
C_ENTRADA = 3 + 2 + 2 + len(CATS)  # contorno(3) + nota/ataque BP(2) + energía/subida(2) + tipo(5)


# ----------------------------------------------------------------------------- entradas
def _modelo_bp():
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import Model
    p = Path(ICASSP_2022_MODEL_PATH)
    onnx = p.with_suffix(".onnx")
    return Model(str(onnx if onnx.exists() else p))


_BP = None


def entradas(ruta: Path, cat: str) -> np.ndarray:
    """Matriz (C_ENTRADA, T, 88) float16 con todo lo que ve la red para un stem."""
    global _BP
    import librosa
    from basic_pitch.inference import run_inference
    if _BP is None:
        _BP = _modelo_bp()
    out = run_inference(str(ruta), _BP)
    nota, ataque, contorno = out["note"], out["onset"], out["contour"]
    T = nota.shape[0]
    y, _ = librosa.load(str(ruta), sr=SR, mono=True)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(P0), n_bins=NP,
                           bins_per_octave=12)).T
    db = 20 * np.log10(C + 1e-6)
    T = min(T, db.shape[0])
    db = db[:T]
    ref = np.percentile(db, 99.5)
    energia = np.clip((db - ref + 80) / 80, 0, 1.2)
    subida = np.zeros_like(energia)
    subida[2:] = np.clip((db[2:] - db[:-2]) / 20, -1, 1)
    X = np.zeros((C_ENTRADA, T, NP), np.float16)
    X[0:3] = contorno[:T].reshape(T, NP, 3).transpose(2, 0, 1)
    X[3] = nota[:T]
    X[4] = ataque[:T]
    X[5] = energia
    X[6] = subida
    X[7 + CATS.index(cat if cat in CATS else "other")] = 1
    return X


def objetivos(notas: list, T: int):
    """Ataque (con ±1 cuadro suave) y nota sonando, (T, 88) uint8."""
    on = np.zeros((T, NP), np.uint8)
    fr = np.zeros((T, NP), np.uint8)
    for s, e, p in notas:
        k = int(p) - P0
        if not 0 <= k < NP:
            continue
        a, b = int(round(s * FPS)), max(int(round(s * FPS)) + 1, int(round(e * FPS)))
        if a >= T:
            continue
        fr[a:min(T, b), k] = 2
        on[a, k] = 2
        for d in (-1, 1):
            if 0 <= a + d < T and on[a + d, k] == 0:
                on[a + d, k] = 1   # vecino: medio peso
    return on, fr


def repartir_verdad(verdad: dict, stems: dict) -> dict:
    """Cada nota real va al stem de Demucs donde más suena (así cada nota tiene un solo dueño)."""
    import librosa
    cqts = {}
    for st, ruta in stems.items():
        y, _ = librosa.load(str(ruta), sr=SR, mono=True)
        cqts[st] = 20 * np.log10(np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(P0),
                                                    n_bins=NP, bins_per_octave=12)) + 1e-6)
    res = {st: [] for st in stems}
    for cat, notas in verdad.items():
        if cat == "drums":
            continue
        for s, e, p in notas:
            k = int(p) - P0
            if not 0 <= k < NP:
                continue
            a = int(s * FPS)
            b = max(a + 2, int(min(e, s + 0.2) * FPS))
            mejor, ener = None, -1e9
            for st, D in cqts.items():
                if a >= D.shape[1]:
                    continue
                v = float(D[k, a:b].mean())
                if st == cat:
                    v += 3.0   # a igualdad, su propio stem
                if v > ener:
                    mejor, ener = st, v
            if mejor:
                res[mejor].append((s, e, p))
    return res


def preparar(banco: Path):
    """Guarda entradas y objetivos de cada stem melódico de cada canción en salida/transcriptor/."""
    for d in sorted(Path(banco).glob("cancion_*")):
        sal = d / "salida"
        dest = sal / "transcriptor"
        if (dest / "listo").exists():
            continue
        verdad = json.loads((d / "verdad.json").read_text())["verdad"]
        stems = {st: sal / "stems" / f"{st}.wav" for st in CATS if (sal / "stems" / f"{st}.wav").exists()}
        reparto = repartir_verdad(verdad, stems)
        dest.mkdir(exist_ok=True)
        for st, ruta in stems.items():
            X = entradas(ruta, st)
            on, fr = objetivos(reparto[st], X.shape[1])
            np.savez_compressed(dest / f"{st}.npz", X=X, on=on, fr=fr)
        (dest / "listo").write_text("ok")
        print("preparada", d.name, {k: len(v) for k, v in reparto.items()}, flush=True)


# ----------------------------------------------------------------------------- red
def crear_red(c=24):
    import torch
    import torch.nn as nn

    class Bloque(nn.Module):
        def __init__(self, c, kt, kp, dt=1, dp=1):
            super().__init__()
            self.conv = nn.Conv2d(c, c, (kt, kp), padding=(dt * (kt // 2), dp * (kp // 2)), dilation=(dt, dp))
            self.norm = nn.BatchNorm2d(c)

        def forward(self, x):
            return x + torch.relu(self.norm(self.conv(x)))

    class Red(nn.Module):
        def __init__(self, c=32):
            super().__init__()
            self.entrada = nn.Conv2d(C_ENTRADA + 1, c, (3, 5), padding=(1, 2))
            self.bloques = nn.Sequential(
                Bloque(c, 3, 5),
                Bloque(c, 3, 3, 1, 12),    # octava
                Bloque(c, 3, 3, 1, 7),     # quinta / armónicos
                Bloque(c, 5, 1, 2, 1),     # contexto en el tiempo
                Bloque(c, 3, 3, 1, 12),
                Bloque(c, 5, 1, 4, 1),
                Bloque(c, 3, 5),
                Bloque(c, 5, 1, 8, 1),
            )
            self.salida = nn.Conv2d(c, 2, 1)

        def forward(self, x):            # x: (B, C, T, 88)
            B, _, T, P = x.shape
            pos = torch.linspace(0, 1, P, device=x.device).view(1, 1, 1, P).expand(B, 1, T, P)
            h = torch.relu(self.entrada(torch.cat([x, pos], 1)))
            h = self.bloques(h)
            return self.salida(h)          # logits (B, 2, T, 88): ataque, nota

    return Red(c)


def cargar_datos(bancos):
    datos = []
    for banco in bancos:
        for d in sorted(Path(banco).glob("cancion_*")):
            dest = d / "salida" / "transcriptor"
            if not (dest / "listo").exists():
                continue
            for f in sorted(dest.glob("*.npz")):
                z = np.load(f)
                datos.append((d.name, z["X"], z["on"], z["fr"]))
    return datos


def entrenar(bancos, pasos=3000, largo=256, lote=12, hilos=4, c=24):
    import time
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(hilos)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    datos = cargar_datos(bancos)
    canciones = sorted({d[0] for d in datos})
    val = set(canciones[::8])          # 1 de cada 8 canciones para validar
    tr = [d for d in datos if d[0] not in val]
    va = [d for d in datos if d[0] in val]
    print(f"{len(tr)} stems para entrenar, {len(va)} para validar", flush=True)
    red = crear_red(c)
    opt = torch.optim.AdamW(red.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=pasos + 1, pct_start=0.1)
    # trozos con notas (la mayoría) y algunos sin notas (para aprender a callar)
    con, sin = [], []
    for i, d in enumerate(tr):
        T = d[1].shape[1]
        for t in range(0, max(1, T - largo), largo // 2):
            (con if d[3][t:t + largo].any() else sin).append((i, t))
    print(f"{len(con)} trozos con notas, {len(sin)} sin notas", flush=True)

    def lote_de(lista, idxs, aumentar=False):
        X, ON, FR = [], [], []
        for i, t in idxs:
            _, x, on, fr = lista[i]
            x, on, fr = x[:, t:t + largo], on[t:t + largo], fr[t:t + largo]
            if x.shape[1] < largo:
                pad = largo - x.shape[1]
                x = np.pad(x, ((0, 0), (0, pad), (0, 0)))
                on = np.pad(on, ((0, pad), (0, 0)))
                fr = np.pad(fr, ((0, pad), (0, 0)))
            x = x.astype(np.float32)
            if aumentar:
                k = int(rng.integers(-3, 4))          # transponer: mismas reglas en otra altura
                if k:
                    x = np.roll(x, k, axis=2); on = np.roll(on, k, axis=1); fr = np.roll(fr, k, axis=1)
                    z = slice(0, k) if k > 0 else slice(NP + k, NP)
                    x[:7, :, z] = 0; on[:, z] = 0; fr[:, z] = 0
                x[5] = np.clip(x[5] + rng.uniform(-0.12, 0.12), 0, 1.2)   # otro volumen de mezcla
            X.append(x); ON.append(on); FR.append(fr)
        return torch.from_numpy(np.stack(X)), torch.from_numpy(np.stack(ON)), torch.from_numpy(np.stack(FR))

    def perdida(lg, on, fr):
        w_on = torch.where(on == 2, 8.0, torch.where(on == 1, 2.0, 1.0))
        obj_on = torch.where(on == 2, 1.0, torch.where(on == 1, 0.5, 0.0))
        l_on = F.binary_cross_entropy_with_logits(lg[:, 0], obj_on, weight=w_on)
        l_fr = F.binary_cross_entropy_with_logits(lg[:, 1], (fr > 0).float(), weight=torch.where(fr > 0, 2.0, 1.0))
        return l_on + l_fr

    val_trozos = [(i, t) for i, d in enumerate(va) for t in range(0, max(1, d[1].shape[1] - largo), largo * 3)]
    mejor = 1e9
    t0 = time.time()
    tot = 0.0
    for paso in range(1, pasos + 1):
        red.train()
        idx = [con[j] for j in rng.integers(0, len(con), lote - 2)] + \
              ([sin[j] for j in rng.integers(0, len(sin), 2)] if sin else [con[j] for j in rng.integers(0, len(con), 2)])
        X, ON, FR = lote_de(tr, idx, aumentar=True)
        l = perdida(red(X), ON, FR)
        opt.zero_grad()
        l.backward()
        opt.step()
        sched.step()
        tot += float(l)
        if paso % 250 == 0 or paso == pasos:
            red.eval()
            with torch.no_grad():
                vl = 0.0
                for k in range(0, len(val_trozos), lote):
                    X, ON, FR = lote_de(va, val_trozos[k:k + lote])
                    vl += float(perdida(red(X), ON, FR)) * len(val_trozos[k:k + lote])
                vl /= max(1, len(val_trozos))
            print(f"paso {paso}/{pasos}: entrenamiento {tot / 250:.4f}  validación {vl:.4f}  "
                  f"({(time.time() - t0) / 60:.0f} min)", flush=True)
            tot = 0.0
            if vl < mejor:
                mejor = vl
                torch.save(red.state_dict(), BASE / "modelos" / "transcriptor.pt")
    red.load_state_dict(torch.load(BASE / "modelos" / "transcriptor.pt"))
    exportar(red)
    info = _info()
    info.update(c=c, validacion=mejor, canciones=len(canciones))
    RUTA_INFO.write_text(json.dumps(info))
    return red


def exportar(red):
    import torch
    red.eval()
    x = torch.zeros(1, C_ENTRADA, 400, NP)
    torch.onnx.export(red, x, str(RUTA_ONNX), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {2: "t"}, "logits": {2: "t"}}, opset_version=17, dynamo=False)
    import joblib
    joblib.dump({"onnx": RUTA_ONNX.read_bytes(), "version": 1}, RUTA_MODELO)
    print("exportado", RUTA_ONNX, RUTA_MODELO)


# ----------------------------------------------------------------------------- uso
_SES = None
UMBRALES = {"ataque": 0.5, "nota": 0.4}


def disponible() -> bool:
    return RUTA_MODELO.exists() or RUTA_ONNX.exists()


def _info() -> dict:
    try:
        return json.loads(RUTA_INFO.read_text())
    except Exception:
        return {}


def usar() -> bool:
    """Se usa solo si al medirlo en el banco salió mejor que Basic Pitch (lo guarda `medir`)."""
    return disponible() and bool(_info().get("activo"))


def instrumentos() -> list:
    """Instrumentos donde el transcriptor propio midió mejor que Basic Pitch (el resto sigue con el clásico)."""
    return _info().get("instrumentos", CATS)


def usar_en(cat: str) -> bool:
    """Instrumentos donde el transcriptor propio midió mejor que Basic Pitch."""
    return usar() and cat in _info().get("instrumentos", CATS)


def umbrales(cat: str) -> tuple[float, float]:
    u = _info().get("umbrales", {})
    v = u.get(cat) or u.get("todos") or [UMBRALES["ataque"], UMBRALES["nota"]]
    return float(v[0]), float(v[1])


def probabilidades(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    global _SES
    import onnxruntime as ort
    if _SES is None:
        if RUTA_MODELO.exists():
            import joblib
            _SES = ort.InferenceSession(joblib.load(RUTA_MODELO)["onnx"], providers=["CPUExecutionProvider"])
        else:
            _SES = ort.InferenceSession(str(RUTA_ONNX), providers=["CPUExecutionProvider"])
    T = X.shape[1]
    largo, borde = 2000, 64
    on = np.zeros((T, NP), np.float32)
    fr = np.zeros((T, NP), np.float32)
    for a in range(0, T, largo):
        i0, i1 = max(0, a - borde), min(T, a + largo + borde)
        lg = _SES.run(None, {"x": X[None, :, i0:i1].astype(np.float32)})[0][0]
        pr = 1 / (1 + np.exp(-lg))
        on[a:min(T, a + largo)] = pr[0, a - i0:a - i0 + min(largo, T - a)]
        fr[a:min(T, a + largo)] = pr[1, a - i0:a - i0 + min(largo, T - a)]
    return on, fr


def decodificar(on: np.ndarray, fr: np.ndarray, umbral_on=None, umbral_fr=None, min_cuadros=3):
    """Probabilidades -> notas [s, e, p, v]. Un ataque abre la nota; se cierra cuando deja de sonar."""
    uo = UMBRALES["ataque"] if umbral_on is None else umbral_on
    uf = UMBRALES["nota"] if umbral_fr is None else umbral_fr
    T = on.shape[0]
    notas = []
    for k in range(NP):
        o, f = on[:, k], fr[:, k]
        picos = np.where((o[1:-1] >= uo) & (o[1:-1] >= o[:-2]) & (o[1:-1] > o[2:]))[0] + 1
        if not picos.size:
            continue
        for j, a in enumerate(picos):
            lim = picos[j + 1] if j + 1 < len(picos) else T
            b = a + 1
            bajos = 0
            while b < lim:
                if f[b] < uf:
                    bajos += 1
                    if bajos >= 2:
                        b -= 1
                        break
                else:
                    bajos = 0
                b += 1
            if b - a < min_cuadros:
                continue
            v = int(np.clip(40 + 87 * float(o[a]), 1, 127))
            notas.append([round(a / FPS, 4), round(b / FPS, 4), k + P0, v])
    notas.sort()
    return notas


def transcribir(ruta: Path, cat: str, umbral_on=None, umbral_fr=None) -> list:
    X = entradas(Path(ruta), cat)
    on, fr = probabilidades(X)
    return decodificar(on, fr, umbral_on, umbral_fr)


# ----------------------------------------------------------------------------- medir
def medir(banco: Path, umbrales=((0.5, 0.4),)):
    """F1 (todas las notas melódicas juntas) del transcriptor frente a Basic Pitch crudo."""
    sys.path.insert(0, str(BASE / "pruebas"))
    from evaluar import f1_notas
    res = {u: [] for u in umbrales}
    base = []
    for d in sorted(Path(banco).glob("cancion_*")):
        dest = d / "salida" / "transcriptor"
        if not (dest / "listo").exists():
            continue
        verdad = json.loads((d / "verdad.json").read_text())["verdad"]
        ref = [n for c, v in verdad.items() if c != "drums" for n in v]
        probs = []
        for f in sorted(dest.glob("*.npz")):
            X = np.load(f)["X"]
            probs.append(probabilidades(X))
        for u in umbrales:
            est = [n[:3] for on, fr in probs for n in decodificar(on, fr, *u)]
            res[u].append(f1_notas(est, ref))
        r = json.loads((d / "salida" / "resumen.json").read_text())
        base.append(f1_notas([n[:3] for p in r["pistas"] if not p["bateria"] for n in p["notas"]], ref))
    b = np.array(base)
    print(f"Basic Pitch crudo:  P {b[:, 0].mean():.3f}  R {b[:, 1].mean():.3f}  F1 {b[:, 2].mean():.3f}")
    for u, v in res.items():
        a = np.array(v)
        print(f"transcriptor {u}:  P {a[:, 0].mean():.3f}  R {a[:, 1].mean():.3f}  F1 {a[:, 2].mean():.3f}")


if __name__ == "__main__":
    orden, *args = sys.argv[1:]
    if orden == "preparar":
        for b in args:
            preparar(Path(b))
    elif orden == "entrenar":
        opts = dict(a.split("=") for a in args if "=" in a)
        entrenar([Path(b) for b in args if "=" not in b], pasos=int(opts.get("pasos", 3000)), c=int(opts.get("c", 24)))
    elif orden == "medir":
        us = [(a, f) for a in (0.3, 0.4, 0.5, 0.6) for f in (0.3, 0.4, 0.5)]
        medir(Path(args[0]), us)
