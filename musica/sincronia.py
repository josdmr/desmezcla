"""
musica/sincronia.py - MIDI + audio sincronizados: alinear y relacionar cada nota con su sonido.

1. alinear(): si el MIDI no está exactamente alineado con el audio (otro inicio, otro tempo, rubato), se
   alinean con DTW sobre cromagramas (audio: CQT; MIDI: su piano roll) y se reubican las notas.
2. rasgos_notas(): para cada nota MIDI, lo que se oye en el audio en ese momento: energía en su altura y en sus
   armónicos, saliencia frente a semitonos vecinos, ataque, caída, brillo, golpe de ataque, simultaneidad.
3. Modelo de VELOCITY desde el audio (aprendido con pares MIDI+audio): entrenar_velocity() / velocity_desde_audio().
   Es el uso práctico de "aprender la relación nota <-> sonido": la transcripción de la app estima la fuerza de cada
   nota con él cuando es mejor que la fórmula anterior (medido en canciones no usadas para entrenar).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
RUTA_VEL = Path(__file__).resolve().parent.parent / "modelos" / "velocity.joblib"


# ----------------------------------------------------------------------------- alineación
def croma_audio(y: np.ndarray, sr: int = SR) -> np.ndarray:
    import librosa
    c = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=HOP) + 1e-3     # silencio: vector plano, no nulo
    return c / np.linalg.norm(c, axis=0, keepdims=True)


def croma_notas(notas, n_frames: int, sr: int = SR) -> np.ndarray:
    c = np.zeros((12, n_frames))
    fps = sr / HOP
    for n in notas:
        a, b = int(n[0] * fps), max(int(n[0] * fps) + 1, int(n[1] * fps))
        if a < n_frames:
            # el ataque pesa más (como en el audio, donde la nota decae)
            env = np.linspace(1.0, 0.4, max(1, min(b, n_frames) - a))
            c[int(n[2]) % 12, a:min(b, n_frames)] += env * (0.3 + n[3] / 127)
    c += 1e-3
    return c / np.linalg.norm(c, axis=0, keepdims=True)


def _env_notas(notas, n: int, fps: float, escala: float = 1.0) -> np.ndarray:
    e = np.zeros(n)
    for x in notas:
        k = int(round(x[0] * escala * fps))
        if 0 <= k < n:
            e[k] += 0.4 + x[3] / 127
    return np.convolve(e, np.hanning(5), "same")


def _xcorr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Correlación cruzada (por FFT) de b contra a: el índice k es el desfase de b respecto a a."""
    n = len(a) + len(b)
    m = 1 << (n - 1).bit_length()
    r = np.fft.irfft(np.fft.rfft(a, m) * np.conj(np.fft.rfft(b, m)), m)
    return np.concatenate([r[-(len(b) - 1):], r[:len(a)]])     # desfases -(len(b)-1) .. len(a)-1


def alinear(notas: list, audio: np.ndarray, sr: int = SR, rubato: bool = True) -> dict:
    """Ubica notas [s,e,p,v] (todas, batería incluida: ayuda) sobre el audio.
    1) desfase + relación de tempo globales: correlación de los ataques de las notas con la fuerza de ataque
       del audio (búsqueda de la escala 0,85-1,15);
    2) deriva local (rubato, tempo variable): misma correlación en ventanas de 8 s (±0,3 s);
    3) cada nota se lleva al ataque detectado más cercano (±70 ms).
    Devuelve las notas alineadas y una confianza (pico de correlación normalizado)."""
    import librosa
    hop = 256
    fps = sr / hop
    # flujo espectral POR ALTURA (subidas de energía de la CQT): cada nota debe caer en una subida de SU altura,
    # así no vale desplazar las notas un pulso o un compás (con la fuerza de ataque global sí valdría)
    C = librosa.amplitude_to_db(np.abs(librosa.cqt(audio, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(24),
                                                    n_bins=84)), ref=np.max)
    flujo = np.maximum(0, np.diff(C, axis=1, prepend=C[:, :1]))
    # independiente del volumen: en cada frame, qué parte de la subida de energía cae en cada altura
    # (si no, las notas "prefieren" las partes fuertes de la canción y un tramo repetido gana al correcto)
    flujo = flujo / (flujo.sum(0, keepdims=True) + 1.0)
    ancho = np.maximum.reduce([np.roll(flujo, k, axis=1) for k in (-1, 0, 1)])
    n = flujo.shape[1]
    con_altura = [x for x in notas if 24 <= x[2] < 108 and x[1] - x[0] >= 0.06] or [x for x in notas if 24 <= x[2] < 108]
    P = np.array([x[2] - 24 for x in con_altura], int)
    T = np.array([x[0] for x in con_altura])
    m = 1 << (int(n + max(T) * 1.2 * fps + 16) - 1).bit_length()
    FA = np.fft.rfft(ancho, m, axis=1)

    # tramo del audio con sonido: las notas, bien alineadas, deben ocupar ese mismo tramo. Con música de bucles
    # (patrones que se repiten), desplazar todo un bucle encaja casi igual de bien en notas; el tramo cubierto no.
    rms = librosa.feature.rms(y=audio, hop_length=hop)[0]
    activo = np.where(20 * np.log10(rms + 1e-9) > 20 * np.log10(rms.max() + 1e-9) - 40)[0]
    a_ini, a_fin = (activo[0] / fps, activo[-1] / fps) if len(activo) else (0.0, n / fps)
    t_ini, t_fin = min(x[0] for x in notas), max(x[1] for x in notas)

    def correlacion(e):
        L = int(max(T) * e * fps) + 8
        N = np.zeros((84, L))
        np.add.at(N, (P, np.round(T * e * fps).astype(int)), 1.0)
        R = np.fft.irfft((FA * np.conj(np.fft.rfft(N, m, axis=1))).sum(0), m)
        R = np.concatenate([R[-(L - 1):], R[:n]])
        lag = (np.arange(len(R)) - (L - 1)) / fps
        s0, s1 = t_ini * e + lag, t_fin * e + lag
        inter = np.clip(np.minimum(s1, a_fin) - np.maximum(s0, a_ini), 0, None)
        union = np.maximum(s1, a_fin) - np.minimum(s0, a_ini)
        iou = inter / np.maximum(union, 1e-6)
        return np.maximum(R, 0) * iou ** 10, L - 1                  # índice k -> desfase (k - cero) frames
    mejor = (-np.inf, 1.0, 0.0, 0.0)
    resultados = []
    for e in np.arange(0.85, 1.1501, 0.0025):
        R, cero = correlacion(e)
        k = int(np.argmax(R))
        resultados.append((float(R[k]), float(e), (k - cero) / fps))
    resultados.sort(key=lambda x: -x[0])
    _, esc, desfase = resultados[0]
    for e in np.arange(esc - 0.003, esc + 0.0031, 0.0005):        # refinado fino del tempo
        R, cero = correlacion(e)
        k = int(np.argmax(R))
        if R[k] > mejor[0]:
            mejor = (float(R[k]), float(e), (k - cero) / fps, float(np.partition(R, -2)[-2]))
    pico, esc, desfase, _ = mejor
    # confianza: el pico frente al siguiente desfase claramente distinto (>0,15 s) del mejor tempo
    R, cero = correlacion(esc)
    k = int(np.argmax(R))
    w = int(0.15 * fps)
    resto = np.concatenate([R[:max(0, k - w)], R[k + w:]])
    conf = float(np.clip((R[k] - resto.max()) / max(R[k], 1e-6) * 3, 0, 1)) if len(resto) else 1.0
    glob = lambda t: np.asarray(t) * esc + desfase
    # 2) deriva local (rubato, tempo que varía): en ventanas de 8 s, mejor desplazamiento ±0,15 s por altura
    nodos, corr = [], []
    if rubato:
        g = glob(T)
        lags = np.arange(-int(0.15 * fps), int(0.15 * fps) + 1)
        for c in np.arange(4.0, n / fps - 4.0, 4.0):
            sel = np.abs(g - c) <= 4.0
            if sel.sum() < 6:
                continue
            fr0 = np.round(g[sel] * fps).astype(int)
            pts = []
            for lg in lags:
                fr = fr0 + lg
                ok = (fr >= 0) & (fr < n)
                pts.append(ancho[P[sel][ok], fr[ok]].sum())
            nodos.append(c)
            corr.append(lags[int(np.argmax(pts))] / fps)
    if len(nodos) >= 3:
        corr = np.array(corr)
        corr = np.array([np.median(corr[max(0, i - 2):i + 3]) for i in range(len(corr))])   # robusto
        mapa = lambda t: glob(t) + np.interp(glob(t), nodos, corr)
    else:
        mapa = glob
    # 3) ajuste fino a los ataques
    ataques = librosa.onset.onset_detect(onset_envelope=librosa.onset.onset_strength(y=audio, sr=sr, hop_length=128),
                                         sr=sr, hop_length=128, units="time")
    alineadas = []
    for x in notas:
        s = float(mapa(x[0]))
        e = float(max(mapa(x[1]), s + 0.02))
        if len(ataques):
            k = int(np.argmin(np.abs(ataques - s)))
            if abs(ataques[k] - s) <= 0.07:
                e += ataques[k] - s
                s = float(ataques[k])
        alineadas.append([round(s, 4), round(e, 4), x[2], x[3]])
    return {"notas": alineadas, "confianza": round(conf, 3), "desfase_s": round(desfase, 3), "escala_tempo": round(esc, 4),
            "correcciones_locales": len(nodos)}


# ----------------------------------------------------------------------------- rasgos por nota
class Escucha:
    """CQT y envolventes de un audio, para preguntar por cada nota."""

    def __init__(self, y: np.ndarray, sr: int = SR):
        import librosa
        self.sr = sr
        self.fps = sr / HOP
        C = np.abs(librosa.cqt(y, sr=sr, hop_length=HOP, fmin=librosa.midi_to_hz(24), n_bins=84,
                               bins_per_octave=12))
        self.db = librosa.amplitude_to_db(C, ref=np.max)            # (alturas desde MIDI 24, frames)
        rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
        self.rms_db = 20 * np.log10(rms + 1e-9)
        self.ref = float(np.percentile(self.rms_db, 99))
        self.onset = librosa.onset.onset_strength(y=y, sr=sr, hop_length=HOP)
        self.onset = self.onset / (np.percentile(self.onset, 99) + 1e-9)
        self.centroide = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=HOP)[0]

    def fila(self, p: int):
        k = int(p) - 24
        return self.db[k] if 0 <= k < self.db.shape[0] else None

    def rasgos(self, n, simultaneas: int = 1) -> list:
        s, e, p = float(n[0]), float(n[1]), int(n[2])
        a = int(s * self.fps)
        b = max(a + 1, int(e * self.fps))
        a2 = min(b, a + max(1, int(0.15 * self.fps)))
        T = self.db.shape[1]
        if a >= T:
            return [np.nan] * 13
        b, a2 = min(b, T), min(a2, T)
        f = self.fila(p)
        e_ini = float(f[a:a2].max()) if f is not None else -80.0
        e_med = float(f[a:b].mean()) if f is not None else -80.0
        vecinos = [self.fila(p + d) for d in (-1, 1)]
        vec = max(float(v[a:a2].max()) for v in vecinos if v is not None) if any(v is not None for v in vecinos) else -80
        arm = [self.fila(p + d) for d in (12, 19, 24)]
        e_arm = np.mean([float(x[a:a2].max()) for x in arm if x is not None]) if any(x is not None for x in arm) else -80
        rms = self.rms_db[a:a2]
        pico = float(rms.max()) - self.ref if len(rms) else -80
        # ataque: tiempo hasta el máximo de energía de la nota; caída: pendiente dB/s después del pico
        if f is not None and b - a >= 3:
            seg = f[a:b]
            k = int(np.argmax(seg))
            ataque = k / self.fps
            caida = (float(seg[-1]) - float(seg[k])) / max((len(seg) - k) / self.fps, 1e-3)
        else:
            ataque, caida = 0.0, 0.0
        golpe = float(self.onset[max(0, a - 1):a + 2].max()) if a < len(self.onset) else 0.0
        brillo = float(np.log2(max(self.centroide[a:a2].mean(), 50) / 440)) if a2 > a else 0.0
        return [e_ini, e_med, e_ini - vec, e_arm - e_ini, pico, ataque, float(np.clip(caida, -200, 50)), golpe, brillo,
                p, np.log(max(e - s, 0.01)), simultaneas, self.ref]


NOMBRES_RASGOS = ["energia_ataque_db", "energia_media_db", "saliencia_db", "armonicos_db", "pico_rms_rel_db",
                  "ataque_s", "caida_db_s", "golpe", "brillo_oct", "altura", "log_duracion", "simultaneas", "nivel_pista_db"]


def simultaneidad(notas) -> list:
    ini = np.array([n[0] for n in notas])
    fin = np.array([n[1] for n in notas])
    return [int(np.sum((ini < n[1]) & (fin > n[0]))) for n in notas]


def rasgos_notas(notas: list, y: np.ndarray, sr: int = SR) -> np.ndarray:
    esc = Escucha(y, sr)
    sim = simultaneidad(notas)
    return np.array([esc.rasgos(n, s) for n, s in zip(notas, sim)], float)


def perfil_sonoro(notas: list, X: np.ndarray) -> dict:
    """Comportamiento medio de las notas de un instrumento en el audio (para describir y comparar sonidos)."""
    if len(X) == 0:
        return {}
    m = np.nanmedian(X, axis=0)
    return {"ataque_s": round(float(m[5]), 3), "caida_db_s": round(float(m[6]), 1), "brillo_oct": round(float(m[8]), 2),
            "saliencia_db": round(float(m[2]), 1), "armonicos_db": round(float(m[3]), 1),
            "correlacion_velocity_energia": round(float(np.corrcoef([n[3] for n in notas], np.nan_to_num(X[:, 0], nan=-80))[0, 1]), 3)
            if len(notas) > 3 else None}


# ----------------------------------------------------------------------------- modelo de velocity
def velocity_formula(X: np.ndarray) -> np.ndarray:
    """La fórmula que usaba la app (ia_a_midi.ajustar_velocidades): -40 dB -> 20, 0 dB -> 127."""
    return np.clip(127 + X[:, 4] * (107 / 40), 1, 127)


def entrenar_velocity(X: np.ndarray, y: np.ndarray, grupos: np.ndarray) -> dict:
    """Entrena y mide con validación por canciones (GroupKFold); guarda el modelo final si mejora a la fórmula."""
    import joblib
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.model_selection import GroupKFold
    X = np.nan_to_num(X, nan=-80.0)
    pred = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=5).split(X, y, grupos):
        pred[te] = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0).fit(X[tr], y[tr]).predict(X[te])
    base = velocity_formula(X)
    res = {"notas": int(len(y)), "canciones": int(len(np.unique(grupos))),
           "error_medio_modelo": round(float(np.mean(np.abs(pred - y))), 2),
           "error_medio_formula": round(float(np.mean(np.abs(base - y))), 2),
           "correlacion_modelo": round(float(np.corrcoef(pred, y)[0, 1]), 3),
           "correlacion_formula": round(float(np.corrcoef(base, y)[0, 1]), 3)}
    res["mejora"] = res["error_medio_modelo"] < res["error_medio_formula"]
    if res["mejora"]:
        m = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, random_state=0).fit(X, y)
        RUTA_VEL.parent.mkdir(exist_ok=True)
        joblib.dump({"modelo": m, "rasgos": NOMBRES_RASGOS, "metricas": res}, RUTA_VEL)
    return res


_VEL = None


def velocity_desde_audio(notas: list, y: np.ndarray, sr: int = SR) -> list | None:
    """Velocity estimada para cada nota con el modelo aprendido (None si no hay modelo)."""
    global _VEL
    if _VEL is None:
        if not RUTA_VEL.exists():
            return None
        import joblib
        _VEL = joblib.load(RUTA_VEL)
    if not notas:
        return []
    X = np.nan_to_num(rasgos_notas(notas, y, sr), nan=-80.0)
    return [int(v) for v in np.clip(np.round(_VEL["modelo"].predict(X)), 1, 127)]
