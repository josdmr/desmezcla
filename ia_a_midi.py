#!/usr/bin/env python3
"""
ia_a_midi.py - Convierte una canción (por ejemplo generada por IA: Suno, Udio...) a MIDI.

Pasos:
  1. Separa la canción en stems con Demucs (htdemucs_6s):
       batería, bajo, guitarra, piano, voz, otros
  2. Dentro de cada stem, transcribe las notas con Basic Pitch (Spotify),
     conservando los tiempos exactos (sin cuantizar) y los pitch bends.
  3. "Separa por sonido": agrupa las notas de cada stem según su timbre
     (MFCC + contraste espectral) y crea una pista MIDI por cada timbre
     distinto (p. ej. el stem "otros" puede dividirse en cuerdas, pad, lead...).
  4. La batería se transcribe aparte: detecta golpes y los clasifica en
     bombo / caja / hi-hat / platos / toms (notas General MIDI del canal 10).
  5. Escribe un MIDI multipista con todo + un MIDI por stem + los WAV separados.

Uso:
  python ia_a_midi.py cancion.mp3
  python ia_a_midi.py cancion.wav -o salida --max-timbres 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# En Mac (Apple Silicon) algunas operaciones de PyTorch no existen en MPS:
# esto hace que usen la CPU automáticamente en vez de fallar.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

SR = 44100

# Programa General MIDI por stem (0-indexado) y nombre en español
STEM_INFO = {
    "bass":   {"nombre": "Bajo",     "programa": 33},   # Electric Bass (finger)
    "guitar": {"nombre": "Guitarra", "programa": 27},   # Electric Guitar (clean)
    "piano":  {"nombre": "Piano",    "programa": 0},    # Acoustic Grand
    "vocals": {"nombre": "Voz",      "programa": 53},   # Voice Oohs
    "other":  {"nombre": "Otros",    "programa": 48},   # String Ensemble
    "drums":  {"nombre": "Batería",  "programa": 0},
}

# Programas alternativos para las sub-pistas por timbre del mismo stem
PROGRAMAS_EXTRA = {
    "other":  [48, 89, 81, 61, 4, 52, 73, 11],  # cuerdas, pad, lead, metales, e.piano, coro, flauta, vibráfono
    "guitar": [27, 29, 25, 30],
    "piano":  [0, 4, 5, 2],
    "bass":   [33, 38, 34],
    "vocals": [53, 52, 54],
}

# Rangos de afinación razonables por stem (MIDI) para filtrar falsos positivos
RANGO_NOTAS = {
    "bass":   (24, 67),
    "guitar": (40, 88),
    "piano":  (21, 108),
    "vocals": (36, 84),
    "other":  (21, 108),
}


@dataclass
class Nota:
    inicio: float
    fin: float
    tono: int
    velocidad: int
    bends: list = field(default_factory=list)


# ----------------------------------------------------------------------------
# 1. Separación de stems
# ----------------------------------------------------------------------------
_MODELOS: dict = {}


class _AvanceDemucs:
    """Sustituye a tqdm dentro de demucs.apply: informa del avance real de la separación y permite
    cancelarla entre trozos (el callback puede lanzar una excepción)."""

    def __init__(self, avisar):
        self.avisar = avisar

    def tqdm(self, iterable, **kw):
        lista = list(iterable)
        for k, x in enumerate(lista):
            if self.avisar:
                self.avisar(k / max(1, len(lista)))
            yield x


def separar_stems(ruta: Path, carpeta: Path, modelo: str, dispositivo: str, al_avanzar=None) -> dict[str, Path]:
    import torch
    import soundfile as sf
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    from demucs.audio import convert_audio
    import librosa

    print(f"[1/4] Separando stems con Demucs ({modelo})...")
    m = _MODELOS.get(modelo)
    if m is None:        # se carga una vez por sesión: las siguientes canciones de la cola empiezan antes
        m = get_model(modelo)
        m.eval()
        _MODELOS[modelo] = m

    audio, sr = librosa.load(str(ruta), sr=None, mono=False)
    if audio.ndim == 1:
        audio = np.stack([audio, audio])
    wav = torch.tensor(audio, dtype=torch.float32)
    wav = convert_audio(wav, sr, m.samplerate, m.audio_channels)

    ref = wav.mean(0)
    media, desv = ref.mean(), ref.std() + 1e-8
    wav = (wav - media) / desv

    import demucs.apply as _da
    tqdm_original = _da.tqdm
    if al_avanzar is not None:
        _da.tqdm = _AvanceDemucs(al_avanzar)
    try:
        with torch.no_grad():
            fuentes = apply_model(
                m, wav[None], device=dispositivo, shifts=2, split=True, overlap=0.25, progress=True
            )[0]
    except (RuntimeError, NotImplementedError) as e:
        if dispositivo == "cpu":
            raise
        print(f"      Aviso: falló en '{dispositivo}' ({e.__class__.__name__}); reintentando en CPU...")
        with torch.no_grad():
            fuentes = apply_model(
                m, wav[None], device="cpu", shifts=2, split=True, overlap=0.25, progress=True
            )[0]
    finally:
        _da.tqdm = tqdm_original
    fuentes = fuentes.cpu()
    try:   # libera la memoria de la GPU para el resto del proceso (y para el resto del Mac)
        if dispositivo == "cuda":
            torch.cuda.empty_cache()
        elif dispositivo == "mps":
            torch.mps.empty_cache()
    except Exception:
        pass
    fuentes = fuentes * desv + media

    carpeta.mkdir(parents=True, exist_ok=True)
    rutas = {}
    for nombre, fuente in zip(m.sources, fuentes):
        destino = carpeta / f"{nombre}.wav"
        sf.write(str(destino), fuente.cpu().numpy().T, m.samplerate)
        rutas[nombre] = destino
    return rutas


def es_silencio(ruta: Path, umbral_db: float = -45.0) -> bool:
    import librosa
    y, _ = librosa.load(str(ruta), sr=22050, mono=True)
    if y.size == 0:
        return True
    rms = librosa.feature.rms(y=y)[0]
    pico_db = 20 * np.log10(np.percentile(rms, 95) + 1e-10)
    return pico_db < umbral_db


# ----------------------------------------------------------------------------
# 2. Transcripción de instrumentos con altura (Basic Pitch)
# ----------------------------------------------------------------------------
def transcribir_melodico(ruta: Path, stem: str, sensibilidad: float) -> list[Nota]:
    from basic_pitch.inference import predict, Model
    from basic_pitch import ICASSP_2022_MODEL_PATH

    modelo = _MODELOS.get("basic_pitch")
    if modelo is None:
        modelo_path = Path(ICASSP_2022_MODEL_PATH)
        onnx = modelo_path.with_suffix(".onnx")
        modelo = _MODELOS["basic_pitch"] = Model(str(onnx if onnx.exists() else modelo_path))

    lo, hi = RANGO_NOTAS.get(stem, (21, 108))
    import librosa
    # La voz y el bajo son monofónicos casi siempre -> umbrales algo más estrictos
    onset_t = {"vocals": 0.55, "bass": 0.5}.get(stem, 0.5) * sensibilidad
    frame_t = {"vocals": 0.35, "bass": 0.35}.get(stem, 0.3) * sensibilidad

    _, midi, _ = predict(
        str(ruta),
        modelo,
        onset_threshold=onset_t,
        frame_threshold=frame_t,
        minimum_note_length=58,  # ms
        minimum_frequency=float(librosa.midi_to_hz(lo)),
        maximum_frequency=float(librosa.midi_to_hz(hi)),
        multiple_pitch_bends=False,
        melodia_trick=True,
    )
    notas = []
    for inst in midi.instruments:
        bends = sorted(inst.pitch_bends, key=lambda b: b.time)
        for n in inst.notes:
            nb = [(b.time, b.pitch) for b in bends if n.start <= b.time <= n.end]
            notas.append(Nota(n.start, n.end, n.pitch, n.velocity, nb))
    notas = unir_notas_partidas(notas, AtaquesPorTono(ruta))
    if stem in ("vocals", "bass"):
        notas = forzar_monofonia(notas)
    return notas


def transcribir_combinado(ruta: Path, stem: str, forzar: bool = False) -> list[Nota] | None:
    """Lo mejor de Basic Pitch y de la IA propia, nota a nota (combinador.py). None si no se usa."""
    try:
        import combinador
        if not combinador.disponible() or not (forzar or combinador.usar()):
            return None
        crudas = combinador.combinar(ruta, stem)
    except Exception as e:  # nunca deja sin MIDI
        print("Combinador no disponible, se usa Basic Pitch:", e)
        return None
    lo, hi = RANGO_NOTAS.get(stem, (21, 108))
    notas = [Nota(s, e, p, v) for s, e, p, v in crudas if lo <= p <= hi]
    if stem in ("vocals", "bass"):
        notas = forzar_monofonia(notas)
    if stem == "vocals":   # la voz conserva sus deslizamientos de Basic Pitch
        try:
            bp = transcribir_melodico(ruta, stem, 1.0)
            for n in notas:
                mejor = max((b for b in bp if b.tono == n.tono and b.inicio < n.fin and b.fin > n.inicio),
                            key=lambda b: min(b.fin, n.fin) - max(b.inicio, n.inicio), default=None)
                if mejor is not None:
                    n.bends = [(t, v) for t, v in mejor.bends if n.inicio <= t <= n.fin]
        except Exception:
            pass
    return notas


def transcribir_ia(ruta: Path, stem: str, sensibilidad: float, forzar: bool = False) -> list[Nota] | None:
    """Transcriptor propio (red entrenada con partituras reales sobre stems separados).
    Devuelve None si no está disponible, para usar Basic Pitch."""
    try:
        import transcriptor
        if not transcriptor.disponible() or stem not in transcriptor.instrumentos():
            return None
        if not forzar and not transcriptor.usar():
            return None
        u = transcriptor.umbrales(stem)
        crudas = transcriptor.transcribir(ruta, stem, u[0] * sensibilidad, u[1] * sensibilidad)
    except Exception as e:  # nunca deja sin MIDI
        print("Transcriptor propio no disponible, se usa Basic Pitch:", e)
        return None
    lo, hi = RANGO_NOTAS.get(stem, (21, 108))
    notas = [Nota(s, e, p, v) for s, e, p, v in crudas if lo <= p <= hi]
    if stem in ("vocals", "bass"):
        notas = forzar_monofonia(notas)
    if stem == "vocals":
        # la voz conserva sus deslizamientos (pitch bends) de Basic Pitch, nota a nota
        try:
            bp = transcribir_melodico(ruta, stem, sensibilidad)
            for n in notas:
                mejor = max((b for b in bp if b.tono == n.tono and b.inicio < n.fin and b.fin > n.inicio),
                            key=lambda b: min(b.fin, n.fin) - max(b.inicio, n.inicio), default=None)
                if mejor is not None:
                    n.bends = [(t, v) for t, v in mejor.bends if n.inicio <= t <= n.fin]
        except Exception:
            pass
    return notas


class AtaquesPorTono:
    """Detecta si en un instante hay un ataque nuevo en un tono concreto (CQT)."""
    MIDI_MIN = 24

    def __init__(self, ruta: Path):
        import librosa
        y, self.sr = librosa.load(str(ruta), sr=22050, mono=True)
        self.hop = 256
        C = np.abs(librosa.cqt(y, sr=self.sr, hop_length=self.hop,
                               fmin=librosa.midi_to_hz(self.MIDI_MIN), n_bins=84))
        self.db = 20 * np.log10(C + 1e-6)

    def hay_ataque(self, tono: int, t: float, umbral_db: float = 3.0) -> bool:
        b = int(tono) - self.MIDI_MIN
        if not 0 <= b < self.db.shape[0]:
            return True
        f = int(t * self.sr / self.hop)
        w = 6  # ~70 ms
        antes = self.db[b, max(0, f - w):f + 1]
        despues = self.db[b, f:f + w]
        if antes.size == 0 or despues.size == 0:
            return True
        # La energía en ese tono baja y vuelve a subir -> la nota se volvió a tocar
        return despues.max() - antes.min() > umbral_db


def transcribir_mono(ruta: Path, stem: str) -> list[Nota]:
    """Transcripción de instrumentos de una sola voz (voz, bajo) con pYIN.

    pYIN sigue la frecuencia fundamental cuadro a cuadro (~12 ms). Las notas se cortan
    cuando cambia la altura de forma estable, cuando hay silencio o cuando hay un
    ataque nuevo (sílaba o nota repetida). El vibrato se guarda como pitch bend.
    """
    import librosa
    from scipy.ndimage import median_filter

    sr, hop = 22050, 256
    y, _ = librosa.load(str(ruta), sr=sr, mono=True)
    lo, hi = RANGO_NOTAS.get(stem, (24, 96))
    f0, voz, prob = librosa.pyin(y, fmin=librosa.midi_to_hz(lo), fmax=librosa.midi_to_hz(hi), sr=sr,
                                 frame_length=2048 if stem != "bass" else 4096, hop_length=hop,
                                 resolution=0.05, max_transition_rate=60 if stem == "vocals" else 120)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    rms_db = 20 * np.log10(rms + 1e-6)
    ref = np.percentile(rms_db, 98)
    n = min(len(f0), len(rms_db))
    f0, voz, prob, rms_db = f0[:n], voz[:n], prob[:n], rms_db[:n]
    activo = voz & (rms_db > ref - 38) & (prob > 0.15)
    midi_c = np.where(activo, librosa.hz_to_midi(np.where(activo, f0, 440.0)), np.nan)
    # altura entera estable (mediana de ~60 ms) y sin huecos de 1-2 cuadros
    redondo = np.where(activo, np.round(np.nan_to_num(midi_c)), -1).astype(int)
    redondo = median_filter(redondo, size=5, mode="nearest")
    redondo[~activo] = -1
    # ataques: subida de energía o de flujo espectral
    ataques = set(librosa.onset.onset_detect(y=y, sr=sr, hop_length=hop, backtrack=True, units="frames",
                                             delta=0.07))
    def subida(i):
        a = rms_db[max(0, i - 4):i + 1]
        b = rms_db[i:i + 5]
        return (b.max() - a.min()) if a.size and b.size else 0
    notas: list[Nota] = []
    ini = None
    tono = -1
    min_frames = 4  # ~46 ms
    def cerrar(fin):
        if ini is not None and tono >= 0 and fin - ini >= min_frames:
            seg = midi_c[ini:fin]
            seg = seg[~np.isnan(seg)]
            if seg.size:
                altura = int(np.round(np.median(seg)))
                vel = int(np.clip(127 + (np.max(rms_db[ini:fin]) - ref) * 2.2, 25, 127))
                t0, t1 = ini * hop / sr, fin * hop / sr
                bends = []
                paso = max(1, (fin - ini) // 24)
                for k in range(ini, fin, paso):
                    if not np.isnan(midi_c[k]):
                        bends.append((k * hop / sr, int(np.clip((midi_c[k] - altura) / 2 * 8191, -8192, 8191))))
                if bends and max(abs(b[1]) for b in bends) < 400:
                    bends = []
                notas.append(Nota(t0, t1, altura, vel, bends))
    for i in range(n):
        t = redondo[i]
        if t != tono:
            # un cambio de altura tiene que durar al menos 3 cuadros para ser una nota nueva
            if t >= 0 and tono >= 0 and i + 3 <= n and not np.all(redondo[i:i + 3] == t):
                continue
            cerrar(i)
            ini, tono = (i, t) if t >= 0 else (None, -1)
        elif t >= 0 and i in ataques and ini is not None and i - ini >= min_frames and subida(i) > 5:
            cerrar(i)
            ini = i
    cerrar(n)
    return notas


def unir_notas_partidas(notas: list[Nota], ataques: "AtaquesPorTono", hueco: float = 0.03) -> list[Nota]:
    """Basic Pitch a veces corta una nota larga en dos: se vuelven a unir,
    salvo que en el audio haya un ataque real (nota repetida)."""
    por_tono: dict[int, list[Nota]] = {}
    for n in sorted(notas, key=lambda n: n.inicio):
        lista = por_tono.setdefault(n.tono, [])
        hay_ataque = ataques.hay_ataque(n.tono, n.inicio)
        if lista and n.inicio - lista[-1].fin < hueco and not hay_ataque:
            lista[-1].fin = max(lista[-1].fin, n.fin)
            lista[-1].bends += n.bends
        else:
            lista.append(n)
    res = [n for l in por_tono.values() for n in l]
    res.sort(key=lambda n: (n.inicio, n.tono))
    return res


def forzar_monofonia(notas: list[Nota]) -> list[Nota]:
    """Para voz/bajo: si se solapan notas, deja la más fuerte y recorta el resto."""
    res: list[Nota] = []
    for n in sorted(notas, key=lambda n: n.inicio):
        if res and n.inicio < res[-1].fin - 0.03:
            prev = res[-1]
            if n.velocidad > prev.velocidad or n.fin - n.inicio > prev.fin - prev.inicio:
                prev.fin = n.inicio
                if prev.fin - prev.inicio < 0.05:
                    res.pop()
                res.append(n)
            # si no, la nota nueva (probable armónico) se descarta
        else:
            res.append(n)
    return res


def ajustar_velocidades(notas: list[Nota], ruta: Path, categoria: str | None = None):
    """Recalcula la velocidad de cada nota con el audio real del stem.
    3.13: motor de velocity (velocidad.py: amplitud + timbre + ataque + contexto). Prueba independiente (b2test,
    8.842 notas): error medio 5,5 -> 5,1 y correlación dentro de cada instrumento piano 0,37 -> 0,67, bajo 0,67 -> 0,86.
    Si no está, el modelo anterior (musica/sincronia.py) y, si tampoco, la fórmula de energía."""
    import librosa
    if not notas:
        return
    y, sr = librosa.load(str(ruta), sr=22050, mono=True)
    try:
        import velocidad
        # 3.14: la velocity musical ya no entra en las decisiones (se escribe al final, ver velocidad_final)
        if velocidad.disponible() and velocidad.modo() == "musical":
            vs = velocidad.predecir([[n.inicio, n.fin, n.tono] for n in notas], y, sr, categoria or "other")
            if vs:
                for n, v in zip(notas, vs):
                    n.velocidad = int(v)
                return
    except Exception as e:  # noqa: BLE001
        print("      Aviso: motor de velocity no disponible:", e)
    # Modelo aprendido con pares MIDI+audio (musica/sincronia.py): error medio 6 frente a 37 de la fórmula
    try:
        from musica.sincronia import velocity_desde_audio
        vs = velocity_desde_audio([[n.inicio, n.fin, n.tono, n.velocidad] for n in notas], y, sr)
    except Exception as e:  # noqa: BLE001 - si algo falla, se usa la fórmula de siempre
        print("      Aviso: modelo de velocity no disponible:", e)
        vs = None
    if vs:
        for n, v in zip(notas, vs):
            n.velocidad = int(v)
        return
    hop = 256
    rms = librosa.feature.rms(y=y, hop_length=hop)[0]
    db = 20 * np.log10(rms + 1e-9)
    ref = np.percentile(db, 99)
    for n in notas:
        a = int(n.inicio * sr / hop)
        b = max(a + 1, int(min(n.fin, n.inicio + 0.15) * sr / hop))
        e = db[a:b].max() if a < len(db) else -80
        # -40 dB -> vel 20, 0 dB -> vel 127
        v = 127 + (e - ref) * (107 / 40)
        n.velocidad = int(np.clip(round(0.5 * v + 0.5 * n.velocidad), 1, 127))


# ----------------------------------------------------------------------------
# 3. Separación por timbre dentro de un stem
# ----------------------------------------------------------------------------
def separar_por_timbre(notas: list[Nota], ruta: Path, max_timbres: int) -> list[list[Nota]]:
    """Agrupa las notas por su timbre. Devuelve una lista de grupos de notas."""
    import librosa
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    if max_timbres <= 1 or len(notas) < 30:
        return [notas]

    y, sr = librosa.load(str(ruta), sr=22050, mono=True)
    n_fft, hop = 4096, 256
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    flat_all = librosa.feature.spectral_flatness(S=S)[0]
    feats = []
    for n in notas:
        # Perfil de armónicos (independiente del tono): energía de cada armónico
        # relativa a la fundamental, en el ataque y en el cuerpo de la nota.
        f0 = librosa.midi_to_hz(n.tono)
        a = int(n.inicio * sr / hop) + 1
        b = max(a + 2, int(min(n.fin, n.inicio + 0.3) * sr / hop))
        seg = S[:, a:b]
        perfil = []
        for k in range(1, 13):
            fk = f0 * k
            if fk >= sr / 2 - 50:
                perfil.append(-60.0)
                continue
            m = np.abs(freqs - fk) <= max(fk * 0.03, 6)
            perfil.append(20 * np.log10(seg[m].max() + 1e-9) if m.any() else -60.0)
        perfil = np.array(perfil)
        perfil = np.clip(perfil - perfil[0], -60, 30)
        env = seg.sum(0)
        decaimiento = np.log((env[-1] + 1e-9) / (env.max() + 1e-9))
        feats.append(np.concatenate([perfil, [flat_all[a:b].mean() * 50, decaimiento]]))
    X = StandardScaler().fit_transform(np.nan_to_num(np.array(feats)))

    mejor_k, mejor_s, mejor_lab = 1, 0.25, None  # exige una separación mínima clara
    for k in range(2, max_timbres + 1):
        if len(notas) < k * 15:
            break
        km = KMeans(n_clusters=k, n_init=10, random_state=0).fit(X)
        s = silhouette_score(X, km.labels_, sample_size=min(2000, len(X)), random_state=0)
        tamanos = np.bincount(km.labels_)
        if tamanos.min() < max(8, 0.04 * len(notas)):
            continue
        if s > mejor_s:
            mejor_k, mejor_s, mejor_lab = k, s, km.labels_
    if mejor_lab is None:
        return [notas]

    lab = mejor_lab
    grupos = [[n for n, l in zip(notas, lab) if l == g] for g in range(mejor_k)]
    grupos = [g for g in grupos if g]
    # Ordena por tono medio (grave -> agudo)
    grupos.sort(key=lambda g: np.mean([n.tono for n in g]))
    print(f"      {ruta.stem}: {len(grupos)} timbres distintos (silhouette={mejor_s:.2f})")
    return grupos


# ----------------------------------------------------------------------------
# 4. Transcripción de batería
# ----------------------------------------------------------------------------
GM_BATERIA = {
    "bombo": 36, "caja": 38, "hihat_cerrado": 42, "hihat_abierto": 46,
    "plato": 49, "ride": 51, "tom_grave": 45, "tom_agudo": 48,
}


def transcribir_bateria(ruta: Path) -> list[Nota]:
    import librosa
    y, sr = librosa.load(str(ruta), sr=SR, mono=True)
    if y.size == 0:
        return []
    hop = 256
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

    def banda(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return S[m].sum(0)

    def media(lo, hi, seg):  # energía media por bin (comparable entre bandas)
        m = (freqs >= lo) & (freqs < hi)
        return S[m][:, seg].mean()

    bandas = {
        "sub": banda(30, 120),
        "low": banda(120, 300),
        "mid": banda(300, 2500),
        "high": banda(5000, 16000),
    }

    def onsets(env, delta):
        envd = np.maximum(0, np.diff(np.log1p(env), prepend=0))
        return librosa.onset.onset_detect(
            onset_envelope=envd, sr=sr, hop_length=hop, units="frames",
            backtrack=False, delta=delta, wait=3,
        )

    notas: list[Nota] = []
    flat = librosa.feature.spectral_flatness(S=S)[0]

    def vel(env, f):
        ref = np.percentile(env, 99.5) + 1e-9
        return int(np.clip(30 + 97 * (env[min(f + 1, len(env) - 1)] / ref) ** 0.6, 1, 127))

    # Bombo: energía sub-grave
    for f in onsets(bandas["sub"], 0.25):
        t = f * hop / sr
        notas.append(Nota(t, t + 0.1, GM_BATERIA["bombo"], vel(bandas["sub"], f)))

    # Caja / toms: banda media; caja si hay mucho ruido (planitud alta)
    for f in onsets(bandas["mid"] + bandas["low"], 0.3):
        t = f * hop / sr
        seg = slice(f, min(f + 6, S.shape[1]))
        e_sub, e_low = media(30, 120, seg), media(120, 300, seg)
        e_mid, e_high = media(300, 2500, seg), media(5000, 16000, seg)
        if e_sub > 8 * max(e_mid, e_low):   # es solo el bombo
            continue
        if e_high > 1.5 * e_mid:            # es un platillo / hi-hat
            continue
        ruido = flat[seg].mean()
        rel_low = bandas["low"][seg].sum() / (bandas["mid"][seg].sum() + 1e-9)
        if ruido > 0.08 or rel_low < 0.6:
            tono = GM_BATERIA["caja"]
        else:
            tono = GM_BATERIA["tom_grave"] if rel_low > 1.5 else GM_BATERIA["tom_agudo"]
        notas.append(Nota(t, t + 0.1, tono, vel(bandas["mid"], f)))

    cajas = np.array([n.inicio for n in notas if n.tono == GM_BATERIA["caja"]])

    # Platillos: banda alta; según la duración de la cola: cerrado / abierto / plato
    alta = bandas["high"]
    for f in onsets(alta, 0.2):
        t = f * hop / sr
        seg = slice(f, min(f + 6, S.shape[1]))
        if cajas.size and np.min(np.abs(cajas - t)) < 0.03 and media(5000, 16000, seg) < 1.5 * media(300, 2500, seg):
            continue
        pico = alta[f:f + 3].max() + 1e-9
        fin = f
        while fin < len(alta) - 1 and alta[fin] > 0.3 * pico and fin - f < 400:
            fin += 1
        dur = (fin - f) * hop / sr
        if dur < 0.12:
            tono = GM_BATERIA["hihat_cerrado"]
        elif dur < 0.45:
            tono = GM_BATERIA["hihat_abierto"]
        else:
            tono = GM_BATERIA["plato"]
        notas.append(Nota(t, t + 0.1, tono, vel(alta, f)))

    notas.sort(key=lambda n: n.inicio)
    return notas


# ----------------------------------------------------------------------------
# 5. Escritura del MIDI
# ----------------------------------------------------------------------------
def detectar_tempo(ruta: Path) -> float:
    """Tempo exacto de toda la canción (tempo.py). Si falla, el estimador de librosa de antes."""
    try:
        import tempo as T
        t = T.de_archivo(ruta)
        if 40 < t < 250:
            return t
    except Exception:  # noqa: BLE001
        pass
    import librosa
    y, sr = librosa.load(str(ruta), sr=22050, mono=True, duration=120)
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    tempo = float(np.atleast_1d(tempo)[0])
    return tempo if 40 < tempo < 250 else 120.0


def crear_instrumento(nombre: str, programa: int, notas: list[Nota], es_bateria=False):
    import pretty_midi
    inst = pretty_midi.Instrument(program=programa, is_drum=es_bateria, name=nombre)
    for n in notas:
        if n.fin - n.inicio <= 0:
            continue
        inst.notes.append(pretty_midi.Note(n.velocidad, int(n.tono), float(n.inicio), float(n.fin)))
        for t, p in n.bends:
            inst.pitch_bends.append(pretty_midi.PitchBend(int(np.clip(p, -8192, 8191)), float(t)))
        if n.bends:  # vuelve a centro al terminar la nota
            inst.pitch_bends.append(pretty_midi.PitchBend(0, float(n.fin)))
    inst.pitch_bends.sort(key=lambda b: b.time)
    return inst


def categoria(stem: str) -> str:
    """'bass', 'bass_2', 'vocals_coros'... -> categoría del instrumento."""
    base = stem.split("_")[0]
    return base if base in STEM_INFO else "other"


# objetivo "sonido idéntico" (medido con 6 canciones reales y 12 con partitura, ver README)
OBJETIVO_SONIDO = {"sensibilidad": 0.75, "cambiar_notas": True}


def elegir_dispositivo(dispositivo: str | None = None) -> str:
    if dispositivo:
        return dispositivo
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def convertir(entrada: Path, salida: Path, modelo: str = "htdemucs_6s", dispositivo: str | None = None,
              max_timbres: int = 1, sensibilidad: float = 1.0, stems_existentes: Path | None = None,
              progreso=None, corregir_ia: bool = True, perfil: str = "mezcla", transcriptor: str = "auto",
              objetivo: str = "notas", estilo: str = "general") -> dict:
    """Convierte una canción a MIDI. `progreso(fraccion, mensaje)` informa del avance.
    objetivo: "notas" (las notas más fieles a lo tocado, por defecto) o "sonido" (el MIDI que, tocado con sus
    sonidos, más se parece a la canción: detección más permisiva y la escucha también añade/quita notas).
    Medido: "sonido" sube el parecido de la reconstrucción y baja la exactitud de notas (ver README).
    Devuelve un dict con tempo, pistas (con sus notas) y rutas de los archivos."""
    import pretty_midi
    if objetivo == "sonido":
        sensibilidad *= OBJETIVO_SONIDO["sensibilidad"]

    def avisar(frac, msg):
        print(f"[{int(frac * 100):3d}%] {msg}")
        if progreso:
            progreso(frac, msg)

    salida = Path(salida)
    salida.mkdir(parents=True, exist_ok=True)

    nombres_stems = {}
    if stems_existentes:
        stems = {p.stem: p for p in sorted(Path(stems_existentes).glob("*.wav"))}
        meta_stems = Path(stems_existentes) / "stems.json"
        if meta_stems.exists():
            nombres_stems = json.loads(meta_stems.read_text())
        avisar(0.35, "Usando stems existentes")
    else:
        disp = elegir_dispositivo(dispositivo)
        avisar(0.02, f"Separando instrumentos con Demucs ({disp})...")
        nombre_disp = {"cuda": "GPU NVIDIA", "mps": "GPU de Apple", "cpu": "CPU"}.get(disp, disp)
        ultimo = [-1]

        def avance(f):    # cada 5 % (y deja cancelar entre trozos)
            pct = int(f * 100) // 5 * 5
            if pct != ultimo[0]:
                ultimo[0] = pct
                avisar(0.02 + 0.33 * f, f"Separando instrumentos ({nombre_disp}): {pct} %")
        stems = separar_stems(entrada, salida / "stems", modelo, disp, al_avanzar=avance)
        avisar(0.35, "Instrumentos separados")

    ref_tempo = entrada if Path(entrada).exists() else stems.get("drums", next(iter(stems.values())))
    tempo = detectar_tempo(ref_tempo)
    avisar(0.38, f"Tempo detectado: {tempo:.1f} BPM")
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)
    (salida / "por_stem").mkdir(exist_ok=True)

    resumen = {"tempo": tempo, "pistas": [], "stems": {}, "perfil": perfil,
               "estilo": estilo if estilo in ("general", "electronica") else "general"}
    prioridad = ["vocals", "piano", "guitar", "other", "bass", "drums"]
    orden = sorted(stems, key=lambda s: (prioridad.index(categoria(s)), s))
    for i, stem in enumerate(orden):
        ruta = stems[stem]
        cat = categoria(stem)
        info = dict(STEM_INFO[cat])
        if stem in nombres_stems:
            info["nombre"] = nombres_stems[stem]
        elif stem != cat:
            info["nombre"] = f"{info['nombre']} {stem.split('_', 1)[1]}"
        frac = 0.40 + 0.45 * i / max(1, len(orden))
        if es_silencio(ruta):
            avisar(frac, f"{info['nombre']}: vacío, se omite")
            continue
        avisar(frac, f"Transcribiendo {info['nombre']}...")
        resumen["stems"][stem] = str(ruta)

        pm_stem = pretty_midi.PrettyMIDI(initial_tempo=tempo)
        if cat == "drums":
            import bateria_ia
            mb = bateria_ia.cargar_modelo()
            if mb is not None:
                notas = [Nota(t, t + 0.1, p, v) for t, p, v in bateria_ia.transcribir(ruta, mb)]
            else:
                notas = transcribir_bateria(ruta)
            instrumentos = [crear_instrumento(info["nombre"], 0, notas, es_bateria=True)]
        else:
            notas, metodo = None, "basic_pitch"
            if transcriptor in ("auto", "combinado") and perfil != "limpio":
                notas = transcribir_combinado(ruta, cat, forzar=transcriptor == "combinado")
                metodo = "combinado" if notas is not None else metodo
            if notas is None and (transcriptor == "ia" or (transcriptor == "auto" and perfil != "limpio")):
                notas = transcribir_ia(ruta, cat, sensibilidad, forzar=transcriptor == "ia")
                metodo = "ia" if notas is not None else metodo
            resumen.setdefault("transcriptor", {})[stem] = metodo
            if notas is None:
                notas = transcribir_melodico(ruta, cat, sensibilidad)
            ajustar_velocidades(notas, ruta, cat)
            max_t = 1 if cat in ("bass", "piano") or perfil == "limpio" else max_timbres
            grupos = separar_por_timbre(notas, ruta, max_t)
            progs = PROGRAMAS_EXTRA.get(cat, [info["programa"]])
            instrumentos = []
            for j, g in enumerate(grupos):
                nombre = info["nombre"] if len(grupos) == 1 else f"{info['nombre']} {j + 1}"
                prog = info["programa"] if j == 0 else progs[j % len(progs)]
                instrumentos.append(crear_instrumento(nombre, prog, g))

        for inst in instrumentos:
            pm.instruments.append(inst)
            pm_stem.instruments.append(inst)
            resumen["pistas"].append({
                "stem": stem, "nombre": inst.name, "programa": inst.program, "bateria": inst.is_drum,
                "notas": [[round(n.start, 4), round(n.end, 4), n.pitch, n.velocity] for n in inst.notes],
            })
            avisar(frac, f"{inst.name}: {len(inst.notes)} notas")
        pm_stem.write(str(salida / "por_stem" / f"{stem}.mid"))

    final = salida / f"{Path(entrada).stem}.mid"
    pm.write(str(final))
    resumen["midi"] = str(final)
    resumen["duracion"] = round(pm.get_end_time(), 3)
    (salida / "resumen.json").write_text(json.dumps(resumen, ensure_ascii=False))

    if corregir_ia:
        avisar(0.86, "Corrigiendo con IA...")
        from corrector import corregir
        if stems_existentes and not (salida / "stems").exists():
            (salida / "stems").mkdir()
            import shutil
            for st, ruta in stems.items():
                shutil.copy(ruta, salida / "stems" / f"{st}.wav")
        corr = corregir(salida, audio_mezcla=Path(entrada) if Path(entrada).exists() else None,
                        progreso=lambda f, m: avisar(0.86 + 0.13 * f, m))
        resumen["correccion"] = {"midi": corr["midi"], "cambios": len(corr["cambios"])}
    try:
        import estructura
        avisar(0.99, "Buscando las partes de la canción (intro, coro, drop...)...")
        estructura.detectar(salida, Path(entrada) if Path(entrada).exists() else next(iter(stems.values())))
    except Exception as e:
        print("No se pudieron detectar las partes:", e)
    try:
        import sonidos
        avisar(0.993, "Recortando los sonidos de cada instrumento (y de cada parte)...")
        sonidos.extraer(salida)
    except Exception as e:  # no impide tener el MIDI
        print("No se pudieron recortar los sonidos:", e)
    if corregir_ia and (salida / "correccion.json").exists() and (salida / "sonidos" / "sonidos.json").exists():
        try:
            import escucha
            avisar(0.996, "Escuchando la reconstrucción y comparándola con la canción...")
            escucha.mejorar(salida, cambiar_notas=OBJETIVO_SONIDO["cambiar_notas"] if objetivo == "sonido" else None,
                            velocidad_musical=objetivo != "sonido")
        except Exception as e:
            print("No se pudo hacer la escucha:", e)
    try:
        velocidad_final(salida, objetivo)
    except Exception as e:  # noqa: BLE001 - el MIDI ya existe con la velocity de decisión
        print("No se pudo poner la velocity musical:", e)
    if corregir_ia and (salida / "correccion.json").exists():
        try:      # versión Expresiva (glide y vibrato medidos como pitch bend); la corregida no cambia
            import expresion
            avisar(0.998, "Midiendo glides y vibratos (versión Expresiva)...")
            expresion.crear(salida, Path(entrada).stem)
        except Exception as e:  # noqa: BLE001
            print("No se pudo crear la versión Expresiva:", e)
    avisar(1.0, "Listo")
    return resumen


def velocidad_final(salida: Path, objetivo: str = "notas"):
    """3.14: la velocity musical (motor de velocity) se escribe AL FINAL, cuando ya se ha decidido qué notas hay.
    Así la velocity mejora la expresión sin poder quitar ni añadir notas. La anterior queda en `v_decision`."""
    import velocidad
    from escucha import reescribir_midi
    if velocidad.modo() != "acustica" or not velocidad.disponible():
        return
    rj = salida / "resumen.json"
    if rj.exists():
        res = json.loads(rj.read_text())
        if not any("v_decision" in p for p in res["pistas"]):
            velocidad.aplicar_musical(salida, res["pistas"])
            rj.write_text(json.dumps(res, ensure_ascii=False))
            if res.get("midi"):
                reescribir_midi(Path(res["midi"]), res["pistas"])
            for st in {p["stem"] for p in res["pistas"]}:
                reescribir_midi(salida / "por_stem" / f"{st}.mid", [p for p in res["pistas"] if p["stem"] == st])
    cj = salida / "correccion.json"
    if cj.exists() and objetivo != "sonido":          # con objetivo «sonido» se queda la ganancia de la escucha
        datos = json.loads(cj.read_text())
        if not any("v_decision" in p for p in datos["pistas"]):     # la escucha no llegó a ponerla
            velocidad.aplicar_musical(salida, datos["pistas"])
            cj.write_text(json.dumps(datos, ensure_ascii=False))
            if datos.get("midi"):
                reescribir_midi(Path(datos["midi"]), datos["pistas"])


def main():
    ap = argparse.ArgumentParser(description="Convierte música (p. ej. generada por IA) a MIDI multipista.")
    ap.add_argument("entrada", type=Path, help="Archivo de audio (mp3, wav, flac...)")
    ap.add_argument("-o", "--salida", type=Path, default=None, help="Carpeta de salida")
    ap.add_argument("--modelo", default="htdemucs_6s",
                    help="Modelo Demucs: htdemucs_6s (6 stems, por defecto), htdemucs_ft (4 stems, más limpio)")
    ap.add_argument("--dispositivo", default=None, help="cpu / cuda / mps (auto por defecto)")
    ap.add_argument("--max-timbres", type=int, default=1,
                    help="Máximo de sub-pistas por timbre en cada stem (1 = no dividir)")
    ap.add_argument("--sensibilidad", type=float, default=1.0,
                    help="<1 detecta más notas (más ruido), >1 detecta menos (más limpio)")
    ap.add_argument("--sin-correccion", action="store_true", help="No aplicar la corrección con IA")
    ap.add_argument("--stems-existentes", type=Path, default=None,
                    help="Carpeta con stems ya separados (drums.wav, bass.wav...) para saltar Demucs")
    args = ap.parse_args()
    if not args.entrada.exists() and args.stems_existentes is None:
        sys.exit(f"No existe: {args.entrada}")
    salida = args.salida or Path(args.entrada.stem + "_midi")
    r = convertir(args.entrada, salida, args.modelo, args.dispositivo, args.max_timbres,
                  args.sensibilidad, args.stems_existentes, corregir_ia=not args.sin_correccion)
    print(f"MIDI completo: {r['midi']}")
    if r.get("correccion"):
        print(f"MIDI corregido con IA: {r['correccion']['midi']} ({r['correccion']['cambios']} cambios)")


if __name__ == "__main__":
    main()
