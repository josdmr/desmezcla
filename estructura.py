#!/usr/bin/env python3
"""
estructura.py - Detecta las partes de la canción (intro, verso, coro/drop, puente, outro...).

1. Compases: pulsos del audio + fase del compás (dónde cae el tiempo 1) usando el bombo.
2. Por compás: armonía (croma), timbre (MFCC), energía y qué instrumentos tocan (del MIDI).
3. Límites: cambios bruscos en la matriz de autosimilitud (novedad de Foote), preferentemente
   en múltiplos de 4 compases (las frases musicales suelen durar 4, 8 o 16 compases).
4. Partes repetidas: secciones parecidas reciben la misma letra (A, B, C...).
5. Nombres: según energía, voz, batería, posición y repetición.

  python estructura.py carpeta_salida audio_mezcla
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SR = 22050
HOP = 512
RETRASO_PULSO = -0.019  # corrección fija de la fase del pulso (calibrada con canciones de compás conocido)
# un color por tipo de sección (Intro, Verso, Pre-coro, Coro, Drop, Build-up, Break, Puente, Instrumental, Outro)
COLORES = ["#7A8BA8", "#4C8DF6", "#9B6BE8", "#F05D7A", "#F5A524", "#E07B39", "#3FB6A8", "#2FA36B", "#5AA7D6", "#8A94A6"]


def compases(y: np.ndarray, tempo_ref: float, bombos: list[float], retraso: float = RETRASO_PULSO):
    """Rejilla de compases de tempo constante (la música hecha en FL o con IA no cambia de tempo).

    Devuelve (bordes_de_compás, duración_compás).
    - tempo: exacto, plegando toda la canción (tempo.py);
    - fase del pulso: donde se repiten los ataques de los GRAVES (el bombo), o de toda la mezcla si los graves no
      marcan el pulso;
    - tiempo 1: el pulso donde más cambia la armonía (los acordes cambian al empezar el compás).
    Medido en 8 canciones reales hechas en FL + 48 del banco: tempo ±0,2 % en todas, pulso a menos de 30 ms en
    todas, tiempo 1 correcto en 7 de 8 reales y 48 de 48 del banco (antes: tempo 0 % y compases mal en 7 de 8).
    """
    import librosa
    dur = len(y) / SR
    try:
        import tempo as T
        bpm = T.estimar(y, SR)
    except Exception:  # noqa: BLE001
        bpm = float(tempo_ref or 120)
    beat = 60.0 / bpm
    # fase del pulso (resolución ~6 ms)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=128)) ** 2
    L = librosa.power_to_db(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=64, fmax=8000))
    fm = librosa.mel_frequencies(n_mels=64, fmax=8000)
    fps = SR / 128

    def flujo(sel):
        d = np.maximum(0, np.diff(L[sel], axis=1, prepend=L[sel][:, :1])).mean(0)
        return np.maximum(d - np.convolve(d, np.ones(64) / 64, mode="same"), 0)

    def fase(env, bins=192):
        f = (np.arange(len(env)) / (beat * fps)) % 1.0
        h = np.bincount((f * bins).astype(int), weights=env, minlength=bins)
        h = np.convolve(np.r_[h[-3:], h, h[:3]], np.ones(5) / 5, mode="same")[3:-3]
        return int(np.argmax(h)) / bins * beat, float(h.max() / (h.mean() + 1e-9))

    f_g, n_g = fase(flujo(fm < 200))
    f_t, n_t = fase(flujo(np.ones(64, bool)))
    f0 = ((f_g if n_g >= 0.8 * n_t else f_t) - retraso) % beat
    pulsos = np.arange(f0, dur, beat)
    # tiempo 1: cambio de armonía entre pulsos seguidos
    croma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    fpc = SR / HOP
    cb = []
    for a, b in zip(pulsos[:-1], pulsos[1:]):
        x = croma[:, int(a * fpc):max(int(a * fpc) + 1, int(b * fpc))].mean(1)
        cb.append(x / (np.linalg.norm(x) + 1e-9))
    cb = np.array(cb) if cb else np.zeros((1, 12))
    cambio = np.r_[0, 1 - np.sum(cb[1:] * cb[:-1], 1)]
    if len(cambio) >= 8:
        fase_c = int(np.argmax([cambio[k::4].mean() for k in range(4)]))
    else:
        fase_c = 0
    inicios = pulsos[fase_c::4]
    if inicios[0] > 0.05:  # anacrusa: compás incompleto al principio
        inicios = np.concatenate([[max(0.0, inicios[0] - 4 * beat)], inicios])
    bordes = np.concatenate([inicios, [min(dur, inicios[-1] + 4 * beat)]])
    return bordes, 4 * beat


def rasgos_por_compas(y, bordes, pistas):
    import librosa
    croma = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
    mfcc = librosa.feature.mfcc(y=y, sr=SR, hop_length=HOP, n_mfcc=14)
    rms = librosa.feature.rms(y=y, hop_length=HOP)[0]
    cat = lambda st: st.split("_")[0] if st.split("_")[0] in ("vocals", "drums", "bass", "piano", "guitar") else "other"
    filas, energia, presencia = [], [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        fa, fb = int(a * SR / HOP), max(int(a * SR / HOP) + 1, int(b * SR / HOP))
        c = croma[:, fa:fb].mean(1)
        c = c / (np.linalg.norm(c) + 1e-9)
        m = mfcc[1:, fa:fb].mean(1)
        e = 20 * np.log10(rms[fa:fb].mean() + 1e-9)
        pres = {}
        for p in pistas:
            k = cat(p["stem"])
            n = sum(1 for nt in p["notas"] if a <= nt[0] < b)
            pres[k] = pres.get(k, 0) + n
        filas.append((c, m))
        energia.append(e)
        presencia.append(pres)
    return filas, np.array(energia), presencia


def novedad(S: np.ndarray, L: int = 4) -> np.ndarray:
    """Novedad de Foote con un kernel de tablero gaussiano de 2L compases."""
    n = S.shape[0]
    k = np.zeros((2 * L, 2 * L))
    g = np.exp(-0.5 * (np.linspace(-1, 1, 2 * L) * 2) ** 2)
    for i in range(2 * L):
        for j in range(2 * L):
            signo = 1 if (i < L) == (j < L) else -1
            k[i, j] = signo * g[i] * g[j]
    pad = np.pad(S, L, mode="edge")
    nov = np.array([np.sum(pad[i:i + 2 * L, i:i + 2 * L] * k) for i in range(n)])
    nov = np.maximum(nov, 0)
    return nov / (nov.max() + 1e-9)


# Parámetros del detector (ajustados con pruebas/evaluar_partes.py sobre el banco v2)
PARAMS = {"umbral": 1.0, "peso_nov": 0.3, "dist_min": 2, "largo_max": 20, "rep_pct": 80,
          "corte_coro": 0.3, "nivel_drop": 0.65, "activo_db": 26, "min_largo": 4, "unir_iguales": True, "usar_tipos": False}


def actividad_stems(salida: Path, bordes: np.ndarray, activo_db: float = 26):
    """Nivel (dB) de cada stem en cada compás y si está sonando."""
    import librosa
    niveles, activos = {}, {}
    for w in sorted((Path(salida) / "stems").glob("*.wav")):
        y, _ = librosa.load(str(w), sr=SR, mono=True)
        db = []
        for a, b in zip(bordes[:-1], bordes[1:]):
            seg = y[int(a * SR):max(int(a * SR) + 1, int(b * SR))]
            db.append(20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) if seg.size else -120)
        db = np.array(db)
        pico = np.percentile(db, 95)
        if pico < -60:
            continue
        st = w.stem.split("_")[0]
        st = st if st in ("vocals", "drums", "bass", "piano", "guitar") else "other"
        on = db > max(-60.0, pico - activo_db)
        if st in niveles:  # varios stems de la misma categoría: se combinan
            niveles[st] = np.maximum(niveles[st], db)
            activos[st] = activos[st] | on
        else:
            niveles[st], activos[st] = db, on
    # la voz con huecos de un compás (respiraciones) cuenta como continua
    if "vocals" in activos:
        v = activos["vocals"].copy()
        for i in range(1, len(v) - 1):
            if not v[i] and v[i - 1] and v[i + 1]:
                v[i] = True
        activos["vocals"] = v
    return niveles, activos


PESO = {"vocals": 1.3, "drums": 1.0, "bass": 1.0, "guitar": 0.3, "piano": 0.3, "other": 0.3}


# ----------------------------------------------------------------------------- modelos aprendidos
RUTA_MODELO = Path(__file__).resolve().parent / "modelos" / "partes.joblib"
CATS6 = ["vocals", "drums", "bass", "piano", "guitar", "other"]
GRUPOS = ["Intro", "Verso", "Subida", "Coro", "Drop", "Break", "Outro"]
A_GRUPO = {"Intro": "Intro", "Verso": "Verso", "Pre-coro": "Subida", "Build-up": "Subida", "Coro": "Coro",
           "Drop": "Drop", "Instrumental": "Drop", "Break": "Break", "Puente": "Break", "Outro": "Outro"}
_modelo_partes = None


def cargar_modelo_partes():
    global _modelo_partes
    if _modelo_partes is None and RUTA_MODELO.exists():
        import joblib
        _modelo_partes = joblib.load(RUTA_MODELO)
    return _modelo_partes


def rasgos_limite(an: dict) -> np.ndarray:
    """Rasgos de cada compás para decidir si allí empieza una parte nueva."""
    nb, act, niv, e = an["nb"], an["activos"], an["niveles"], an["energia"]
    emax, emin = np.percentile(e, 95), np.percentile(e, 8)
    fase4 = max(range(4), key=lambda o: an["nov"][o::4].sum())
    fase8 = max((fase4, fase4 + 4), key=lambda o: an["nov"][o::8].sum())
    X = []
    for i in range(nb):
        f = []
        for k in CATS6:
            a = act.get(k)
            if a is None:
                f += [0, 0, 0, 0]
                continue
            l = niv[k]
            f += [float(a[i]), float(a[i - 1]) if i else 0.0,
                  float(np.clip(l[i] - l[i - 1], -30, 30) / 30) if i else 0.0,
                  float(a[i:i + 2].mean() - (a[max(0, i - 2):i].mean() if i else 0))]
        f += [(e[i] - e[i - 1]) / 10 if i else 0.0,
              (e[i:i + 4].mean() - (e[max(0, i - 4):i].mean() if i else e[i])) / 10,
              (e[i] - emin) / max(3.0, emax - emin),
              an["nov"][i], an["nov8"][i], an["puntos"][i] / 3,
              float((i - fase4) % 4 == 0), float((i - fase8) % 8 == 0), i / nb, float(i == 0)]
        X.append(f)
    return np.nan_to_num(np.array(X, dtype=float))


def rasgos_segmento(an: dict, tramos: list[tuple[int, int]], k: int) -> list[float]:
    """Rasgos de una parte (para decidir si es intro, verso, coro, drop...)."""
    a, b = tramos[k]
    nb, act, niv, e, S = an["nb"], an["activos"], an["niveles"], an["energia"], an["S"]
    emax, emin = np.percentile(e, 95), np.percentile(e, 8)
    nivel = lambda x, y: float((e[x:y].mean() - emin) / max(3.0, emax - emin))
    f = []
    for c in CATS6:
        if c in act:
            f += [float(act[c][a:b].mean()), float((niv[c][a:b].mean() - np.percentile(niv[c], 95)) / 30)]
        else:
            f += [0.0, -1.0]
    n0 = nivel(a, b)
    prev = nivel(*tramos[k - 1]) if k else n0
    sig = nivel(*tramos[k + 1]) if k + 1 < len(tramos) else n0
    sims = [float(S[a:b, x:y].mean()) for j, (x, y) in enumerate(tramos) if j != k]
    umbral = np.percentile(S, 80)
    v_prev = float(act["vocals"][tramos[k - 1][0]:tramos[k - 1][1]].mean()) if k and "vocals" in act else 0.0
    v_sig = float(act["vocals"][tramos[k + 1][0]:tramos[k + 1][1]].mean()) if k + 1 < len(tramos) and "vocals" in act else 0.0
    f += [n0, n0 - prev, sig - n0, (b - a) / 16, a / nb, b / nb, float(k == 0), float(k == len(tramos) - 1),
          sum(x > umbral for x in sims), max(sims, default=0.0), float(np.mean(e[a:b]) - np.mean(e)) / 10,
          v_prev, v_sig, (e[a:min(b, a + 2)].mean() - e[max(a, b - 2):b].mean()) / 10]
    return f


def detectar(salida: Path, audio: Path, datos: dict | None = None, params: dict | None = None,
             guardar: bool = True, solo_analisis: bool = False) -> dict:
    import librosa
    prm = {**PARAMS, **(params or {})}
    salida = Path(salida)
    if datos is None:
        for arch in ("edicion.json", "correccion.json", "resumen.json"):
            if (salida / arch).exists():
                datos = json.loads((salida / arch).read_text())
                break
    res = json.loads((salida / "resumen.json").read_text())
    pistas = datos["pistas"]
    y, _ = librosa.load(str(audio), sr=SR, mono=True)
    bombos = [n[0] for p in pistas if p["bateria"] for n in p["notas"] if n[2] in (35, 36)]
    bordes, dur_compas = compases(y, float(res.get("tempo", 120)), bombos)
    nb = len(bordes) - 1
    filas, energia, presencia = rasgos_por_compas(y, bordes, pistas)
    niveles, activos = actividad_stems(salida, bordes, prm["activo_db"])
    cats = sorted(activos)

    # matriz de autosimilitud (para repeticiones y como apoyo para los límites)
    C = np.array([f[0] for f in filas])
    M = np.array([f[1] for f in filas])
    M = (M - M.mean(0)) / (M.std(0) + 1e-9)
    A = np.array([[float(activos[k][i]) * PESO[k] for k in cats] for i in range(nb)]) if cats else np.zeros((nb, 1))
    E = ((energia - energia.max()) / 30).reshape(-1, 1)
    X = np.hstack([C * 1.2, M * 0.35, A * 0.9, E * 1.5])
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    S = Xn @ Xn.T
    nov = novedad(S, 4)
    nov8 = novedad(S, 8)

    # 1) límites: cambios de instrumentación que se mantienen (o saltos de energía)
    puntos = np.zeros(nb)
    for i in range(1, nb):
        cambiaron = [k for k in cats if activos[k][i] != activos[k][i - 1]]
        cambio = sum(PESO[k] for k in cambiaron)
        # el cambio cuenta entero si se mantiene al menos un compás más
        dura = all(activos[k][i] == activos[k][min(nb - 1, i + 1)] for k in cambiaron)
        salto = abs(energia[i] - energia[i - 1])
        puntos[i] = (cambio if dura or cambio >= 2 else cambio * 0.4) + max(0, salto - 4) * 0.12 + nov[i] * prm["peso_nov"]
    an = {"nb": nb, "activos": activos, "niveles": niveles, "energia": energia, "S": S, "nov": nov, "nov8": nov8,
          "puntos": puntos.copy(), "bordes": bordes, "dur_compas": dur_compas}
    if solo_analisis:
        return an
    modelo = cargar_modelo_partes() if prm.get("usar_modelo", True) else None
    umbral = prm["umbral"]
    if modelo is not None and "limites" in modelo:
        # el modelo aprendido da la probabilidad de que cada compás empiece una parte
        prob = modelo["limites"].predict_proba(rasgos_limite(an))[:, 1]
        puntos = prob * 3
        umbral = modelo["umbral_limite"] * 3
    limites = [0]
    for i in np.argsort(-puntos):
        if puntos[i] < umbral:
            break
        if i == 0 or nb - i < 2:
            continue
        if all(abs(i - l) >= prm["dist_min"] for l in limites):
            limites.append(int(i))
    limites = sorted(limites) + [nb]
    # 2) partes largas (>20 compases) se dividen donde más cambia
    cambio = True
    while cambio:
        cambio = False
        for a, b in zip(limites[:-1], limites[1:]):
            if b - a > prm["largo_max"]:
                interior = list(range(a + 4, b - 3))
                mejor = max(interior, key=lambda i: puntos[i] + nov[i])
                limites = sorted(limites + [mejor])
                cambio = True
                break

    # 3) partes de menos de 4 compases se unen a la vecina más parecida (salvo intro/final cortos)
    def sim_bloques(a1, b1, a2, b2):
        return float(S[a1:b1, a2:b2].mean())
    cambio = True
    while cambio and len(limites) > 2:
        cambio = False
        for k in range(len(limites) - 1):
            a, b = limites[k], limites[k + 1]
            if b - a >= prm["min_largo"] or (k == 0 and b - a >= 2) or (k == len(limites) - 2 and b - a >= 2):
                continue
            # se quita el límite más débil de los dos (el cambio menos marcado)
            if k == 0:
                limites.pop(1)
            elif k + 2 >= len(limites):
                limites.pop(k)
            else:
                pa, pb = puntos[a], puntos[b]
                if abs(pa - pb) < 0.3:
                    izq = sim_bloques(a, b, limites[k - 1], a)
                    der = sim_bloques(a, b, b, limites[k + 2])
                    limites.pop(k if izq >= der else k + 1)
                else:
                    limites.pop(k if pa < pb else k + 1)
            cambio = True
            break

    secs = []
    for a, b in zip(limites[:-1], limites[1:]):
        act = {k: float(activos[k][a:b].mean()) for k in cats}
        secs.append({"compas_inicio": a, "compas_fin": b, "inicio": round(float(bordes[a]), 3),
                     "fin": round(float(bordes[b]), 3), "energia": float(np.mean(energia[a:b])), "act": act})

    # 3) partes repetidas: misma instrumentación y diagonal parecida en la matriz
    def parecido(s1, s2):
        a1, b1, a2, b2 = s1["compas_inicio"], s1["compas_fin"], s2["compas_inicio"], s2["compas_fin"]
        L = min(b1 - a1, b2 - a2)
        mejor = 0.0
        for d in range(-2, 3):
            vals = [S[a1 + k, a2 + k + d] for k in range(L) if 0 <= a2 + k + d < nb]
            if len(vals) >= max(2, L * 0.6):
                mejor = max(mejor, float(np.mean(vals)))
        firma = sum(PESO[k] * abs(round(s1["act"][k]) - round(s2["act"][k])) for k in cats)
        return mejor - 0.25 * firma
    umbral_rep = float(np.percentile(S, prm["rep_pct"]))
    letras = []
    for i, s_ in enumerate(secs):
        mejor, letra = -1.0, None
        for j in range(i):
            p = parecido(s_, secs[j])
            if p > mejor:
                mejor, letra = p, letras[j]
        letras.append(letra if mejor > umbral_rep else chr(ord("A") + len(set(letras))))

    # 4) nombres
    # escala de energía robusta: percentiles por compás (un final en silencio no la deforma)
    emax, emin = float(np.percentile(energia, 95)), float(np.percentile(energia, 8))
    rango = max(3.0, emax - emin)
    hay_voz = "vocals" in cats and any(s_["act"].get("vocals", 0) > 0.5 for s_ in secs)
    for s_, l in zip(secs, letras):
        s_["letra"] = l
        s_["nivel"] = float(np.clip((s_["energia"] - emin) / rango, 0, 1))
        s_["voz"] = s_["act"].get("vocals", 0) > 0.5
        s_["ritmo"] = (s_["act"].get("drums", 0) + s_["act"].get("bass", 0)) / 2
    tipos_modelo = None
    if modelo is not None and "tipos" in modelo and len(secs) > 1 and prm.get("usar_tipos", True):
        tramos = [(s_["compas_inicio"], s_["compas_fin"]) for s_ in secs]
        Xs = np.array([rasgos_segmento(an, tramos, k) for k in range(len(secs))])
        tipos_modelo = [GRUPOS[int(g)] for g in modelo["tipos"].predict(np.nan_to_num(Xs))]
    # nivel de energía de las partes con voz y ritmo completo: el estribillo es la más fuerte
    vocales_llenas = [s_ for s_ in secs if s_["voz"] and s_["ritmo"] > 0.6]
    corte_coro = max((s_["nivel"] for s_ in vocales_llenas), default=1.0) - prm["corte_coro"]
    for i, s_ in enumerate(secs):
        prev = secs[i - 1] if i else None
        sig = secs[i + 1] if i + 1 < len(secs) else None
        largo = s_["compas_fin"] - s_["compas_inicio"]
        lleno = s_["ritmo"] > 0.6
        if len(secs) == 1:
            tipo = "Canción completa"
        elif i == 0 and (not lleno or s_["nivel"] < 0.5) and largo <= 16:
            tipo = "Intro"
        elif i == len(secs) - 1 and len(secs) >= 3 and (not lleno or s_["nivel"] < 0.5 or largo <= 8):
            tipo = "Outro"
        elif s_["voz"] and lleno and s_["nivel"] >= corte_coro:
            tipo = "Coro"
        elif s_["voz"] and lleno:
            tipo = "Verso"
        elif s_["voz"] and not lleno:
            tipo = "Pre-coro" if sig is not None and sig["voz"] and sig["ritmo"] > 0.6 and largo <= 8 else (
                "Verso" if s_["ritmo"] > 0.3 else "Puente")
        elif lleno and not s_["voz"]:
            if sig is not None and sig["ritmo"] > 0.6 and sig["nivel"] > s_["nivel"] + 0.1 and largo <= 8:
                tipo = "Build-up"
            elif s_["nivel"] >= prm["nivel_drop"]:
                tipo = "Drop"
            else:
                tipo = "Instrumental"
        else:  # sin ritmo y sin voz
            tipo = "Build-up" if sig is not None and sig["ritmo"] > 0.6 and s_["ritmo"] > 0.2 and largo <= 8 else "Break"
        if tipos_modelo is not None and len(secs) > 1:
            g = tipos_modelo[i]
            tipo = {"Subida": "Pre-coro" if s_["voz"] else "Build-up",
                    "Break": "Puente" if s_["voz"] else "Break"}.get(g, g)
        s_["tipo"] = tipo
    # dos partes seguidas del mismo tipo son una sola (con el modelo, solo si el límite es dudoso)
    unidas = [secs[0]]
    for s_ in secs[1:]:
        u = unidas[-1]
        limite_claro = tipos_modelo is not None and puntos[s_["compas_inicio"]] >= prm.get("limite_claro", 1.5)
        if s_["tipo"] == u["tipo"] and s_["tipo"] not in ("Intro", "Outro") and prm.get("unir_iguales", True) \
                and not limite_claro:
            la, lb = u["compas_fin"] - u["compas_inicio"], s_["compas_fin"] - s_["compas_inicio"]
            u["act"] = {k: (u["act"][k] * la + s_["act"][k] * lb) / (la + lb) for k in cats}
            u["energia"] = (u["energia"] * la + s_["energia"] * lb) / (la + lb)
            u["nivel"] = (u["nivel"] * la + s_["nivel"] * lb) / (la + lb)
            u["compas_fin"], u["fin"] = s_["compas_fin"], s_["fin"]
        else:
            unidas.append(s_)
    secs = unidas
    # letras de nuevo sobre las partes definitivas
    letras = []
    if tipos_modelo is not None and prm.get("letra_por_tipo", True):
        # con el modelo, las partes del mismo tipo son la misma parte que vuelve (coro, verso...)
        orden_tipos = []
        for s_ in secs:
            g = A_GRUPO.get(s_["tipo"], s_["tipo"])
            if g not in orden_tipos:
                orden_tipos.append(g)
            letras.append(chr(ord("A") + orden_tipos.index(g)))
    for i, s_ in enumerate(secs if not letras else []):
        mejor, letra = -1.0, None
        for j in range(i):
            p = parecido(s_, secs[j]) + (0.05 if s_["tipo"] == secs[j]["tipo"] else -0.1)
            if p > mejor:
                mejor, letra = p, letras[j]
        letras.append(letra if mejor > umbral_rep else chr(ord("A") + len(set(letras))))
    for s_, l in zip(secs, letras):
        s_["letra"] = l
    total, cuenta = {}, {}
    for s_ in secs:
        total[s_["tipo"]] = total.get(s_["tipo"], 0) + 1
    for s_ in secs:
        cuenta[s_["tipo"]] = cuenta.get(s_["tipo"], 0) + 1
        s_["nombre"] = s_["tipo"] + (f" {cuenta[s_['tipo']]}" if total[s_["tipo"]] > 1 else "")

    tipos = ["Intro", "Verso", "Pre-coro", "Coro", "Drop", "Build-up", "Break", "Puente", "Instrumental", "Outro"]
    salida_secs = [{
        "nombre": s_["nombre"], "tipo": s_["tipo"], "letra": s_["letra"],
        "color": COLORES[tipos.index(s_["tipo"]) % len(COLORES)] if s_["tipo"] in tipos else COLORES[0],
        "inicio": s_["inicio"], "fin": s_["fin"],
        "compas_inicio": s_["compas_inicio"] + 1, "compas_fin": s_["compas_fin"],
        "energia": round(float(s_["nivel"]), 3),
        "suenan": [k for k in cats if s_["act"][k] > 0.5],
    } for s_ in secs]
    out = {"secciones": salida_secs, "compases": [round(float(t), 4) for t in bordes],
           "duracion_compas": round(dur_compas, 5), "tempo": round(240 / dur_compas, 3), "automatico": True}
    if guardar:
        (salida / "secciones.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    return out


def entrenar(bancos: list[Path]):
    """Entrena los modelos de límites y de tipo con canciones que traen su estructura real."""
    import joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import GroupKFold
    XL, yL, gL, XT, yT, gT = [], [], [], [], [], []
    canciones = [d for b in bancos for d in sorted(Path(b).glob("cancion_*"))
                 if (d / "salida" / "resumen.json").exists() and "partes" in json.loads((d / "verdad.json").read_text())]
    for k, d in enumerate(canciones):
        verdad = json.loads((d / "verdad.json").read_text())
        an = detectar(d / "salida", d / "mezcla.wav", solo_analisis=True, params={"usar_modelo": False})
        bordes, nb = an["bordes"], an["nb"]
        idx = lambda t: int(np.argmin(np.abs(bordes[:-1] - t)))
        reales = sorted({idx(p["inicio"]) for p in verdad["partes"][1:]})
        y = np.zeros(nb, dtype=int)
        for r in reales:
            y[r] = 1
        XL.append(rasgos_limite(an)); yL.append(y); gL.append(np.full(nb, k))
        tramos = [(idx(p["inicio"]), max(idx(p["inicio"]) + 1, idx(p["fin"]) if p["fin"] < bordes[-1] - 0.1 else nb))
                  for p in verdad["partes"]]
        for j, p in enumerate(verdad["partes"]):
            XT.append(rasgos_segmento(an, tramos, j)); yT.append(GRUPOS.index(A_GRUPO[p["tipo"]])); gT.append(k)
        print(f"  {d.name}: {nb} compases, {len(reales)} límites, {len(tramos)} partes", flush=True)
    XL, yL, gL = np.vstack(XL), np.concatenate(yL), np.concatenate(gL)
    XT, yT, gT = np.nan_to_num(np.array(XT)), np.array(yT), np.array(gT)
    nuevo = lambda: HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
                                                   l2_regularization=1.0, random_state=0)
    # validación cruzada por canciones
    prob = np.zeros(len(yL))
    for tr, te in GroupKFold(n_splits=5).split(XL, yL, gL):
        prob[te] = nuevo().fit(XL[tr], yL[tr]).predict_proba(XL[te])[:, 1]
    mejor = (0, 0.5)
    for u in np.arange(0.15, 0.8, 0.05):
        f1 = []
        for k in np.unique(gL):
            m = gL == k
            p, t = prob[m], yL[m]
            elegidos = []
            for i in np.argsort(-p):
                if p[i] < u:
                    break
                if i > 0 and all(abs(i - x) >= 2 for x in elegidos):
                    elegidos.append(i)
            reales = list(np.where(t == 1)[0])
            tp = sum(1 for x in elegidos if any(abs(x - r) <= 1 for r in reales))
            P = tp / len(elegidos) if elegidos else 0
            R = tp / len(reales) if reales else 1
            f1.append(2 * P * R / (P + R) if P + R else 0)
        if np.mean(f1) > mejor[0]:
            mejor = (float(np.mean(f1)), float(u))
    pred = np.zeros(len(yT), dtype=int)
    for tr, te in GroupKFold(n_splits=5).split(XT, yT, gT):
        pred[te] = nuevo().fit(XT[tr], yT[tr]).predict(XT[te])
    print(f"Validación cruzada: límites F1 {mejor[0]:.3f} (umbral {mejor[1]:.2f}), tipo de parte {np.mean(pred == yT):.3f}")
    RUTA_MODELO.parent.mkdir(exist_ok=True)
    joblib.dump({"limites": nuevo().fit(XL, yL), "umbral_limite": mejor[1], "tipos": nuevo().fit(XT, yT),
                 "f1_limites_cv": mejor[0], "tipo_cv": float(np.mean(pred == yT))}, RUTA_MODELO)
    print("Modelo guardado en", RUTA_MODELO)


if __name__ == "__main__":
    if sys.argv[1:2] == ["entrenar"]:
        entrenar([Path(x) for x in sys.argv[2:]])
        sys.exit()
    r = detectar(Path(sys.argv[1]), Path(sys.argv[2]))
    for s in r["secciones"]:
        print(f"{s['nombre']:14} [{s['letra']}] compases {s['compas_inicio']:3}-{s['compas_fin']:3}  "
              f"{s['inicio']:7.2f}-{s['fin']:7.2f}s  energía {s['energia']:.2f}  suenan {','.join(s['suenan'])}")
