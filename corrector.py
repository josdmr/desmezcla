#!/usr/bin/env python3
"""
corrector.py - Corrección inteligente del MIDI transcrito.

Revisa cada nota con dos fuentes de evidencia y solo cambia algo cuando ambas
están de acuerdo:

  1. El AUDIO del stem (espectrograma CQT): ¿suena de verdad esa nota en ese
     momento? ¿suena más fuerte el semitono de al lado o la octava?
  2. La MÚSICA: tonalidad (perfiles de Krumhansl), acordes por tiempo
     (plantillas + suavizado) y choques entre instrumentos.

Correcciones:
  - limpieza   : notas diminutas, solapes de la misma nota, golpes de batería duplicados
  - fantasmas  : armónicos detectados como notas (octava/quinta encima de una nota real)
  - sin_sonido : notas que no tienen energía en el audio
  - faltantes  : notas repetidas que el transcriptor fusionó en una sola
  - semitonos  : notas fuera de tono cuando el audio confirma el semitono vecino
  - octavas    : notas en la octava equivocada
  - ritmo      : alinea cada inicio con el ataque real en el audio
  - cuantizar  : (opcional) acerca los inicios a la rejilla del compás

Uso por línea de comandos:
  python corrector.py carpeta_salida            # usa resumen.json y stems/
"""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

SR = 22050
HOP = 256
MIDI_MIN = 24
NB = 84
FPS = SR / HOP

NOMBRES = ["Do", "Do♯", "Re", "Mi♭", "Mi", "Fa", "Fa♯", "Sol", "La♭", "La", "Si♭", "Si"]
PERFIL_MAYOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
PERFIL_MENOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
ESCALA_MAYOR = [0, 2, 4, 5, 7, 9, 11]
ESCALA_MENOR = [0, 2, 3, 5, 7, 8, 10, 11]  # natural + sensible (armónica)

OPCIONES_POR_DEFECTO = {
    "limpieza": True, "fantasmas": True, "sin_sonido": True, "fugas": True, "faltantes": False,
    "semitonos": True, "octavas": False, "ritmo": True, "cuantizar": 0.0, "modelo": True, "duplicados": True,
    "intensidad": "prudente", "reparto": True, "duraciones": True, "apagador": False,  # agresiva puntúa más en el banco sintético, pero en canciones reales borra demasiada voz
    "articulaciones": False,  # 3.15: glide y vibrato van a la versión Expresiva (expresion.py); la corregida queda limpia
}

DESCRIPCION = {
    "duraciones": "Final de cada nota ajustado a cuándo se apaga en el stem",
    "limpieza": "Limpieza",
    "fantasmas": "Notas fantasma (armónicos)",
    "sin_sonido": "Notas que no suenan",
    "fugas": "Fugas de otro instrumento",
    "faltantes": "Notas repetidas que faltaban",
    "semitonos": "Notas desafinadas (semitono)",
    "octavas": "Octava equivocada",
    "ritmo": "Inicio alineado con el audio",
    "cuantizar": "Ajuste a la rejilla",
    "modelo": "Modelo aprendido (armónicos, octavas, ruido)",
    "duplicados": "Misma nota en dos instrumentos",
    "reparto": "Reconstrucción: cada nota a su instrumento",
    "estilo": "Re-ataques del sidechain y capas de los presets (estilo electrónica)",
    "apagador": "Final de nota donde se suelta la tecla o la cuerda (piano, bajo, guitarra)",
    "articulaciones": "Glide/portamento y vibrato en líneas de una voz (repara notas troceadas por un glide)",
}


# Perfiles medidos en el banco de pruebas (pruebas/evaluar.py):
#  - "mezcla": stems separados por Demucs (hay restos de otros instrumentos)
#  - "limpio": stems descargados de la plataforma (Suno, Udio...): menos reglas, el modelo decide
PERFILES = {
    "mezcla": {},
    # stems subidos o un instrumento solo. «faltantes» (notas repetidas fundidas en una): medido con los stems limpios
    # de 12 canciones de prueba, bajo F1 0,932 -> 0,977 y piano 0,917 -> 0,920 sin empeorar ninguna; en mezclas
    # empeora un poco (0,521 -> 0,520) y en electrónica no cambia, por eso solo aquí.
    # «apagador» (piano.py): final donde se suelta la tecla/cuerda. Prueba independiente con stems limpios (banco):
    # nota+final piano 0,503 -> 0,872, bajo 0,638 -> 0,941, guitarra 0,405 -> 0,704. En mezclas separadas con
    # Demucs empeora (0,312 -> 0,278: las fugas parecen cortes) y en electrónica no cambia: por eso solo aquí.
    "limpio": {"limpieza": False, "duplicados": False, "fugas": False, "octavas": False, "faltantes": True, "apagador": True},
}
# Estilo de la música (se guarda en resumen.json). Medido con 8 canciones reales hechas en FL Studio (notas reales
# sacadas de sus .flp, sin que ningún modelo las viera): el modelo aprendido y el borrado de «armónicos fantasma»
# quitan notas buenas porque los presets suenan con capas de octavas. Sin ellos: F1 0,244 -> 0,292 (el modelo
# reentrenado con esas canciones llegaba a 0,275). En el banco de pop sintético pasa lo contrario (0,521 -> 0,484),
# por eso es una opción y no el comportamiento general.
ESTILOS = {
    "general": {},
    "electronica": {"modelo": False, "fantasmas": False},
}
CATEGORIAS = ("vocals", "piano", "guitar", "bass", "drums", "other")


def cat(stem: str) -> str:
    b = stem.split("_")[0]
    return b if b in CATEGORIAS else "other"


def nombre_nota(p: int) -> str:
    return f"{NOMBRES[p % 12]}{p // 12 - 1}"


@dataclass
class N:
    s: float
    e: float
    p: int
    v: int
    pista: int
    orig: int  # índice en la pista original (-1 si es nueva)
    borrada: bool = False
    conf: float | None = None  # confianza (0-1) de que la nota es real, según el modelo


@dataclass
class Cambio:
    tipo: str
    pista: int
    t: float
    antes: list | None    # [s, e, p]
    despues: list | None  # [s, e, p]
    motivo: str
    confianza: float


# --------------------------------------------------------------------------- evidencia de audio
class Evidencia:
    """Espectrograma CQT de un stem para preguntar '¿suena la nota p entre s y e?'."""

    def __init__(self, ruta: Path):
        import librosa
        y, _ = librosa.load(str(ruta), sr=SR, mono=True)
        self.dur = len(y) / SR
        C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(MIDI_MIN),
                               n_bins=NB, bins_per_octave=12))
        self.db = 20 * np.log10(C + 1e-6)
        self.techo = np.maximum(self.db.max(0), np.percentile(self.db.max(0), 60) - 20)
        # ataques con resolución fina (~6 ms) y retrocediendo al inicio real de la subida
        self.ataques = librosa.onset.onset_detect(y=y, sr=SR, hop_length=128, units="time",
                                                  backtrack=True, delta=0.05)
        rms = librosa.feature.rms(y=y, frame_length=512, hop_length=128)[0]
        self.rms_db = 20 * np.log10(rms + 1e-6)

    def subida_energia(self, t: float) -> float:
        """dB que sube la energía total del stem justo después de t (reataque)."""
        f = int(t * SR / 128)
        antes = self.rms_db[max(0, f - 6):f + 1]
        despues = self.rms_db[f:f + 8]
        if antes.size == 0 or despues.size == 0:
            return 0.0
        return float(despues.max() - antes.min())

    def _rango(self, s, e, maxdur=0.35):
        a = max(0, int(s * FPS))
        z = max(a + 2, int(min(e, s + maxdur) * FPS))
        return a, min(z, self.db.shape[1])

    def energia_rango(self, p: int, s: float, e: float, maxdur: float = 0.3) -> float:
        b = p - MIDI_MIN
        if not 0 <= b < NB:
            return -120.0
        a, z = self._rango(s, e, maxdur)
        return float(np.mean(self.db[b, a:z])) if z > a else -120.0

    def subida_tono(self, p: int, t: float) -> float:
        """dB que sube la energía de ese tono justo en t (ataque propio de la nota)."""
        b = p - MIDI_MIN
        if not 0 <= b < NB:
            return 0.0
        f = int(t * FPS)
        antes = self.db[b, max(0, f - 5):f + 1]
        despues = self.db[b, f:f + 6]
        return float(despues.max() - antes.min()) if antes.size and despues.size else 0.0

    def saliencia(self, p: int, s: float, e: float) -> float:
        """dB de la nota respecto al bin más fuerte del momento (0 = la más fuerte, -40 = ausente)."""
        b = p - MIDI_MIN
        if not 0 <= b < NB:
            return -60.0
        a, z = self._rango(s, e)
        if z <= a:
            return -60.0
        return float(np.mean(self.db[b, a:z] - self.techo[a:z]))

    def energia(self, p: int, s: float, e: float) -> float:
        """dB absolutos de la nota en este stem (comparables entre stems)."""
        b = p - MIDI_MIN
        if not 0 <= b < NB:
            return -120.0
        a, z = self._rango(s, e)
        return float(np.mean(self.db[b, a:z])) if z > a else -120.0

    def reataques(self, p: int, s: float, e: float, umbral=5.0) -> list[float]:
        """Momentos dentro de (s, e) en los que la energía de la nota cae y vuelve a subir."""
        b = p - MIDI_MIN
        if not 0 <= b < NB:
            return []
        a, z = max(0, int(s * FPS)), min(self.db.shape[1], int(e * FPS))
        fila = self.db[b, a:z]
        res = []
        w = 4
        for i in range(w + 6, len(fila) - w):
            antes, despues = fila[i - w:i + 1], fila[i:i + w]
            if despues.max() - antes.min() > umbral and fila[i] <= antes.min() + 1.0:
                t = (a + i) * HOP / SR
                if self.ataques.size and np.min(np.abs(self.ataques - t)) < 0.06:
                    t = float(self.ataques[np.argmin(np.abs(self.ataques - t))])
                    if not res or t - res[-1] > 0.08:
                        res.append(t)
        return res

    def ataque_cercano(self, t: float, ventana=0.05) -> float | None:
        if not self.ataques.size:
            return None
        i = np.argmin(np.abs(self.ataques - t))
        return float(self.ataques[i]) if abs(self.ataques[i] - t) <= ventana else None


# --------------------------------------------------------------------------- análisis musical
def detectar_tonalidad(notas: list[N]) -> tuple[int, str, float]:
    perfil = np.zeros(12)
    for n in notas:
        perfil[n.p % 12] += (n.e - n.s) * (n.v / 127)
    if perfil.sum() == 0:
        return 0, "mayor", 0.0
    mejor = (-2, 0, "mayor")
    for t in range(12):
        for modo, ref in (("mayor", PERFIL_MAYOR), ("menor", PERFIL_MENOR)):
            r = np.corrcoef(perfil, np.roll(ref, t))[0, 1]
            if r > mejor[0]:
                mejor = (r, t, modo)
    tonica, modo = mejor[1], mejor[2]
    # Mayor y su relativa menor comparten notas: decide la nota que más suena en el bajo
    graves = np.zeros(12)
    for n in notas:
        if n.p < 55:
            graves[n.p % 12] += n.e - n.s
    if graves.sum() > 0:
        rel = (tonica + 9) % 12 if modo == "mayor" else (tonica + 3) % 12
        if graves[rel] > graves[tonica] * 1.15:
            tonica, modo = rel, ("menor" if modo == "mayor" else "mayor")
    return tonica, modo, float(mejor[0])


def escala(tonica: int, modo: str) -> set[int]:
    return {(tonica + i) % 12 for i in (ESCALA_MAYOR if modo == "mayor" else ESCALA_MENOR)}


PLANTILLAS = []
for raiz in range(12):
    PLANTILLAS.append((raiz, "", {raiz, (raiz + 4) % 12, (raiz + 7) % 12}))
    PLANTILLAS.append((raiz, "m", {raiz, (raiz + 3) % 12, (raiz + 7) % 12}))


def detectar_acordes(notas: list[N], croma_audio: np.ndarray | None, tiempos: np.ndarray,
                     tonalidad: set[int]) -> list[dict]:
    """Un acorde por segmento (normalmente un tiempo), suavizado para evitar cambios sueltos."""
    segs = list(zip(tiempos[:-1], tiempos[1:]))
    etiquetas = []
    for k, (a, b) in enumerate(segs):
        v = np.zeros(12)
        for n in notas:
            sol = min(n.e, b) - max(n.s, a)
            if sol > 0:
                peso = sol * (n.v / 127)
                v[n.p % 12] += peso
                if n.p < 52:  # las notas graves pesan más (suelen ser la fundamental)
                    v[n.p % 12] += peso
        if v.sum() > 0:
            v = v / v.sum()
        if croma_audio is not None:
            ca = croma_audio[:, k]
            v = 0.6 * v + 0.4 * (ca / (ca.sum() + 1e-9))
        if v.sum() < 1e-6:
            etiquetas.append(None)
            continue
        mejor, mejor_p = None, -1
        for raiz, tipo, tonos in PLANTILLAS:
            dentro = sum(v[i] for i in tonos)
            fuera = v.sum() - dentro
            puntos = dentro - 0.5 * fuera + 0.15 * v[raiz] + (0.03 if raiz in tonalidad else 0)
            if puntos > mejor_p:
                mejor, mejor_p = (raiz, tipo), puntos
        etiquetas.append(mejor)
    # suavizado: un acorde que dura un solo tiempo entre dos iguales se sustituye
    for i in range(1, len(etiquetas) - 1):
        if etiquetas[i - 1] == etiquetas[i + 1] and etiquetas[i] != etiquetas[i - 1]:
            etiquetas[i] = etiquetas[i - 1]
    acordes = []
    for (a, b), et in zip(segs, etiquetas):
        if et is None:
            continue
        nombre = NOMBRES[et[0]] + et[1]
        if acordes and acordes[-1]["nombre"] == nombre and abs(acordes[-1]["fin"] - a) < 1e-3:
            acordes[-1]["fin"] = float(b)
        else:
            acordes.append({"inicio": float(a), "fin": float(b), "nombre": nombre,
                            "tonos": sorted({et[0], (et[0] + (3 if et[1] == "m" else 4)) % 12, (et[0] + 7) % 12})})
    return acordes


def acorde_en(acordes: list[dict], t: float) -> set[int]:
    for a in acordes:
        if a["inicio"] <= t < a["fin"]:
            return set(a["tonos"])
    return set()


def evaluar_armonia(pistas_n: list[list[N]], bateria: list[bool], acordes, tonalidad) -> dict:
    """¿Suena bien? Porcentaje de duración de notas dentro del acorde / de la escala y choques."""
    total = en_acorde = en_escala = 0.0
    todas = [n for i, ns in enumerate(pistas_n) if not bateria[i] for n in ns if not n.borrada]
    for n in todas:
        d = n.e - n.s
        total += d
        if n.p % 12 in acorde_en(acordes, (n.s + n.e) / 2):
            en_acorde += d
        elif n.p % 12 in tonalidad:
            en_escala += d
    # choques: dos instrumentos distintos a distancia de semitono (o 7ª mayor) a la vez,
    # cuando una de las dos notas está fuera de la escala
    choques = []
    todas.sort(key=lambda n: n.s)
    for i, a in enumerate(todas):
        for b in todas[i + 1:]:
            if b.s >= a.e:
                break
            if a.pista == b.pista:
                continue
            sol = min(a.e, b.e) - max(a.s, b.s)
            if sol < 0.08:
                continue
            if abs(a.p - b.p) % 12 in (1, 11) and (a.p % 12 not in tonalidad or b.p % 12 not in tonalidad):
                choques.append((a, b))
    return {
        "en_acorde": round(en_acorde / total, 3) if total else 1.0,
        "en_escala": round((en_acorde + en_escala) / total, 3) if total else 1.0,
        "choques": len(choques),
        "_choques": choques,
    }


# --------------------------------------------------------------------------- corrector
def corregir(salida: Path, opciones: dict | None = None, audio_mezcla: Path | None = None,
             progreso=None, silencioso: bool = False) -> dict:
    import librosa
    import pretty_midi

    salida = Path(salida)
    res = json.loads((salida / "resumen.json").read_text())
    perfil = (opciones or {}).get("perfil") or res.get("perfil", "mezcla")
    estilo = (opciones or {}).get("estilo") or res.get("estilo", "general")
    op = {**OPCIONES_POR_DEFECTO, **PERFILES.get(perfil, {}), **ESTILOS.get(estilo, {}), **(opciones or {}),
          "perfil": perfil, "estilo": estilo}
    pistas = res["pistas"]
    bateria = [p["bateria"] for p in pistas]
    cambios: list[Cambio] = []

    def avisar(f, m):
        if not silencioso:
            print(f"  [corrector {int(f * 100):3d}%] {m}")
        if progreso:
            progreso(f, m)

    def registrar(tipo, n: N, antes, motivo, conf):
        cambios.append(Cambio(tipo, n.pista, round(n.s if antes is None else antes[0], 4),
                              antes, None if n.borrada else [round(n.s, 4), round(n.e, 4), n.p], motivo,
                              round(conf, 2)))

    if op.get("intensidad") == "agresiva":
        # la configuración que mejor puntúa en el banco de pruebas: el modelo decide todo
        op.update(modelo_seguridad=0.0, fantasmas=False, sin_sonido=False, octavas=False)
        op["modelo_excluir"] = (opciones or {}).get("modelo_excluir", ["bass"])  # el bajo se protege (medido)
    modelo = None
    if op.get("modelo"):
        import modelo_notas
        modelo = modelo_notas.cargar_modelo()
    # el modelo aprendido sustituye a las reglas fijas de armónicos, fugas y octavas
    for k in ("fugas",):
        if modelo is not None and k not in (opciones or {}):
            op[k] = False

    # Notas de trabajo
    P: list[list[N]] = []
    for i, p in enumerate(pistas):
        vd = p.get("v_decision") if p.get("v_decision") and len(p["v_decision"]) == len(p["notas"]) else None
        P.append([N(n[0], n[1], n[2], vd[j] if vd else n[3], i, j) for j, n in enumerate(p["notas"])])

    # Evidencia de audio por stem
    avisar(0.05, "Escuchando cada instrumento...")
    evid: dict[str, Evidencia] = {}
    for p in pistas:
        st = p["stem"]
        if st not in evid and (salida / "stems" / f"{st}.wav").exists():
            evid[st] = Evidencia(salida / "stems" / f"{st}.wav")

    def ev(n: N) -> Evidencia | None:
        return evid.get(pistas[n.pista]["stem"])

    vivas = lambda i: [n for n in P[i] if not n.borrada]

    # ---------------- 1. limpieza
    if op["limpieza"]:
        avisar(0.2, "Limpiando notas sueltas y duplicadas...")
        for i, ns in enumerate(P):
            ns.sort(key=lambda n: (n.s, n.p))
            if bateria[i]:
                ult: dict[int, N] = {}
                for n in ns:
                    u = ult.get(n.p)
                    if u and n.s - u.s < 0.035:
                        peor = n if n.v <= u.v else u
                        antes = [peor.s, peor.e, peor.p]
                        peor.borrada = True
                        registrar("limpieza", peor, antes, "Golpe duplicado de la misma pieza", 0.9)
                        if peor is u:
                            ult[n.p] = n
                    else:
                        ult[n.p] = n
                continue
            for n in ns:
                if n.e - n.s < 0.045 and n.v < 45:
                    antes = [n.s, n.e, n.p]
                    n.borrada = True
                    registrar("limpieza", n, antes, "Nota demasiado corta y débil", 0.8)
            por_tono: dict[int, N] = {}
            for n in ns:
                if n.borrada:
                    continue
                u = por_tono.get(n.p)
                if u and n.s < u.e - 0.01:
                    antes = [u.s, u.e, u.p]
                    u.e = n.s
                    if u.e - u.s < 0.03:
                        u.borrada = True
                    registrar("limpieza", u, antes, "Se solapaba con la misma nota", 0.85)
                por_tono[n.p] = n

    # ---------------- 2. fantasmas (armónicos)
    if op["fantasmas"]:
        avisar(0.3, "Buscando armónicos confundidos con notas...")
        for i, ns in enumerate(P):
            if bateria[i]:
                continue
            # un armónico pertenece al mismo instrumento: se busca su fundamental en la
            # misma pista (el separador por timbre ya distinguió los instrumentos)
            mismo_stem = ns
            for n in ns:
                if n.borrada:
                    continue
                e = ev(n)
                for intervalo in (12, 19, 24, 28):
                    base = [b for b in mismo_stem if not b.borrada and b is not n and b.p == n.p - intervalo
                            and abs(b.s - n.s) < 0.06 and b.e >= n.e - 0.15]
                    if not base:
                        continue
                    b = max(base, key=lambda x: x.v)
                    s_n = e.saliencia(n.p, n.s, n.e) if e else -20
                    s_b = e.saliencia(b.p, b.s, b.e) if e else 0
                    # Un armónico es más débil que su fundamental y nace con ella.
                    caida = {12: 4, 19: 7, 24: 9, 28: 11}[intervalo]
                    if n.v <= b.v + 5 and s_n <= s_b - caida + 3:
                        antes = [n.s, n.e, n.p]
                        n.borrada = True
                        conf = min(0.95, 0.6 + (s_b - s_n - caida) * 0.04 + (b.v - n.v) / 200)
                        registrar("fantasmas", n, antes,
                                  f"Es el armónico de {nombre_nota(b.p)} ({ {12: 'octava', 19: 'quinta', 24: '2 octavas', 28: 'tercera'}[intervalo] } encima)",
                                  conf)
                        break

    # ---------------- 3. notas sin sonido
    if op["sin_sonido"]:
        avisar(0.4, "Comprobando que cada nota suene en el audio...")
        for i, ns in enumerate(P):
            if bateria[i]:
                continue
            for n in ns:
                e = ev(n)
                if n.borrada or not e:
                    continue
                s_n = e.saliencia(n.p, n.s, n.e)
                if s_n < -32 and n.v < 90:
                    antes = [n.s, n.e, n.p]
                    n.borrada = True
                    registrar("sin_sonido", n, antes, f"No se oye en el audio ({s_n:.0f} dB)",
                              min(0.95, 0.55 + (-32 - s_n) * 0.03))

    # ---------------- 3b. fugas entre stems (la separación deja restos de un
    # instrumento dentro de otro): la misma nota suena mucho más fuerte en otro stem
    if op["fugas"] and len(evid) > 1:
        avisar(0.45, "Buscando restos de otros instrumentos...")
        for i, ns in enumerate(P):
            if bateria[i]:
                continue
            propio = pistas[i]["stem"]
            for n in ns:
                e = evid.get(propio)
                if n.borrada or not e:
                    continue
                aqui = e.energia(n.p, n.s, n.e)
                otros = [(o.energia(n.p, n.s, n.e), st) for st, o in evid.items() if st not in (propio, "drums")]
                if not otros:
                    continue
                fuera, st = max(otros)
                if cat(propio) == "bass" and n.p < 55:
                    continue  # el bajo sangra en otros stems: sus notas graves no son fugas
                if fuera - aqui > 12 and n.v < 100:
                    antes = [n.s, n.e, n.p]
                    n.borrada = True
                    nombres = {"vocals": "la voz", "piano": "el piano", "guitar": "la guitarra",
                               "other": "otros", "bass": "el bajo"}
                    registrar("fugas", n, antes,
                              f"Es un resto de {nombres.get(st, st)}: allí suena {fuera - aqui:.0f} dB más fuerte",
                              min(0.95, 0.6 + (fuera - aqui - 12) * 0.03))

    # ---------------- 4. notas repetidas que faltaban
    if op["faltantes"]:
        avisar(0.5, "Buscando notas repetidas que se fusionaron...")
        for i, ns in enumerate(P):
            if bateria[i]:
                continue
            nuevas = []
            for n in ns:
                e = ev(n)
                if n.borrada or not e or n.e - n.s < 0.2:
                    continue
                cortes = [t for t in e.reataques(n.p, n.s, n.e) if t - n.s > 0.09 and n.e - t > 0.06]
                if cat(pistas[i]["stem"]) in ("bass", "vocals"):
                    # instrumento de una sola voz: cualquier ataque claro del stem en mitad
                    # de la nota, si la nota sigue sonando después, es una repetición
                    for t in e.ataques:
                        if n.s + 0.09 < t < n.e - 0.06 and e.subida_energia(t) > 4.5 \
                                and e.saliencia(n.p, t + 0.02, t + 0.12) > -14 \
                                and all(abs(t - c) > 0.08 for c in cortes):
                            cortes.append(float(t))
                    cortes.sort()
                if not cortes:
                    continue
                antes = [n.s, n.e, n.p]
                fin_original = n.e
                n.e = cortes[0] - 0.005
                bordes = cortes + [fin_original]
                for a, b in zip(bordes[:-1], bordes[1:]):
                    m = N(a, b - (0.005 if b != fin_original else 0), n.p, n.v, i, -1)
                    nuevas.append(m)
                    cambios.append(Cambio("faltantes", i, round(a, 4), None, [round(m.s, 4), round(m.e, 4), m.p],
                                          f"{nombre_nota(n.p)} se vuelve a tocar aquí (se oye el ataque)", 0.8))
                cambios.append(Cambio("faltantes", i, round(antes[0], 4), antes, [round(n.s, 4), round(n.e, 4), n.p],
                                      f"Nota larga dividida en {len(cortes) + 1}", 0.8))
            ns.extend(nuevas)

    # ---------------- análisis musical (antes de tocar alturas)
    avisar(0.6, "Analizando tonalidad y acordes...")
    melodicas = [n for i, ns in enumerate(P) if not bateria[i] for n in ns if not n.borrada]
    tonica, modo, conf_ton = detectar_tonalidad(melodicas)
    ton = escala(tonica, modo)
    ref = audio_mezcla if audio_mezcla and Path(audio_mezcla).exists() else None
    duracion = max([n.e for n in melodicas] + [1.0])
    tempo = float(res.get("tempo", 120))
    croma = None
    tiempos = None
    if ref is not None:
        y, _ = librosa.load(str(ref), sr=SR, mono=True)
        _, beats = librosa.beat.beat_track(y=y, sr=SR, hop_length=HOP, units="frames")
        if len(beats) > 4:
            tiempos = np.concatenate([[0.0], librosa.frames_to_time(beats, sr=SR, hop_length=HOP), [len(y) / SR]])
            ch = librosa.feature.chroma_cqt(y=y, sr=SR, hop_length=HOP)
            fr = np.clip((tiempos * FPS).astype(int), 0, ch.shape[1])
            croma = np.stack([ch[:, a:max(a + 1, b)].mean(1) for a, b in zip(fr[:-1], fr[1:])], 1)
    if tiempos is None:
        beat = 60 / tempo
        tiempos = np.arange(0, duracion + beat, beat)
    acordes = detectar_acordes(melodicas, croma, tiempos, ton)
    # La canción suele empezar en su tónica: desempata entre mayor y relativa menor
    if acordes:
        rel = (tonica + 9) % 12 if modo == "mayor" else (tonica + 3) % 12
        primero = acordes[0]["nombre"]
        if (modo == "mayor" and primero == NOMBRES[rel] + "m") or (modo == "menor" and primero == NOMBRES[rel]):
            tonica, modo = rel, ("menor" if modo == "mayor" else "mayor")
            ton = escala(tonica, modo)
    armonia_antes = evaluar_armonia(
        [[N(n[0], n[1], n[2], (p["v_decision"][j] if p.get("v_decision") and len(p["v_decision"]) == len(p["notas"]) else n[3]), i, j)
          for j, n in enumerate(p["notas"])] for i, p in enumerate(pistas)],
        bateria, acordes, ton)

    # ---------------- modelo aprendido
    if modelo is not None:
        avisar(0.66, "Aplicando el modelo aprendido a cada nota...")
        import modelo_notas
        vivas_n = [n for i, ns in enumerate(P) if not bateria[i] for n in ns if not n.borrada]
        dic = [{"s": n.s, "e": n.e, "p": n.p, "v": n.v, "stem": pistas[n.pista]["stem"]} for n in vivas_n]
        if dic:
            X = modelo_notas.medidas_modelo(modelo, dic, evid, ton, salida / "stems")
            proba = modelo_notas.predecir(modelo, X)
            # prudencia: en música real (distinta del entrenamiento) solo se borra con mucha seguridad
            tb = max(modelo["umbral_borrar"], float(op.get("modelo_seguridad", 0.85)))
            to = max(modelo["umbral_octava"], float(op.get("modelo_seguridad", 0.85)) - 0.15)
            excluir = set(op.get("modelo_excluir", ["vocals", "bass"]))
            for n, pr in zip(vivas_n, proba):
                n.conf = float(pr[0])   # Confidence Score: probabilidad de que la nota sea correcta tal cual
                if cat(pistas[n.pista]["stem"]) in excluir:
                    continue
                oc = max(pr[2], pr[3])
                antes = [n.s, n.e, n.p]
                if oc >= to and oc > pr[1]:
                    d = -12 if pr[2] >= pr[3] else 12
                    n.p += d
                    registrar("modelo", n, antes, f"Octava corregida: suena {'más grave' if d < 0 else 'más aguda'}"
                              f" ({100 * oc:.0f}% según el modelo)", float(oc))
                elif pr[1] >= tb:
                    n.borrada = True
                    registrar("modelo", n, antes, f"Nota falsa: armónico, resto de otro instrumento o ruido"
                              f" ({100 * pr[1]:.0f}% según el modelo)", float(pr[1]))
            # octavas que faltaban (dos notas a una octava suenan casi como una sola)
            nuevas_oct = []
            for nombre, d in (("añadir_abajo", -12), ("añadir_arriba", 12)):
                if nombre not in modelo.get("extra", {}):
                    continue
                m_x, u_x = modelo["extra"][nombre]
                px = m_x.predict_proba(X)[:, 1]
                for n, q in zip(vivas_n, px):
                    if n.borrada or q < u_x:
                        continue
                    nueva = N(n.s, n.e, n.p + d, max(1, n.v - 10), n.pista, -1, conf=float(q))
                    nuevas_oct.append(nueva)
                    cambios.append(Cambio("modelo", n.pista, round(n.s, 4), None,
                                          [round(nueva.s, 4), round(nueva.e, 4), nueva.p],
                                          f"Faltaba {nombre_nota(nueva.p)}: se toca en octava con {nombre_nota(n.p)}"
                                          f" ({100 * q:.0f}% según el modelo)", float(q)))
            for nueva in nuevas_oct:
                ocupado = any(m.p == nueva.p and abs(m.s - nueva.s) < 0.05 and not m.borrada for m in P[nueva.pista])
                if not ocupado:
                    P[nueva.pista].append(nueva)

    # ---------------- duplicados entre stems: la separación deja la misma nota en
    # dos stems; se queda en el stem donde suena más fuerte
    if op.get("duplicados") and len(evid) > 1:
        avisar(0.68, "Quitando notas repetidas en dos instrumentos...")
        todas = sorted([n for i, ns in enumerate(P) if not bateria[i] for n in ns if not n.borrada], key=lambda n: n.s)
        for k, a in enumerate(todas):
            if a.borrada:
                continue
            for b in todas[k + 1:]:
                if b.s - a.s > 0.05:
                    break
                if b.borrada or b.p != a.p or pistas[a.pista]["stem"] == pistas[b.pista]["stem"]:
                    continue
                ea = evid[pistas[a.pista]["stem"]].energia_rango(a.p, a.s, a.e) if pistas[a.pista]["stem"] in evid else -120
                eb = evid[pistas[b.pista]["stem"]].energia_rango(b.p, b.s, b.e) if pistas[b.pista]["stem"] in evid else -120
                debil, fuerte = (a, b) if ea < eb else (b, a)
                # una nota grave pertenece al bajo aunque se "oiga" más fuerte en otro stem (sangrado)
                ca, cb = cat(pistas[a.pista]["stem"]), cat(pistas[b.pista]["stem"])
                if a.p < 55 and "bass" in (ca, cb) and ca != cb:
                    fuerte, debil = (a, b) if ca == "bass" else (b, a)
                antes = [debil.s, debil.e, debil.p]
                debil.borrada = True
                registrar("duplicados", debil, antes,
                          f"La misma nota está en {pistas[fuerte.pista]['nombre']}, donde suena {abs(ea - eb):.0f} dB más fuerte",
                          0.8)
                if debil is a:
                    break

    # ---------------- 5. semitonos
    if op["semitonos"]:
        avisar(0.7, "Corrigiendo notas desafinadas...")
        for i, ns in enumerate(P):
            if bateria[i]:
                continue
            for n in ns:
                e = ev(n)
                if n.borrada or not e:
                    continue
                pc = n.p % 12
                acorde = acorde_en(acordes, (n.s + n.e) / 2)
                s_n = e.saliencia(n.p, n.s, n.e)
                if pc in ton or pc in acorde:
                    # Dentro de la escala solo se corrige si el audio es contundente:
                    # el semitono vecino suena mucho más y no lo toca nadie más.
                    ocup = {m.p for j, q in enumerate(P) if pistas[j]["stem"] == pistas[i]["stem"]
                            for m in q if not m.borrada and m is not n and m.s < n.e and m.e > n.s}
                    cands = [(e.saliencia(n.p + d, n.s, n.e), n.p + d) for d in (-1, 1) if n.p + d not in ocup]
                    cands.sort(reverse=True)
                    if cands and cands[0][0] > s_n + 12 and cands[0][0] > -8:
                        antes = [n.s, n.e, n.p]
                        n.p = cands[0][1]
                        registrar("semitonos", n, antes,
                                  f"El audio suena claramente a {nombre_nota(n.p)}, no a {nombre_nota(antes[2])} ({cands[0][0] - s_n:.0f} dB)",
                                  min(0.95, 0.6 + (cands[0][0] - s_n - 12) * 0.03))
                    continue
                mejores = []
                for d in (-1, 1):
                    q = n.p + d
                    if (q % 12) in ton or (q % 12) in acorde:
                        mejores.append((e.saliencia(q, n.s, n.e) + (2 if q % 12 in acorde else 0), q))
                mejores.sort(reverse=True)
                antes = [n.s, n.e, n.p]
                if mejores and mejores[0][0] > s_n + 2:
                    n.p = mejores[0][1]
                    registrar("semitonos", n, antes,
                              f"{nombre_nota(antes[2])} está fuera de la tonalidad; el audio suena más a {nombre_nota(n.p)}",
                              min(0.95, 0.6 + (mejores[0][0] - s_n) * 0.03))
                elif s_n < -26:
                    n.borrada = True
                    registrar("semitonos", n, antes,
                              f"{nombre_nota(antes[2])} fuera de la tonalidad y casi no se oye", 0.65)
                # si se oye claramente, es un cromatismo real: se respeta

    # ---------------- 6. octavas
    if op["octavas"]:
        avisar(0.78, "Revisando octavas...")
        for i, ns in enumerate(P):
            if bateria[i]:
                continue
            vivos = sorted([n for n in ns if not n.borrada], key=lambda n: n.s)
            for k, n in enumerate(vivos):
                e = ev(n)
                if not e:
                    continue
                s_n = e.saliencia(n.p, n.s, n.e)
                ocupados = {m.p for j, q in enumerate(P) if pistas[j]["stem"] == pistas[i]["stem"]
                            for m in q if not m.borrada and m is not n and m.s < n.e and m.e > n.s}
                mono = cat(pistas[i]["stem"]) in ("bass", "vocals")
                if mono:
                    # en voz/bajo, si la octava de abajo suena igual o más, esa es la nota real
                    q = n.p - 12
                    if q not in ocupados and MIDI_MIN <= q and 0 < k < len(vivos) - 1:
                        s_q = e.saliencia(q, n.s, n.e)
                        a, b = vivos[k - 1].p, vivos[k + 1].p
                        if s_q > s_n + 1 and s_q > -8 and abs(q - a) + abs(q - b) < abs(n.p - a) + abs(n.p - b):
                            antes = [n.s, n.e, n.p]
                            n.p = q
                            registrar("octavas", n, antes,
                                      f"La octava de abajo suena más ({s_q - s_n:.0f} dB) y encaja con la melodía", 0.75)
                            continue
                if s_n > -6:  # la nota ya es de lo más fuerte que suena: no se toca
                    continue
                for d in (-12, 12):
                    q = n.p + d
                    if q in ocupados or not (MIDI_MIN <= q < MIDI_MIN + NB):
                        continue
                    s_q = e.saliencia(q, n.s, n.e)
                    # en voz/bajo (monofónicos) se exige además que la nota salte respecto a sus vecinas
                    salto = True
                    if cat(pistas[i]["stem"]) in ("bass", "vocals") and 0 < k < len(vivos) - 1 and s_q - s_n < 10:
                        a, b = vivos[k - 1].p, vivos[k + 1].p
                        salto = abs(n.p - a) > 7 and abs(n.p - b) > 7 and abs(q - a) < abs(n.p - a)
                    if s_q > s_n + 8 and salto:
                        antes = [n.s, n.e, n.p]
                        n.p = q
                        registrar("octavas", n, antes,
                                  f"Suena una octava más {'grave' if d < 0 else 'aguda'} ({s_q - s_n:.0f} dB más fuerte)",
                                  min(0.95, 0.55 + (s_q - s_n - 8) * 0.04))
                        break

    # ---------------- 7. ritmo: alinear con el ataque real
    if op["ritmo"]:
        avisar(0.86, "Alineando cada nota con su ataque en el audio...")
        for i, ns in enumerate(P):
            e = evid.get(pistas[i]["stem"])
            if not e or cat(pistas[i]["stem"]) == "vocals":
                continue
            for n in ns:
                if n.borrada:
                    continue
                t = e.ataque_cercano(n.s, 0.06)
                if t is not None and 0.02 < abs(t - n.s):
                    antes = [n.s, n.e, n.p]
                    dur = n.e - n.s
                    n.s = t
                    n.e = max(n.e, t + 0.03) if not bateria[i] else t + dur
                    registrar("ritmo", n, antes, f"Movida {1000 * (t - antes[0]):+.0f} ms al ataque real", 0.75)

    # ---------------- 8. cuantizar (opcional)
    fuerza = float(op.get("cuantizar") or 0)
    if fuerza > 0:
        avisar(0.92, "Ajustando a la rejilla...")
        rejilla = []
        for a, b in zip(tiempos[:-1], tiempos[1:]):
            rejilla.extend([a + (b - a) * k / 4 for k in range(4)])
        rejilla = np.array(rejilla)
        for ns in P:
            for n in ns:
                if n.borrada or not rejilla.size:
                    continue
                g = rejilla[np.argmin(np.abs(rejilla - n.s))]
                if abs(g - n.s) > 0.005:
                    antes = [n.s, n.e, n.p]
                    d = (g - n.s) * fuerza
                    n.s += d
                    n.e += d
                    registrar("cuantizar", n, antes, f"Acercada {1000 * d:+.0f} ms a la semicorchea", 0.6)

    # ---------------- resultado
    avisar(0.96, "Escribiendo el MIDI corregido...")
    armonia_despues = evaluar_armonia(P, bateria, acordes, ton)
    choques = [{"t": round(max(a.s, b.s), 3), "pistas": [a.pista, b.pista],
                "notas": [nombre_nota(a.p), nombre_nota(b.p)]} for a, b in armonia_despues["_choques"][:200]]

    pistas_out = []
    original_midi = next(salida.glob("*.mid"), None)
    pm_orig = pretty_midi.PrettyMIDI(str(original_midi)) if original_midi else None
    pm = pretty_midi.PrettyMIDI(initial_tempo=tempo)

    # ---------------- 9. reconstrucción: cada nota a su instrumento y pistas por papel musical
    rec = None
    if op.get("reparto") and perfil != "limpio":
        try:
            import reparto
            avisar(0.97, "Reconstruyendo: cada nota a su instrumento...")
            rec = reparto.reconstruir(pistas, P, salida, tempo, evid)
        except Exception as e:  # sin reparto se queda la organización de los stems
            print("No se pudo reconstruir el reparto:", e)
            rec = None
    if rec:
        nuevas, notas_n, mapa, nueva_de_nota = rec
        for c in cambios:
            c.pista = mapa.get(c.pista, c.pista)
        bends_voz = [b for i, p in enumerate(pistas) if cat(p["stem"]) == "vocals" and pm_orig
                     and i < len(pm_orig.instruments) for b in pm_orig.instruments[i].pitch_bends]
        nombres_stem = {"vocals": "la voz", "piano": "el piano", "guitar": "la guitarra", "other": "otros",
                        "bass": "el bajo"}
        for k, (p, ns) in enumerate(zip(nuevas, notas_n)):
            ns = sorted(ns, key=lambda n: (n.s, n.p))
            if not p["bateria"]:
                for n in ns:
                    de = cat(pistas[n.pista]["stem"])
                    if de != cat(p["stem"]):
                        cambios.append(Cambio("reparto", k, round(n.s, 4), [round(n.s, 4), round(n.e, 4), n.p],
                                              [round(n.s, 4), round(n.e, 4), n.p],
                                              f"Estaba en el stem de {nombres_stem.get(de, de)}; por su sonido y su papel va en {p['nombre']}",
                                              0.7))
            pistas_out.append({**{k: x for k, x in p.items() if k != "v_decision"}, "notas": [[round(n.s, 4), round(n.e, 4), int(n.p), int(n.v), n.orig] for n in ns],
                               "origen": [pistas[n.pista]["stem"] for n in ns],
                               "confianza": [None if getattr(n, "conf", None) is None else round(n.conf, 3) for n in ns]})
            inst = pretty_midi.Instrument(program=p["programa"], is_drum=p["bateria"], name=p["nombre"])
            for n in ns:
                if n.e > n.s:
                    inst.notes.append(pretty_midi.Note(int(n.v), int(n.p), float(n.s), float(n.e)))
            if p.get("papel") == "voz":
                inst.pitch_bends = sorted(bends_voz, key=lambda b: b.time)
            pm.instruments.append(inst)
        resumen_rec = {"movidas": int(sum(p.get("movidas", 0) for p in nuevas)),
                       "pistas": [p["nombre"] for p in nuevas]}
    else:
        resumen_rec = None
        for i, p in enumerate(pistas):
            ns = sorted([n for n in P[i] if not n.borrada], key=lambda n: (n.s, n.p))
            pistas_out.append({**{k: x for k, x in p.items() if k != "v_decision"}, "notas": [[round(n.s, 4), round(n.e, 4), int(n.p), int(n.v), n.orig] for n in ns],
                               "confianza": [None if n.conf is None else round(n.conf, 3) for n in ns]})
            inst = pretty_midi.Instrument(program=p["programa"], is_drum=p["bateria"], name=p["nombre"])
            for n in ns:
                if n.e > n.s:
                    inst.notes.append(pretty_midi.Note(int(n.v), int(n.p), float(n.s), float(n.e)))
            if pm_orig and i < len(pm_orig.instruments) and pm_orig.instruments[i].name == p["nombre"]:
                inst.pitch_bends = list(pm_orig.instruments[i].pitch_bends)
            pm.instruments.append(inst)

    nombre_base = original_midi.stem if original_midi else "cancion"
    ruta_midi = salida / "corregido" / f"{nombre_base} (corregido).mid"
    ruta_midi.parent.mkdir(exist_ok=True)
    pm.write(str(ruta_midi))

    # ---------------- 10. duraciones: dónde termina cada nota (modelo aprendido)
    if op.get("duraciones") and perfil != "limpio":
        try:
            import duraciones
            if duraciones.disponible():
                avisar(0.985, "Ajustando dónde termina cada nota...")
                antes_fin = {(i, k): n[1] for i, p in enumerate(pistas_out) for k, n in enumerate(p["notas"])}
                n_cambio = duraciones.ajustar(pistas_out, evid, tempo)
                for i, p in enumerate(pistas_out):
                    for k, n in enumerate(p["notas"]):
                        if abs(antes_fin[(i, k)] - n[1]) > 0.06 and not p["bateria"]:
                            cambios.append(Cambio("duraciones", i, round(n[0], 4), [n[0], antes_fin[(i, k)], n[2]],
                                                  [n[0], n[1], n[2]],
                                                  f"Termina {1000 * (n[1] - antes_fin[(i, k)]):+.0f} ms: así se apaga en el stem",
                                                  0.6))
                import escucha
                escucha.reescribir_midi(ruta_midi, pistas_out)
        except Exception as e:
            print("No se pudieron ajustar las duraciones:", e)

    # ---------------- 10b. apagador: el final de la nota es cuando se suelta (la energía cae de golpe), no cuando
    # termina de sonar la cola. Solo adelanta finales y solo si el corte es claro (piano.py).
    if op.get("apagador"):
        try:
            import piano
            import soundfile as sf_
            n_ap = 0
            energias = {}
            for i, p in enumerate(pistas_out):
                c = cat(p.get("fuente") or p.get("stem", "other"))
                if p.get("bateria") or c not in piano.POR_INSTRUMENTO or not p["notas"]:
                    continue
                w = salida / "stems" / f"{p.get('fuente') or p.get('stem')}.wav"
                if not w.exists():
                    continue
                if w not in energias:
                    import librosa
                    y_, _ = librosa.load(str(w), sr=piano.SR, mono=True)
                    energias[w] = piano.energia(y_)
                u, ad = piano.POR_INSTRUMENTO[c]
                antes_fin = [n[1] for n in p["notas"]]
                p["notas"] = piano.finales(p["notas"], energias[w], u, ad)
                n_ap += sum(1 for a, n in zip(antes_fin, p["notas"]) if abs(a - n[1]) > 0.005)
            if n_ap:
                cambios.append(Cambio("apagador", 0, 0.0, None, None, f"Final de {n_ap} notas donde se suelta (no al apagarse la cola)", 0.7))
                import escucha
                escucha.reescribir_midi(ruta_midi, pistas_out)
        except Exception as e:  # noqa: BLE001
            print("No se pudo aplicar el apagador:", e)

    # ---------------- 10c. articulaciones (articulacion.py): glide/portamento, vibrato, scoop, legato, staccato en
    # líneas de una voz. Un glide troceado en notas se repara: la nota de destino empieza donde empieza el deslizamiento.
    import os as _os
    if op.get("articulaciones") or _os.environ.get("DESMEZCLA_ARTICULACION") == "1":
        try:
            import articulacion
            import librosa
            n_q = n_art = 0
            audios = {}
            for i, p in enumerate(pistas_out):
                if p.get("bateria") or len(p["notas"]) < 2 or cat(p.get("fuente") or p.get("stem", "other")) == "piano":
                    continue                                  # el piano no puede deslizar la altura
                st = p.get("fuente") or p.get("stem")
                w = salida / "stems" / f"{st}.wav"
                if not w.exists():
                    continue
                if w not in audios:
                    audios[w] = librosa.load(str(w), sr=articulacion.SR, mono=True)[0]
                largo = len(p["notas"])
                con_idx = [list(n) + [k] for k, n in enumerate(p["notas"])]
                ns, arts, q = articulacion.analizar(con_idx, audios[w])
                if not arts and not q:
                    continue
                idx = [int(n[-1]) for n in ns]
                for campo in ("origen", "confianza", "v_decision"):
                    if isinstance(p.get(campo), list) and len(p[campo]) == largo:
                        p[campo] = [p[campo][k] for k in idx]
                for n in ns:
                    if n[0] != p["notas"][int(n[-1])][0]:
                        cambios.append(Cambio("articulacion", i, round(n[0], 4), list(p["notas"][int(n[-1])][:3]), list(n[:3]),
                                              "Llega deslizándose desde la nota anterior (glide): empieza donde empieza el deslizamiento", 0.7))
                quitadas = set(range(largo)) - set(idx)
                for k in quitadas:
                    x = p["notas"][k]
                    cambios.append(Cambio("articulacion", i, round(x[0], 4), list(x[:3]), None,
                                          "Trozo de un glide (la altura pasaba por aquí deslizándose): no es una nota", 0.7))
                p["notas"] = [n[:-1] for n in ns]
                p["articulaciones"] = arts
                n_q += q
                n_art += len(arts)
            if n_q or n_art:
                import escucha
                escucha.reescribir_midi(ruta_midi, pistas_out)
        except Exception as e:  # noqa: BLE001
            print("No se pudieron analizar las articulaciones:", e)

    # ---------------- 11. estilo «Electrónica hecha en FL»: re-ataques del sidechain y capas de los presets
    if op.get("estilo") == "electronica":
        try:
            import joblib
            import modelo_notas
            if modelo_notas.RUTA_ESTILO.exists():
                avisar(0.99, "Quitando re-ataques del sidechain y capas de los presets...")
                me = joblib.load(modelo_notas.RUTA_ESTILO)
                pos = [(i, k) for i, p in enumerate(pistas_out) if not p["bateria"] for k in range(len(p["notas"]))]
                dic = [{"s": pistas_out[i]["notas"][k][0], "e": pistas_out[i]["notas"][k][1], "p": pistas_out[i]["notas"][k][2],
                        "v": pistas_out[i]["notas"][k][3], "stem": pistas_out[i].get("stem", "other")} for i, k in pos]
                if dic:
                    # las medidas de ritmo necesitan el tempo EXACTO (las canciones convertidas antes de la 3.7
                    # guardan un tempo desviado o a medio tiempo): se mide del audio con tempo.py
                    tempo_e = tempo
                    try:
                        import tempo as T
                        if audio_mezcla is not None and Path(audio_mezcla).exists():
                            tempo_e = T.de_archivo(audio_mezcla)
                    except Exception:  # noqa: BLE001
                        pass
                    X = modelo_notas.caracteristicas_estilo(dic, evid, ton, tempo_e)
                    Pe = np.zeros((len(dic), 4))
                    Pe[:, me["clases"]] = me["modelo"].predict_proba(X)
                    quitar = {}
                    for (i, k), pr, n in zip(pos, Pe, dic):
                        if pr[1] >= me["umbral_borrar"]:
                            quitar.setdefault(i, set()).add(k)
                            cambios.append(Cambio("estilo", i, round(n["s"], 4), [round(n["s"], 4), round(n["e"], 4), n["p"]],
                                                  None, "Re-ataque o capa del preset: no es una nota nueva", round(float(pr[1]), 2)))
                    for i, ks in quitar.items():
                        p = pistas_out[i]
                        largo = len(p["notas"])
                        for campo in ("origen", "confianza"):
                            if isinstance(p.get(campo), list) and len(p[campo]) == largo:
                                p[campo] = [x for k, x in enumerate(p[campo]) if k not in ks]
                        p["notas"] = [x for k, x in enumerate(p["notas"]) if k not in ks]
                    if quitar:
                        import escucha
                        escucha.reescribir_midi(ruta_midi, pistas_out)
                    # finales de nota como en el piano roll de FL (sin el release ni la reverb del preset)
                    import duraciones
                    n_fin = duraciones.ajustar_estilo(pistas_out, evid, tempo_e)
                    if n_fin:
                        cambios.append(Cambio("estilo", 0, 0.0, None, None,
                                              f"Final de {n_fin} notas ajustado a la duración escrita (sin la cola del preset)", 0.6))
                        import escucha
                        escucha.reescribir_midi(ruta_midi, pistas_out)
        except Exception as e:  # noqa: BLE001
            print("No se pudo aplicar el corrector del estilo:", e)

    resumen_cambios = {}
    for c in cambios:
        resumen_cambios[c.tipo] = resumen_cambios.get(c.tipo, 0) + 1
    total_antes = sum(len(p["notas"]) for p in pistas)
    total_despues = sum(len(p["notas"]) for p in pistas_out)

    out = {
        "opciones": op,
        "tonalidad": {"nombre": f"{NOMBRES[tonica]} {modo}", "tonica": tonica, "modo": modo,
                      "confianza": round(conf_ton, 2), "escala": sorted(ton)},
        "acordes": acordes,
        "armonia": {
            "antes": {k: v for k, v in armonia_antes.items() if not k.startswith("_")},
            "despues": {k: v for k, v in armonia_despues.items() if not k.startswith("_")},
        },
        "choques": choques,
        "notas": {"antes": total_antes, "despues": total_despues},
        "resumen_cambios": resumen_cambios,
        "descripciones": DESCRIPCION,
        "cambios": [asdict(c) for c in sorted(cambios, key=lambda c: c.t)],
        "pistas": pistas_out,
        "reconstruccion": resumen_rec,
        "midi": str(ruta_midi),
    }
    (salida / "correccion.json").write_text(json.dumps(out, ensure_ascii=False))
    avisar(1.0, f"Corrección lista: {len(cambios)} cambios")
    return out


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Uso: python corrector.py carpeta_salida [audio_original]")
    r = corregir(Path(sys.argv[1]), audio_mezcla=Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    print(f"Tonalidad: {r['tonalidad']['nombre']}")
    print(f"Cambios: {r['resumen_cambios']}")
    print(f"Armonía antes: {r['armonia']['antes']}  después: {r['armonia']['despues']}")
    print(f"MIDI corregido: {r['midi']}")
