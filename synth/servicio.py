"""
synth/servicio.py - Sesiones del AI Synth Designer (lo que usa la API de la app).

Una sesión es una carpeta con:
  original.wav            el sonido a reconstruir (subido o recortado de una pista del proyecto)
  sesion.json             análisis, parámetros actuales, resultado del Sound Matcher, origen
  render_*.wav            audios generados con el preset
  preset.json / .vital    exportaciones

Integración con el proyecto: preset_de_pista() toma el sample más limpio de una pista (sonidos.json),
reconstruye su sonido y guarda en salida/synth/ el preset, su .vital, un WAV de referencia y la
confianza (= parecido medido), junto al MIDI de esa pista.
"""
from __future__ import annotations

import json
import shutil
import time
import uuid
from pathlib import Path

import numpy as np

from . import analisis, emparejar, motor, texto, vital
from .motor import Parametros

SR = 44100


def _leer(carpeta: Path) -> dict:
    f = carpeta / "sesion.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _guardar(carpeta: Path, d: dict):
    (carpeta / "sesion.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))


def nueva(raiz: Path, audio_ruta: Path | None = None, nombre: str = "Sonido", origen: dict | None = None) -> str:
    sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    c = Path(raiz) / sid
    c.mkdir(parents=True)
    d = {"id": sid, "nombre": nombre, "origen": origen or {}, "creado": time.time(),
         "parametros": Parametros().dict()}
    if audio_ruta is not None:
        a = analisis.cargar(audio_ruta, SR, max_s=12.0)
        motor.guardar_wav(c / "original.wav", a, SR, 24)
        d["analisis"] = analisis.analizar(a, SR)
        d["parametros"] = analisis.parametros_iniciales(d["analisis"]).dict()
        d["nota"] = d["analisis"]["nota_midi"] or 60
    _guardar(c, d)
    return sid


def estado(raiz: Path, sid: str) -> dict:
    return _leer(Path(raiz) / sid)


def poner_parametros(raiz: Path, sid: str, parametros: dict) -> dict:
    c = Path(raiz) / sid
    d = _leer(c)
    d["parametros"] = Parametros.desde({**d.get("parametros", {}), **parametros}).dict()
    d.pop("matcher", None) if parametros.get("_manual") else None
    _guardar(c, d)
    return d


def desde_texto(raiz: Path, sid: str, instruccion: str) -> dict:
    c = Path(raiz) / sid
    d = _leer(c)
    r = texto.interpretar(instruccion)
    d["texto"] = {"instruccion": instruccion, "entendido": r["entendido"], "plantilla": r["plantilla"]}
    if r["reconstruir"]:
        d["texto"]["reconstruir"] = True
    else:
        d["parametros"] = r["parametros"].dict()
        d["nombre"] = instruccion[:60]
    _guardar(c, d)
    return d


def reconstruir(raiz: Path, sid: str, evaluaciones: int = 300, progreso=None) -> dict:
    c = Path(raiz) / sid
    d = _leer(c)
    if not (c / "original.wav").exists():
        raise ValueError("Esta sesión no tiene sonido original: sube un audio o elige una pista.")
    a = analisis.cargar(c / "original.wav", SR, max_s=4.0)
    # la nota más fuerte y su duración (el matcher trabaja con una nota)
    r = emparejar.emparejar(a, SR, midi=d.get("nota"), evaluaciones=evaluaciones, progreso=progreso)
    d["parametros"] = r["parametros"].dict()
    d["matcher"] = {"parecido": round(r["parecido"], 4), "parecido_inicial": round(r["parecido_inicial"], 4),
                    "distancia": round(r["distancia"], 4), "distancia_inicial": round(r["distancia_inicial"], 4),
                    "evaluaciones": evaluaciones, "dur_nota": r["dur_nota"], "midi": r["midi"],
                    "historia": r["historia"][::max(1, len(r["historia"]) // 40)]}
    d["confianza"] = round(r["parecido"], 3)
    _guardar(c, d)
    renderizar(raiz, sid, "nota")
    return d


def renderizar(raiz: Path, sid: str, modo: str = "nota", sr: int = SR, bits: int = 24, notas: list | None = None) -> Path:
    """modo: nota · acorde · secuencia (notas [s, dur, midi, vel]) · loop (arpegio de 2 compases)."""
    c = Path(raiz) / sid
    d = _leer(c)
    p = Parametros.desde(d.get("parametros"))
    raiz_m = int(round(d.get("nota") or 60))
    m = d.get("matcher") or {}
    if modo == "acorde":
        tipo = "menor"
        ns = [(0.0, 2.0, x, 0.7) for x in motor.acorde(raiz_m, tipo)]
    elif modo == "secuencia" and notas:
        ns = [(float(n[0]), float(n[1]), int(n[2]), float(n[3]) if len(n) > 3 else 0.8) for n in notas]
    elif modo == "loop":
        paso = 0.125
        figura = [0, 3, 7, 12, 7, 3, 0, 3, 7, 12, 15, 12, 7, 3, 0, -5]
        ns = [(k * paso, paso * 0.9, raiz_m + f, 0.8) for k, f in enumerate(figura * 2)]
    else:
        ns = [(0.0, float(m.get("dur_nota") or 1.0), raiz_m, 0.8)]
    audio = motor.render(p, ns, sr=int(sr))
    ruta = c / f"render_{modo}.wav"
    motor.guardar_wav(ruta, audio, int(sr), int(bits))
    return ruta


_VITAL = None


def vital_real():
    """Instancia única del Vital instalado (cargar el plugin tarda)."""
    global _VITAL
    if _VITAL is None:
        from .vital_render import Vital
        _VITAL = Vital()
    return _VITAL


def renderizar_vital(raiz: Path, sid: str) -> dict:
    """Toca el preset actual en el Vital REAL y mide el parecido con el original (si lo hay)."""
    c = Path(raiz) / sid
    d = _leer(c)
    p = Parametros.desde(d.get("parametros"))
    data, avisos = vital.exportar(p, d.get("nombre") or "AI MIDI Studio")
    v = vital_real()
    via = v.cargar_preset(data)
    m = d.get("matcher") or {}
    dur = float(m.get("dur_nota") or 1.0)
    audio = v.render([(0.0, dur, int(round(d.get("nota") or 60)), 0.8)], SR)
    pico = float(np.abs(audio).max())
    if pico > 0.89:
        audio = audio * (0.89 / pico)
    motor.guardar_wav(c / "render_vital.wav", audio, SR, 24)
    res = {"via": via, "pico": round(pico, 4), "avisos": avisos}
    if (c / "original.wav").exists():
        orig = analisis.cargar(c / "original.wav", SR, max_s=4.0)
        obj = emparejar.Objetivo(orig, SR)
        import librosa
        a22 = np.stack([librosa.resample(x, orig_sr=SR, target_sr=emparejar.SR) for x in audio])
        if a22.shape[1] < obj.n:
            a22 = np.pad(a22, ((0, 0), (0, obj.n - a22.shape[1])))
        res["parecido_vital"] = round(emparejar.parecido(obj.rasgos, emparejar.rasgos(a22[:, :obj.n])), 4)
    d["vital"] = res
    _guardar(c, d)
    return res


def exportar(raiz: Path, sid: str, formato: str) -> tuple[Path, list]:
    c = Path(raiz) / sid
    d = _leer(c)
    p = Parametros.desde(d.get("parametros"))
    nombre = d.get("nombre") or "AI MIDI Studio"
    avisos = []
    if formato == "vital_original":
        if not (c / "original.wav").exists():
            raise ValueError("Esta sesión no tiene sonido original.")
        import soundfile as sf
        a, sr = sf.read(str(c / "original.wav"), always_2d=True, dtype="float32")
        nm = (d.get("analisis") or {}).get("nota_midi")
        nota = float(d.get("nota") or nm or 60)
        if nm and abs(float(nm) - nota) < 1:
            nota = float(nm)
        raiz_m = int(round(nota))
        data, avisos = vital.exportar_sample(a.T, sr, raiz_m, int(round((nota - raiz_m) * 100)), f"{nombre} (original)")
        ruta = c / f"{_limpio(nombre)} (sonido original).vital"
        ruta.write_text(json.dumps(data))
        return ruta, avisos
    if formato == "vital":
        ruta = c / f"{_limpio(nombre)}.vital"
        coment = ""
        if d.get("matcher"):
            coment = f"Parecido medido con el sonido original: {100 * d['matcher']['parecido']:.1f} %."
        avisos = vital.guardar(ruta, p, nombre, comentario=coment)
    else:
        ruta = c / f"{_limpio(nombre)}.json"
        motor.guardar_preset(ruta, p, {"nombre": nombre, "confianza": d.get("confianza"),
                                       "nota": "Parámetros estimados (aproximación), no el preset original."})
    return ruta, avisos


def _limpio(t: str) -> str:
    import re
    return re.sub(r"[^\w\- ]", "", t).strip().replace(" ", "_")[:50] or "preset"


# ----------------------------------------------------------------------------- pistas del proyecto
def mejor_sample(salida: Path, pista: int) -> Path | None:
    """El sample más largo y limpio de la pista (de los recortados del stem)."""
    si = Path(salida) / "sonidos" / "sonidos.json"
    if not si.exists():
        return None
    for ent in json.loads(si.read_text())["pistas"]:
        if ent["pista"] != pista or ent.get("bateria"):
            continue
        ms = ent["muestras"]
        if not ms:
            return None
        import soundfile as sf

        def puntos(m):
            info = sf.info(str(Path(salida) / "sonidos" / m["archivo"]))
            return (1 if m.get("limpia") else 0, min(info.duration, 2.5), -abs(m["raiz"] - 60) / 24)
        return Path(salida) / "sonidos" / max(ms, key=puntos)["archivo"]
    return None


def preset_de_pista(salida: Path, raiz_sesiones: Path, pista: int, nombre: str, evaluaciones: int = 300,
                    progreso=None) -> dict:
    s = mejor_sample(salida, pista)
    if s is None:
        raise ValueError("Esta pista no tiene sonidos recortados (o es batería).")
    sid = nueva(raiz_sesiones, s, nombre, {"tipo": "pista", "pista": pista, "sample": s.name})
    try:   # la altura real del sample es la que se recortó (más fiable que estimarla)
        import re
        idx_s = json.loads((Path(salida) / "sonidos" / "sonidos.json").read_text())
        raiz_m = next(m["raiz"] for e in idx_s["pistas"] if e["pista"] == pista for m in e["muestras"]
                      if m["archivo"].endswith(s.name))
        dd = _leer(Path(raiz_sesiones) / sid)
        dd["nota"] = raiz_m
        _guardar(Path(raiz_sesiones) / sid, dd)
    except StopIteration:
        pass
    d = reconstruir(raiz_sesiones, sid, evaluaciones, progreso)
    destino = Path(salida) / "synth"
    destino.mkdir(exist_ok=True)
    base = f"{pista + 1:02d}_{_limpio(nombre)}"
    p = Parametros.desde(d["parametros"])
    motor.guardar_preset(destino / f"{base}.json", p, {"nombre": nombre, "pista": pista, "sesion": sid,
                                                       "confianza": d["confianza"], "analisis_categoria": d["analisis"]["categoria"],
                                                       "nota": "Parámetros estimados (aproximación), no el preset original."})
    vital.guardar(destino / f"{base}.vital", p, nombre,
                  comentario=f"Pista '{nombre}'. Parecido medido: {100 * d['confianza']:.1f} %.")
    shutil.copy(Path(raiz_sesiones) / sid / "render_nota.wav", destino / f"{base} (reconstruido).wav")
    shutil.copy(Path(raiz_sesiones) / sid / "original.wav", destino / f"{base} (original).wav")
    indice = destino / "synth.json"
    idx = json.loads(indice.read_text()) if indice.exists() else {}
    idx[str(pista)] = {"nombre": nombre, "sesion": sid, "base": base, "confianza": d["confianza"],
                       "categoria": d["analisis"]["categoria"]}
    indice.write_text(json.dumps(idx, ensure_ascii=False, indent=1))
    return {**d, "archivos": base}


# ----------------------------------------------------------------------------- Vital con el sonido ORIGINAL
def sample_para_vital(salida: Path, pista: int, notas: list | None = None) -> dict | None:
    """Elige la muestra recortada de la pista que mejor sirve para el oscilador Sample de Vital (uno solo
    por preset): limpia, cercana a la nota típica de la pista (menos transposición = más parecido) y larga."""
    si = Path(salida) / "sonidos" / "sonidos.json"
    if not si.exists():
        return None
    for ent in json.loads(si.read_text())["pistas"]:
        if ent["pista"] != pista or ent.get("bateria") or not ent.get("muestras"):
            continue
        alturas = [int(n[2]) for n in (notas or [])]
        centro = float(np.median(alturas)) if alturas else float(np.median([m["raiz"] for m in ent["muestras"]]))
        import soundfile as sf

        def puntos(m):
            f = Path(salida) / "sonidos" / m["archivo"]
            if not f.exists():
                return (-9, 0, 0)
            return (1 if m.get("limpia") else 0, -abs(m["raiz"] - centro) / 12, min(sf.info(str(f)).duration, 3.0))
        m = max(ent["muestras"], key=puntos)
        if puntos(m)[0] == -9:
            return None
        return {**m, "ruta": str(Path(salida) / "sonidos" / m["archivo"]), "centro": centro}
    return None


def vital_original(salida: Path, pista: int, nombre: str, notas: list | None = None,
                   articulaciones: list | None = None) -> tuple[dict, list] | None:
    """Preset .vital con la grabación real del instrumento en el oscilador Sample (suena como la canción)."""
    m = sample_para_vital(salida, pista, notas)
    if m is None:
        return None
    import soundfile as sf
    a, sr = sf.read(m["ruta"], always_2d=True, dtype="float32")
    rango = None
    if articulaciones and notas:
        import articulacion
        vig = articulacion.vigentes(articulaciones, notas)
        rango = articulacion.rango_bend(vig) if vig else None
    data, avisos = vital.exportar_sample(a.T, sr, m["raiz"], m.get("cents") or 0, f"{nombre} (original)", rango_bend=rango,
                                         comentario=f"Pista '{nombre}'. Muestra {Path(m['archivo']).name}, nota raíz "
                                                    f"MIDI {m['raiz']}.")
    lejos = abs(m["raiz"] - m["centro"])
    if lejos > 7:
        avisos.append(f"La muestra está a {lejos:.0f} semitonos de la nota típica de la pista: lejos de su nota "
                      "el timbre cambia. Para el resto del rango usa el .sf2 (multimuestra).")
    return data, avisos
