"""
synth/vital.py - Exporta un preset del sintetizador de referencia a Vital (.vital).

Formato tomado del código fuente oficial de Vital (github.com/mtytel/vital, GPLv3; aquí solo se
escribe un archivo de datos en su formato, no se usa su código):
  - src/common/load_save.cpp   : el preset es JSON {synth_version, preset_name, author, comments,
                                  settings:{<control>: valor, modulations:[...], wavetables:[...], lfos:[...]}}.
                                  Los controles que faltan toman su valor por defecto.
  - src/common/synth_parameters.cpp : nombres y escalas (env_*_attack es cuártica: valor = segundos^(1/4);
                                  filter_*_cutoff en semitonos MIDI 8-136; unison_detune cuadrática (valor² = %);
                                  lfo frequency exponencial: valor = log2(Hz); distortion_drive en dB -30..30).
  - src/common/line_generator.cpp : una wavetable/LFO puede ser una "línea" {num_points, points, powers,
                                  smooth}: puntos (x, y) en [0,1], salida = 1 - y (y=0 arriba, y=1 abajo).

La traducción es una APROXIMACIÓN: los dos sintetizadores no son idénticos (filtros, envolventes,
unísono). Lo que no tiene equivalente seguro (el ruido) se anota en "comments" y en `avisos`.
Requiere Vital 1.5 o posterior.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .motor import Parametros, _osc

VERSION_VITAL = "1.5.5"
N_MOD = 64


def _linea_onda(forma: float, n: int = 64, nombre="Onda") -> dict:
    """La forma continua del sintetizador de referencia como línea de Vital (n puntos)."""
    xs = np.linspace(0, 1, n, endpoint=False)
    vals = np.array([_osc(float(x), float(forma)) for x in xs])
    vals = vals / (np.abs(vals).max() + 1e-9)
    puntos = []
    for x, v in zip(xs, vals):
        puntos += [round(float(x), 5), round(float((1 - v) / 2), 5)]
    return {"num_points": n, "points": puntos, "powers": [0.0] * n, "name": nombre, "smooth": False}


def _linea_seno(nombre="Seno") -> dict:
    """Seno con 4 puntos y curvatura suave (smooth) — como las formas de LFO de Vital."""
    return {"num_points": 5, "points": [0.0, 0.5, 0.25, 0.0, 0.5, 0.5, 0.75, 1.0, 1.0, 0.5],
            "powers": [0.0] * 5, "name": nombre, "smooth": True}


def _cuartica(seg: float) -> float:
    return float(np.clip(max(seg, 0.0) ** 0.25, 0.0, 2.37842))


def _midi(hz: float) -> float:
    return float(np.clip(69 + 12 * np.log2(max(hz, 1.0) / 440.0), 8.0, 136.0))


def exportar(p: Parametros, nombre: str = "AI MIDI Studio", autor: str = "AI MIDI Studio",
             comentario: str = "") -> tuple[dict, list]:
    """Devuelve (preset_json, avisos)."""
    avisos = []
    s = {}
    # oscilador 1: forma (wavetable de un solo cuadro) + unísono
    s["osc_1_on"] = 1.0
    s["osc_1_level"] = 0.70710678
    s["osc_1_wave_frame"] = 0.0
    voces = int(max(1, min(16, round(p.voces))))
    s["osc_1_unison_voices"] = float(voces)
    # detune de Vital: % del "detune range" (2 semitonos por defecto); el nuestro: cents entre voces extremas
    porcentaje = float(np.clip(p.detune / 200.0 * 100.0, 0, 100)) if voces > 1 else 0.0
    s["osc_1_unison_detune"] = float(np.sqrt(porcentaje))
    s["osc_1_detune_range"] = 2.0
    s["osc_1_stereo_spread"] = float(np.clip(p.ancho_unison, 0, 1))
    s["osc_1_random_phase"] = 1.0
    # sub: oscilador 2 seno una octava abajo
    if p.sub > 0.02:
        s["osc_2_on"] = 1.0
        s["osc_2_transpose"] = -12.0
        s["osc_2_level"] = float(np.sqrt(np.clip(p.sub, 0, 1)) * 0.70710678)
        s["osc_2_unison_voices"] = 1.0
        s["filter_1_osc2_input"] = 1.0
    else:
        s["osc_2_on"] = 0.0
    s["osc_3_on"] = 0.0
    if p.ruido > 0.02:
        avisos.append(f"Ruido ({p.ruido:.2f}) no exportado: el sample de Vital depende de tu instalación.")
    # filtro 1 (modelo analógico, 12 dB; blend 0 = paso bajo, 1 = banda, 2 = paso alto)
    s["filter_1_on"] = 1.0
    s["filter_1_model"] = 0.0
    s["filter_1_style"] = 0.0
    s["filter_1_blend"] = {"lp": 0.0, "bp": 1.0, "hp": 2.0}.get(p.filtro, 0.0)
    s["filter_1_cutoff"] = _midi(p.cutoff)
    s["filter_1_resonance"] = float(np.clip(p.resonancia, 0, 1))
    s["filter_1_keytrack"] = float(np.clip(p.keytrack, -1, 1))
    s["filter_1_osc1_input"] = 1.0
    # envolvente 1 = amplitud
    s["env_1_attack"] = _cuartica(p.attack)
    s["env_1_decay"] = _cuartica(p.decay)
    s["env_1_sustain"] = float(np.clip(p.sustain, 0, 1))
    s["env_1_release"] = _cuartica(p.release)
    mods = []

    def modular(fuente, destino, cantidad, bipolar=False):
        k = len(mods) + 1
        mods.append({"source": fuente, "destination": destino})
        s[f"modulation_{k}_amount"] = float(np.clip(cantidad, -1, 1))
        s[f"modulation_{k}_bipolar"] = 1.0 if bipolar else 0.0

    # envolvente 2 -> cutoff (rango del cutoff: 128 semitonos)
    if abs(p.env_filtro) > 0.5:
        s["env_2_attack"] = _cuartica(0.001)
        s["env_2_decay"] = _cuartica(p.decay_filtro)
        s["env_2_sustain"] = 0.0
        s["env_2_release"] = _cuartica(p.decay_filtro)
        modular("env_2", "filter_1_cutoff", p.env_filtro / 128.0)
    # LFO 1 (seno, en segundos/Hz)
    lfo_usado = p.lfo_pitch > 0.5 or p.lfo_cutoff > 0.2 or p.lfo_amp > 0.02
    if lfo_usado:
        s["lfo_1_sync"] = 0.0
        s["lfo_1_frequency"] = float(np.clip(np.log2(max(p.lfo_hz, 0.01)), -7, 9))
        if p.lfo_pitch > 0.5:   # tune: -1..1 semitono -> rango 2 semitonos
            modular("lfo_1", "osc_1_tune", p.lfo_pitch / 100.0 / 2.0, bipolar=True)
        if p.lfo_cutoff > 0.2:
            modular("lfo_1", "filter_1_cutoff", p.lfo_cutoff / 128.0, bipolar=True)
        if p.lfo_amp > 0.02:
            modular("lfo_1", "osc_1_level", -p.lfo_amp * 0.5)
    # efectos
    if p.distorsion > 0.02:
        s["distortion_on"] = 1.0
        s["distortion_type"] = 0.0          # Soft Clip
        s["distortion_drive"] = float(np.clip(-30 + 60 * p.distorsion * 0.6, -30, 30))
        s["distortion_mix"] = 1.0
    if p.delay > 0.02:
        s["delay_on"] = 1.0
        s["delay_sync"] = 0.0
        s["delay_frequency"] = float(np.clip(np.log2(1.0 / max(p.delay_t, 0.01)), -2, 9))
        s["delay_feedback"] = float(np.clip(p.delay_fb, -1, 1))
        s["delay_dry_wet"] = float(np.clip(p.delay, 0, 1))
    if p.reverb > 0.02:
        s["reverb_on"] = 1.0
        s["reverb_dry_wet"] = float(np.clip(p.reverb, 0, 1))
        s["reverb_size"] = float(np.clip(p.reverb_tam, 0, 1))
    mods += [{"source": "", "destination": ""}] * (N_MOD - len(mods))
    s["modulations"] = mods
    onda = _linea_onda(p.forma, nombre=f"Forma {p.forma:.2f}")
    s["wavetables"] = [onda, _linea_seno("Sub"), _linea_onda(2.0, nombre="Sierra")]
    s["lfos"] = [_linea_seno("Seno")] + [_linea_seno("Seno") for _ in range(7)]
    texto = (comentario + "\n" if comentario else "") + \
        "Aproximación generada por AI MIDI Studio (AI Synth Designer); no es el preset original."
    if avisos:
        texto += "\n" + " ".join(avisos)
    data = {"synth_version": VERSION_VITAL, "preset_name": nombre[:60], "author": autor, "comments": texto,
            "preset_style": "", "macro1": "MACRO 1", "macro2": "MACRO 2", "macro3": "MACRO 3", "macro4": "MACRO 4",
            "settings": s}
    return data, avisos


def guardar(ruta: Path, p: Parametros, nombre: str, **k) -> list:
    data, avisos = exportar(p, nombre, **k)
    Path(ruta).write_text(json.dumps(data))
    return avisos


def validar_con_fuente(data: dict, ruta_cpp: Path) -> list:
    """Comprueba nombres y rangos contra synth_parameters.cpp de Vital (para las pruebas)."""
    import re
    txt = Path(ruta_cpp).read_text()
    bloques = {"": "parameter_list[]", "env": "env_parameter_list[]", "lfo": "lfo_parameter_list[]",
               "filter": "filter_parameter_list[]", "osc": "osc_parameter_list[]", "modulation": "mod_parameter_list[]"}
    rangos = {}
    for pref, marca in bloques.items():
        i = txt.index(marca)
        j = txt.index("};", i)
        for nom, lo, hi in re.findall(r'\{ "(\w+)", 0x[0-9a-fA-F]+, ([^,]+), ([^,]+),', txt[i:j]):
            rangos[(pref, nom)] = (lo.strip(), hi.strip())
    errores = []
    for k, v in data["settings"].items():
        if k in ("modulations", "wavetables", "lfos", "sample"):
            continue
        m = re.match(r"(env|lfo|filter|osc|modulation)_\d+_(\w+)$", k)
        clave = (m.group(1), m.group(2)) if m else ("", k)
        if clave not in rangos:
            errores.append(f"parámetro desconocido: {k}")
            continue
        lo, hi = rangos[clave]
        try:
            lo_f, hi_f = float(lo.rstrip("f")), float(hi.rstrip("f"))
            if not lo_f - 1e-6 <= float(v) <= hi_f + 1e-6:
                errores.append(f"{k}={v} fuera de [{lo_f}, {hi_f}]")
        except ValueError:
            pass   # rangos con constantes simbólicas
    return errores


# ----------------------------------------------------------------------------- preset con el AUDIO ORIGINAL
def exportar_sample(audio: np.ndarray, sr: int, raiz: int, cents: int = 0, nombre: str = "AI MIDI Studio",
                    autor: str = "AI MIDI Studio", liberacion: float = 0.15, bucle: bool = False,
                    comentario: str = "", rango_bend: int | None = None) -> tuple[dict, list]:
    """Preset de Vital cuyo oscilador SAMPLE es la grabación real de la nota (suena como la canción).

    Formato (src/synthesis/producers/sample_source.cpp, Sample::stateToJson): settings.sample =
    {name, length, sample_rate, samples: base64 de PCM int16, samples_stereo: igual (canal derecho)}.
    Afinación (src/synthesis/framework/common.h: kMidiTrackCenter = 60): con sample_keytrack=1 el sample suena a
    su altura original en el Do4 (MIDI 60), así que sample_transpose = 60 - raíz y sample_tune = -cents/100.
    Límite de Vital: 1.764.000 muestras por sample."""
    import base64
    data, avisos = exportar(Parametros(), nombre, autor)
    s = data["settings"]
    x = np.asarray(audio, dtype=np.float32)
    if x.ndim == 1:
        x = np.stack([x, x])
    x = x[:2, :1764000]
    pico = float(np.abs(x).max()) or 1.0
    x = x / pico * 0.95
    pcm = lambda c: base64.b64encode(np.clip(np.round(c * 32767), -32768, 32767).astype("<i2").tobytes()).decode()
    estereo = x.shape[0] == 2 and not np.allclose(x[0], x[1], atol=1e-4)
    s["sample"] = {"name": nombre[:60], "length": int(x.shape[1]), "sample_rate": int(sr), "samples": pcm(x[0])}
    if estereo:
        s["sample"]["samples_stereo"] = pcm(x[1])
    # solo el sample: osciladores apagados, sin filtro, sample directo a efectos (destino por defecto de Vital)
    for k in ("osc_1_on", "osc_2_on", "osc_3_on", "filter_1_on", "distortion_on", "delay_on", "reverb_on"):
        s[k] = 0.0
    s.update({"sample_on": 1.0, "sample_keytrack": 1.0, "sample_loop": 1.0 if bucle else 0.0, "sample_level": 0.70710678,
              "sample_transpose": float(np.clip(60 - int(raiz), -48, 48)), "sample_tune": float(np.clip(-cents / 100.0, -1, 1)),
              "sample_random_phase": 0.0, "sample_destination": 3.0})
    if rango_bend:      # mismo rango de pitch bend que declara el MIDI (glides de más de 2 semitonos)
        s["pitch_bend_range"] = float(np.clip(rango_bend, 0, 48))
    # envolvente de amplitud: el sample ya trae su ataque y su caída; solo se suaviza el final
    s.update({"env_1_attack": _cuartica(0.0), "env_1_decay": _cuartica(1.0), "env_1_sustain": 1.0,
              "env_1_release": _cuartica(liberacion)})
    s["modulations"] = [{"source": "", "destination": ""}] * N_MOD
    for k in list(s):
        if k.startswith("modulation_"):
            s.pop(k)
    data["comments"] = ((comentario + "\n") if comentario else "") + (
        "Oscilador Sample con la grabación original de la canción (AI MIDI Studio). Suena como el original en "
        "su nota; lejos de ella se transpone (más grave o agudo cambia el timbre).")
    if abs(60 - int(raiz)) > 48:
        avisos.append("La nota raíz está a más de 4 octavas del Do4: Vital no puede transponer tanto.")
    return data, avisos


def leer_sample(data: dict) -> tuple[np.ndarray, int]:
    """Decodifica el sample de un preset (para pruebas)."""
    import base64
    smp = data["settings"]["sample"]
    a = np.frombuffer(base64.b64decode(smp["samples"]), "<i2").astype(np.float32) / 32767
    if "samples_stereo" in smp:
        a = np.stack([a, np.frombuffer(base64.b64decode(smp["samples_stereo"]), "<i2").astype(np.float32) / 32767])
    return a, smp["sample_rate"]


# ----------------------------------------------------------------------------- carpeta de datos de Vital
def carpeta_datos_vital() -> Path:
    """Carpeta donde Vital busca presets (src/common/load_save.cpp, LoadSave::getDataDirectory):
    la "data_directory" de su configuración si la cambiaste; si no, Documentos/Vital (Windows),
    ~/Music/Vital (Mac) o ~/.local/share/vital (Linux). La configuración es <carpeta de JUCE>/vital/Vital.config."""
    import os
    import sys
    home = Path.home()
    if sys.platform == "win32":
        confs = [Path(os.environ.get("APPDATA", home)) / "vital" / "Vital.config"]
        defecto = home / "Documents" / "Vital"
    elif sys.platform == "darwin":
        confs = [home / "Library" / "Application Support" / "vital" / "Vital.config"]
        defecto = home / "Music" / "Vital"
    else:
        confs = [home / ".vital" / "Vital.config"]
        defecto = home / ".local" / "share" / "vital"
    for c in confs:
        try:
            d = json.loads(c.read_text()).get("data_directory")
            if d and Path(d).is_dir():
                return Path(d)
        except (OSError, ValueError, AttributeError):
            pass
    return defecto


def instalar_en_vital(presets: dict, cancion: str, carpeta: Path | None = None) -> Path:
    """Copia presets {nombre: data} a <datos de Vital>/AI MIDI Studio/Presets/<canción>/. Vital busca presets en
    cada subcarpeta de su carpeta de datos que tenga "Presets" (LoadSave::getDirectories), así que aparecen en
    su navegador de presets (también dentro de FL Studio) sin importarlos a mano."""
    import re
    base = Path(carpeta) if carpeta else carpeta_datos_vital()
    destino = base / "AI MIDI Studio" / "Presets" / (re.sub(r'[\\/:*?"<>|]+', "-", cancion).strip()[:60] or "Canción")
    destino.mkdir(parents=True, exist_ok=True)
    for nombre, data in presets.items():
        limpio = re.sub(r'[\\/:*?"<>|]+', "-", nombre).strip()[:80] or "preset"
        (destino / f"{limpio}.vital").write_text(json.dumps(data))
    return destino
