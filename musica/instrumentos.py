"""
musica/instrumentos.py - Instrumentos para escuchar, probar y comparar lo generado (sintetizador interno o Vital).

  - Preset por papel (lead, pluck, pad, arpegio, bajo, sub, 808...) del sintetizador interno (synth/), exportable a
    Vital (.vital) con synth/vital.py.
  - render_pista(): toca una pista con un preset del sintetizador interno o con el Vital REAL (si está instalado,
    vía synth/vital_render.py y pedalboard) y una batería sintetizada sencilla.
  - comparar_presets(): la misma pista con varios presets; para cada uno, claridad de las notas (se transcribe el
    audio y se compara con el MIDI), brillo, ataque y, si hay audio de referencia, parecido medido con los
    rasgos del Sound Matcher. Nunca se afirma "idéntico": se informa el parecido medido.
  - Configuraciones de instrumento guardadas (JSON): rol, rango, preset, programa GM y ajustes.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .generador import INSTRUMENTOS

SR = 44100
PRESET_ROL = {"melodia": "lead", "lead": "lead brillante", "pluck": "pluck brillante", "riff": "lead", "contramelodia": "lead suave",
              "acordes": "chord", "pad": "pad cálido", "arpegio": "arp", "bajo": "bass", "sub": "sub bass", "808": "808 sub bass largo"}


def parametros_rol(rol: str, texto: str | None = None):
    from synth import texto as TX
    return TX.interpretar(texto or PRESET_ROL.get(rol, "lead"))["parametros"]


# ----------------------------------------------------------------------------- render
def bateria(notas: list, sr: int = SR, fin: float | None = None) -> np.ndarray:
    """Batería sintetizada mínima (bombo, caja, palmas, hi-hats, toms, platos) para poder escuchar el patrón."""
    dur = (fin or max((n[1] for n in notas), default=1.0)) + 1.0
    out = np.zeros(int(dur * sr))
    rng = np.random.default_rng(0)
    for s, e, p, v in notas:
        a = int(s * sr)
        g = v / 127
        if p in (35, 36):
            t = np.arange(int(0.35 * sr)) / sr
            x = np.sin(2 * np.pi * (50 + 110 * np.exp(-t * 30)) * t) * np.exp(-t * 9)
        elif p in (38, 40, 37, 39):
            t = np.arange(int(0.2 * sr)) / sr
            x = (0.6 * rng.standard_normal(len(t)) + 0.4 * np.sin(2 * np.pi * 190 * t)) * np.exp(-t * 22)
        elif p in (42, 44, 46, 22, 26):
            L = 0.05 if p != 46 else 0.3
            t = np.arange(int(L * sr)) / sr
            x = np.diff(rng.standard_normal(len(t) + 1)) * np.exp(-t * (80 if p != 46 else 12)) * 0.5
        elif p in (49, 51, 52, 55, 57, 59):
            t = np.arange(int(1.2 * sr)) / sr
            x = np.diff(rng.standard_normal(len(t) + 1)) * np.exp(-t * 3) * 0.35
        else:     # toms
            t = np.arange(int(0.3 * sr)) / sr
            f = 80 + (p - 41) * 12
            x = np.sin(2 * np.pi * f * t) * np.exp(-t * 12)
        b = min(len(out), a + len(x))
        out[a:b] += g * x[:b - a]
    return np.stack([out, out])


def render_pista(pista, sr: int = SR, texto_preset: str | None = None, vital_preset: dict | None = None,
                 fin: float | None = None) -> tuple[np.ndarray, str]:
    """Audio estéreo de una pista y el motor usado ('vital', 'sintetizador' o 'bateria')."""
    if pista.bateria:
        return bateria(pista.notas, sr, fin), "bateria"
    notas = [(n[0], max(0.03, n[1] - n[0]), n[2], n[3] / 127) for n in pista.notas]
    if vital_preset is not None:
        from synth.servicio import vital_real
        v = vital_real()
        v.cargar_preset(vital_preset)
        return v.render([(a, d, m, vel) for a, d, m, vel in notas], sr), "vital"
    from synth import motor
    p = parametros_rol(pista.rol, texto_preset)
    return motor.render(p, notas, sr), "sintetizador"


def mezclar(pistas_audio: list, ganancias: list | None = None) -> np.ndarray:
    n = max(a.shape[1] for a in pistas_audio)
    out = np.zeros((2, n))
    for k, a in enumerate(pistas_audio):
        g = (ganancias or [1.0] * len(pistas_audio))[k]
        out[:, :a.shape[1]] += g * a
    pico = np.abs(out).max()
    return out / pico * 0.89 if pico > 0.89 else out


def render_pieza(pz, sr: int = SR, presets: dict | None = None) -> tuple[np.ndarray, list]:
    """Mezcla de todas las pistas. presets: {nombre_pista: texto de preset o {'vital': data}}."""
    fin = max((n[1] for _, n in pz.notas(True)), default=1.0)
    audios, motores = [], []
    for p in pz.pistas:
        pr = (presets or {}).get(p.nombre)
        a, m = render_pista(p, sr, pr if isinstance(pr, str) else None,
                            pr.get("vital") if isinstance(pr, dict) else None, fin)
        # equilibrio: cada pista a un nivel de referencia según su papel (la batería y el bajo, delante)
        rms = np.sqrt(np.mean(a ** 2)) + 1e-9
        objetivo = {"percusion": 0.16, "bajo": 0.14, "808": 0.15, "sub": 0.13, "pad": 0.07, "acordes": 0.09}.get(p.rol, 0.1)
        audios.append(a * (objetivo / rms))
        motores.append(m)
    return mezclar(audios), motores


# ----------------------------------------------------------------------------- escuchar lo renderizado
def claridad(pista, audio: np.ndarray, sr: int = SR) -> dict:
    """Se transcribe el audio de la pista (Basic Pitch) y se compara con sus notas MIDI: ¿se oyen las notas
    que se escribieron? F1 de ataques (±70 ms, misma altura o su octava)."""
    import tempfile
    import soundfile as sf
    from .transcripcion import transcribir_instrumento
    if pista.bateria or not pista.notas:
        return {}
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio.T, sr)
        pz, info = transcribir_instrumento(Path(f.name), pista.nombre)
    Path(f.name).unlink(missing_ok=True)
    oidas = pz.pistas[0].notas if pz.pistas else []
    usadas, acierto = set(), 0
    for n in pista.notas:
        for j, m in enumerate(oidas):
            if j not in usadas and abs(m[0] - n[0]) <= 0.07 and (m[2] - n[2]) % 12 == 0:
                usadas.add(j)
                acierto += 1
                break
    prec = acierto / max(len(oidas), 1)
    rec = acierto / max(len(pista.notas), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"f1": round(f1, 3), "notas_midi": len(pista.notas), "notas_oidas": len(oidas)}


def rasgos_audio(audio: np.ndarray, sr: int = SR) -> dict:
    import librosa
    y = audio.mean(0)
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
    rms = librosa.feature.rms(y=y)[0]
    return {"brillo_hz": round(float(np.median(cent)), 1), "nivel_db": round(float(20 * np.log10(rms.mean() + 1e-9)), 1)}


def comparar_presets(pista, presets: dict, referencia: np.ndarray | None = None, sr: int = SR) -> list:
    """presets: {nombre: texto de preset interno | {'vital': data}}. Devuelve una fila por preset."""
    filas = []
    for nombre, pr in presets.items():
        try:
            a, motor = render_pista(pista, sr, pr if isinstance(pr, str) else None,
                                    pr.get("vital") if isinstance(pr, dict) else None)
        except Exception as e:   # noqa: BLE001 - Vital no disponible, etc.
            filas.append({"preset": nombre, "error": str(e)[:160]})
            continue
        fila = {"preset": nombre, "motor": motor, **rasgos_audio(a, sr), "claridad": claridad(pista, a, sr)}
        if referencia is not None:
            from synth import emparejar
            import librosa
            obj = emparejar.Objetivo(referencia, sr)
            a22 = np.stack([librosa.resample(x, orig_sr=sr, target_sr=emparejar.SR) for x in a])
            if a22.shape[1] < obj.n:
                a22 = np.pad(a22, ((0, 0), (0, obj.n - a22.shape[1])))
            fila["parecido_referencia"] = round(emparejar.parecido(obj.rasgos, emparejar.rasgos(a22[:, :obj.n])), 4)
        filas.append(fila)
    return filas


# ----------------------------------------------------------------------------- configuraciones guardadas
class Configuraciones:
    def __init__(self, ruta: Path):
        self.ruta = Path(ruta)
        self.datos = json.loads(self.ruta.read_text()) if self.ruta.exists() else {}

    def guardar(self, nombre: str, rol: str, preset: str = "", vital: str = "", programa: int | None = None,
                rango: list | None = None, velocity: int | None = None, notas: str = "") -> dict:
        info = INSTRUMENTOS.get(rol, INSTRUMENTOS["melodia"])
        c = {"nombre": nombre, "rol": rol, "preset": preset or PRESET_ROL.get(rol, ""), "vital": vital,
             "programa": info["programa"] if programa is None else int(programa),
             "rango": list(rango or info["rango"]), "velocity": velocity, "notas": notas}
        self.datos[nombre] = c
        self.ruta.parent.mkdir(parents=True, exist_ok=True)
        self.ruta.write_text(json.dumps(self.datos, ensure_ascii=False, indent=1))
        return c

    def borrar(self, nombre: str):
        self.datos.pop(nombre, None)
        self.ruta.write_text(json.dumps(self.datos, ensure_ascii=False, indent=1))

    def lista(self) -> list:
        return list(self.datos.values())
