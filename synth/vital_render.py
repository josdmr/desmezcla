"""
synth/vital_render.py - Renderiza presets con el Vital REAL instalado (VST3), desde Python.

Cómo (sin inventar formatos):
  - El plugin se carga con pedalboard (Spotify, GPLv3), que hospeda VST3 y AU y renderiza MIDI.
  - En el código de Vital (src/plugin/synth_plugin.cpp), getStateInformation/setStateInformation
    guardan y leen EXACTAMENTE el JSON del preset (LoadSave::stateToJson + "tuning").
  - En VST3, el host (JUCE) envuelve ese JSON con su propio encabezado/cierre. Como ese envoltorio
    no está documentado, aquí no se construye a mano: se LEE el estado real del Vital cargado, se
    localiza su JSON y se sustituye por el del preset (ajustando un campo de tamaño si lo hay).
    Después se COMPRUEBA que Vital lo aceptó (el nombre del preset aparece al releer el estado).
  - Si esa vía fallara, se usa la otra oficial: los parámetros automatizables del plugin
    (solo valores numéricos; sin wavetables ni modulaciones), y se indica en el resultado.

Requiere Vital en VST3 (Windows: C:\\Program Files\\Common Files\\VST3\\Vital.vst3; Mac: VST3 o AU).
El VST2 (Vital.dll) no se puede hospedar con pedalboard.

  python -m synth.vital_render --diagnostico      (prueba completa en tu ordenador)
"""
from __future__ import annotations

import json
import os
import platform
import struct
import sys
from pathlib import Path

import numpy as np

CANDIDATAS = {
    "Windows": [r"C:\Program Files\Common Files\VST3\Vital.vst3", r"C:\Program Files (x86)\Common Files\VST3\Vital.vst3"],
    "Darwin": ["/Library/Audio/Plug-Ins/VST3/Vital.vst3", "~/Library/Audio/Plug-Ins/VST3/Vital.vst3",
               "/Library/Audio/Plug-Ins/Components/Vital.component", "~/Library/Audio/Plug-Ins/Components/Vital.component"],
    "Linux": ["~/.vst3/Vital.vst3", "/usr/lib/vst3/Vital.vst3", "/usr/local/lib/vst3/Vital.vst3"],
}
AJUSTES = Path(__file__).resolve().parent.parent / ".vital_ruta"


def buscar_vital() -> Path | None:
    """Ruta del Vital VST3/AU: la elegida por el usuario, DESMEZCLA_VITAL o las rutas estándar."""
    elegidas = []
    if AJUSTES.exists():
        elegidas.append(AJUSTES.read_text().strip())
    if os.environ.get("DESMEZCLA_VITAL"):
        elegidas.append(os.environ["DESMEZCLA_VITAL"])
    elegidas += CANDIDATAS.get(platform.system(), [])
    for c in elegidas:
        p = Path(os.path.expanduser(c))
        if p.exists():
            return p
    return None


# ----------------------------------------------------------------------------- estado <-> JSON
def localizar_json(estado: bytes) -> tuple[int, int] | None:
    """(inicio, fin) del JSON del preset de Vital dentro del estado del plugin."""
    i = estado.find(b'{"')
    while i >= 0:
        prof, en_cadena, escape = 0, False, False
        for j in range(i, len(estado)):
            c = estado[j]
            if en_cadena:
                if escape:
                    escape = False
                elif c == 0x5C:
                    escape = True
                elif c == 0x22:
                    en_cadena = False
            elif c == 0x22:
                en_cadena = True
            elif c == 0x7B:
                prof += 1
            elif c == 0x7D:
                prof -= 1
                if prof == 0:
                    trozo = estado[i:j + 1]
                    try:
                        d = json.loads(trozo.decode("utf-8"))
                        if isinstance(d, dict) and "settings" in d:
                            return i, j + 1
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        pass
                    break
        i = estado.find(b'{"', i + 2)
    return None


def sustituir_json(estado: bytes, preset: dict) -> bytes:
    """Cambia el JSON del estado por el del preset. Si justo antes hay un entero (32/64 bits, little o big
    endian) igual al tamaño del bloque JSON (con o sin el 0 final), se actualiza."""
    pos = localizar_json(estado)
    if pos is None:
        raise ValueError("No se encontró el JSON del preset dentro del estado de Vital.")
    a, b = pos
    viejo = estado[a:b]
    nuevo_json = json.dumps(preset, separators=(",", ":")).encode("utf-8")
    cab, cola = bytearray(estado[:a]), estado[b:]
    for ancho, fmt in ((4, "<I"), (4, ">I"), (8, "<Q"), (8, ">Q")):
        if a < ancho:
            continue
        valor = struct.unpack(fmt, bytes(cab[a - ancho:a]))[0]
        for extra in (0, 1):
            if valor == len(viejo) + extra:
                cab[a - ancho:a] = struct.pack(fmt, len(nuevo_json) + extra)
                break
        else:
            continue
        break
    # un tamaño total del bloque al principio (p. ej. cabecera de 8 bytes del host) también se ajusta
    delta = len(nuevo_json) - len(viejo)
    for ancho, fmt in ((4, "<I"), (8, "<Q")):
        if len(cab) >= ancho and delta:
            total = struct.unpack(fmt, bytes(cab[:ancho]))[0]
            if total == len(estado) - ancho or total == len(estado):
                cab[:ancho] = struct.pack(fmt, total + delta)
                break
    return bytes(cab) + nuevo_json + cola


# ----------------------------------------------------------------------------- Vital
class Vital:
    def __init__(self, ruta: Path | None = None):
        import pedalboard
        self.ruta = Path(ruta) if ruta else buscar_vital()
        if self.ruta is None:
            raise FileNotFoundError("No se encontró Vital (VST3). Elige su archivo Vital.vst3 en Ajustes.")
        nombres = pedalboard.VST3Plugin.get_plugin_names_for_file(str(self.ruta)) if self.ruta.suffix == ".vst3" else []
        nombre = next((n for n in nombres if "fx" not in n.lower()), None)
        self.plugin = pedalboard.load_plugin(str(self.ruta), plugin_name=nombre) if nombre else pedalboard.load_plugin(str(self.ruta))
        if not self.plugin.is_instrument:
            raise RuntimeError(f"{self.ruta.name} no es un instrumento (¿cargaste Vital FX?).")
        self.estado_base = self.plugin.raw_state
        self.via = None

    def cargar_preset(self, preset: dict) -> str:
        """Carga el preset en Vital. Devuelve la vía usada: 'estado' (preset completo) o 'parametros'."""
        marca = f"AI-MIDI-{abs(hash(json.dumps(preset, sort_keys=True))) % 10 ** 8}"
        preset = {**preset, "preset_name": marca}
        try:
            self.plugin.raw_state = sustituir_json(self.estado_base, preset)
            if marca.encode() in self.plugin.raw_state:
                self.via = "estado"
                return self.via
        except Exception as e:  # noqa: BLE001
            self.error_estado = str(e)
        self.plugin.raw_state = self.estado_base
        self._por_parametros(preset["settings"])
        self.via = "parametros"
        return self.via

    def _por_parametros(self, settings: dict):
        """Vía de respaldo: parámetros automatizables (valor real del control de Vital -> 0..1)."""
        from . import vital as V  # noqa: F401  (rangos documentados en synth/vital.py)
        params = self.plugin.parameters
        for clave, valor in settings.items():
            if not isinstance(valor, (int, float)) or clave not in params:
                continue
            p = params[clave]
            try:
                lo, hi = float(p.min_value), float(p.max_value)
                p.raw_value = float(np.clip((float(valor) - lo) / (hi - lo), 0, 1)) if hi > lo else 0.0
            except Exception:  # noqa: BLE001
                pass

    def render(self, notas: list, sr: int = 44100, cola: float = 1.0) -> np.ndarray:
        """notas: [(inicio_s, dur_s, midi, vel 0-1)] -> audio estéreo (2, n) float32."""
        msgs = []
        for s, d, m, *v in notas:
            vel = int(np.clip(round((v[0] if v else 0.8) * 127), 1, 127))
            msgs.append((bytes([0x90, int(m), vel]), float(s)))
            msgs.append((bytes([0x80, int(m), 0]), float(s + d)))
        fin = max((s + d for s, d, *_ in notas), default=1.0) + cola
        audio = self.plugin(msgs, duration=fin, sample_rate=sr, num_channels=2, reset=True)
        return np.asarray(audio, dtype=np.float32)


def diagnostico(destino: Path | None = None) -> dict:
    """Prueba completa: encontrar Vital, cargarlo, cargar dos presets distintos y comprobar que suenan distinto."""
    from . import texto, vital
    r = {"ruta": None, "ok": False, "pasos": []}
    try:
        v = Vital()
        r["ruta"] = str(v.ruta)
        r["pasos"].append(f"Vital cargado ({v.plugin.name}, {len(v.plugin.parameters)} parámetros)")
        pos = localizar_json(v.estado_base)
        r["pasos"].append(f"Estado: {len(v.estado_base)} bytes; JSON del preset {'encontrado' if pos else 'NO encontrado'}")
        audios = []
        for frase in ("Create a deep riddim bass", "Create an atmospheric pad"):
            data, _ = vital.exportar(texto.interpretar(frase)["parametros"], frase)
            via = v.cargar_preset(data)
            a = v.render([(0.0, 1.0, 48, 0.8)], 44100)
            audios.append(a)
            r["pasos"].append(f"«{frase}»: cargado por vía «{via}», pico {np.abs(a).max():.3f}")
        dif = float(np.mean(np.abs(audios[0][:, :44100] - audios[1][:, :44100])))
        r["pasos"].append(f"Diferencia media entre los dos presets: {dif:.4f}")
        r["ok"] = all(np.abs(a).max() > 1e-3 for a in audios) and dif > 1e-3
        r["via"] = v.via
        if destino:
            import soundfile as sf
            for k, a in enumerate(audios):
                sf.write(str(Path(destino) / f"vital_prueba_{k + 1}.wav"), a.T, 44100)
    except Exception as e:  # noqa: BLE001
        r["error"] = f"{e.__class__.__name__}: {e}"
    return r


if __name__ == "__main__":
    if "--diagnostico" in sys.argv:
        res = diagnostico(Path.cwd())
        print(json.dumps(res, ensure_ascii=False, indent=1))
        sys.exit(0 if res["ok"] else 1)
