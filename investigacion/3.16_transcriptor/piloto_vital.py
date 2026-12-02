#!/usr/bin/env python3
"""
3.16 · Banco PILOTO con Vital (experimental, fuera de producción).

Renderiza escenarios musicales (acordes de 2 a 6 notas, notas débiles, intervalos amplios, octavas en la partitura,
ataques escalonados, melodía, densidad) con presets REALES de Vital y guarda, por clip:

  audio/<clip>.wav          render limpio de Vital (44,1 kHz, estéreo, 24 bits)
  midi/<clip>.mid           la partitura exacta
  etiquetas/<clip>.json     una entrada por nota con: nota MIDI, inicio, fin, velocity, preset, familia y CAPAS,
                            sacadas de la configuración real del preset (osciladores activos, transposición, afinación,
                            unison, nivel, seguimiento de teclado) y nunca del espectrograma.

Clases de cada componente que suena (punto 7 del encargo):
  A nota musical      la altura principal de la nota: la capa activa más grave con nivel >= 30 % del máximo
  C capa de octava    otra capa activa a ±12/±24 de la principal (nota real, misma identidad que la nota)
  C' capa de intervalo  otra capa a un intervalo que no es de octava (p. ej. una quinta)
  D unison/detune     otra capa a la MISMA altura (o voces de unison): no es una altura nueva
  E no tonal          sample sin seguimiento de teclado (ruido/textura), o capas con modulación de altura
  B armónico          no se etiqueta por frecuencia: es todo lo que suena y no está en la lista de capas

  python piloto_vital.py --vital /ruta/vital --presets /ruta/vital_sounds --salida /ruta/piloto [--clips-por-preset 8]
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

ESCENARIOS = ("acordes", "nota_debil", "intervalo_amplio", "octava_en_partitura", "ataques_escalonados",
              "melodia", "densidad", "registros")
# Presets monofónicos (polyphony = 1): un acorde MIDI no suena como acorde, así que solo reciben escenarios de una voz
ESCENARIOS_MONO = ("melodia", "registros", "intervalos_sucesivos", "dinamica_mono")


def capas_del_preset(settings: dict) -> dict:
    """Capas que suenan para una nota, sacadas de los parámetros reales del preset."""
    capas = []
    for i in (1, 2, 3):
        if settings.get(f"osc_{i}_on", 0) <= 0.5 or settings.get(f"osc_{i}_level", 0) <= 0.01:
            continue
        capas.append({"fuente": f"osc_{i}", "transposicion": float(settings.get(f"osc_{i}_transpose", 0)),
                      "afinacion_cents": round(float(settings.get(f"osc_{i}_tune", 0)) * 100, 1),
                      "nivel": round(float(settings.get(f"osc_{i}_level", 0)), 3),
                      "unison_voces": int(settings.get(f"osc_{i}_unison_voices", 1)),
                      "unison_detune": round(float(settings.get(f"osc_{i}_unison_detune", 0)), 3),
                      "sigue_teclado": bool(settings.get(f"osc_{i}_midi_track", 1) > 0.5)})
    if settings.get("sample_on", 0) > 0.5 and settings.get("sample_level", 0) > 0.01:
        capas.append({"fuente": "sample", "transposicion": float(settings.get("sample_transpose", 0)),
                      "afinacion_cents": round(float(settings.get("sample_tune", 0)) * 100, 1),
                      "nivel": round(float(settings.get("sample_level", 0)), 3), "unison_voces": 1, "unison_detune": 0.0,
                      "sigue_teclado": bool(settings.get("sample_keytrack", 1) > 0.5)})
    mods = [m for m in settings.get("modulations", []) if m.get("source")]
    destinos_altura = sorted({m["destination"] for m in mods if "transpose" in m["destination"] or "tune" in m["destination"]})
    tonales = [c for c in capas if c["sigue_teclado"]]
    if not tonales:
        return {"capas": capas, "principal": None, "modulaciones": [m["destination"] for m in mods], "altura_modulada": destinos_altura}
    tope = max(c["nivel"] for c in tonales)
    principal = min((c for c in tonales if c["nivel"] >= 0.3 * tope), key=lambda c: c["transposicion"])
    for c in capas:
        if not c["sigue_teclado"] or any(c["fuente"] in d for d in destinos_altura):
            c["clase"] = "E_no_tonal_o_altura_modulada"
        elif c is principal:
            c["clase"] = "A_principal"
        else:
            d = c["transposicion"] - principal["transposicion"]
            c["intervalo_con_principal"] = d
            c["clase"] = ("D_unison_misma_altura" if d == 0 else
                          "C_capa_de_octava" if d % 12 == 0 else "C2_capa_de_intervalo")
    vt = float(settings.get("voice_transpose", 0))
    porta = float(settings.get("portamento_time", -10))
    return {"capas": capas, "principal": principal["fuente"], "transposicion_principal": principal["transposicion"],
            "voice_transpose": vt, "polifonia": int(settings.get("polyphony", 8)),
            "prioridad_voz": int(settings.get("voice_priority", 4)), "legato": bool(settings.get("legato", 0) > 0.5),
            "portamento_s": round(2 ** porta, 4) if porta > -10 else 0.0,
            "modulaciones": [m["destination"] for m in mods], "altura_modulada": destinos_altura,
            "ataque_s": round(float(settings.get("env_1_attack", 0)) ** 4, 4),
            "release_s": round(float(settings.get("env_1_release", 0)) ** 4, 4),
            "sustain": round(float(settings.get("env_1_sustain", 1)), 3)}


def escenario(nombre: str, rng: np.random.Generator, centro: int) -> list[tuple]:
    """Notas (inicio, fin, nota, velocity) de un clip de ~8 s. `centro` = registro donde suena bien el preset."""
    n = []
    def acorde(t, d, raiz, intervalos, vel=(70, 110)):
        for x in intervalos:
            n.append((t, t + d, raiz + x, int(rng.integers(*vel))))
    formas = {2: [(0, 7), (0, 4), (0, 3)], 3: [(0, 4, 7), (0, 3, 7), (0, 7, 16)], 4: [(0, 4, 7, 11), (0, 3, 7, 10)],
              5: [(0, 4, 7, 11, 14), (0, 3, 7, 10, 14)], 6: [(0, 4, 7, 11, 14, 21), (0, 7, 10, 15, 19, 24)]}
    if nombre == "acordes":
        for k, t in zip((2, 3, 4, 5, 6), (0.3, 1.8, 3.3, 4.8, 6.3)):
            f = formas[k][rng.integers(len(formas[k]))]
            acorde(t, 1.2, centro - 6 + int(rng.integers(-3, 4)), f)
    elif nombre == "nota_debil":
        for t in (0.3, 2.3, 4.3, 6.3):
            raiz = centro - 6 + int(rng.integers(-3, 4)); debil = int(rng.integers(0, 3))
            for j, x in enumerate((0, 4, 7)):
                n.append((t, t + 1.5, raiz + x, int(rng.integers(20, 40)) if j == debil else int(rng.integers(100, 120))))
    elif nombre == "intervalo_amplio":
        for t in (0.3, 2.3, 4.3, 6.3):
            g = centro - 18 + int(rng.integers(-2, 3)); n.append((t, t + 1.5, g, 100))
            n.append((t, t + 1.5, g + int(rng.choice([24, 28, 31, 36])), 100))
    elif nombre == "octava_en_partitura":     # la octava está EN LA PARTITURA (dos notas MIDI): ambas son notas reales
        for t in (0.3, 2.3, 4.3, 6.3):
            r = centro - 6 + int(rng.integers(-3, 4)); n.append((t, t + 1.5, r, 100)); n.append((t, t + 1.5, r + 12, int(rng.integers(50, 110))))
    elif nombre == "ataques_escalonados":
        for t0 in (0.3, 4.3):
            r = centro - 6 + int(rng.integers(-3, 4))
            for j, x in enumerate((0, 7, 4, 11)):
                n.append((t0 + 0.6 * j, t0 + 3.5, r + x, 90))
    elif nombre == "melodia":
        t = 0.3
        escala = [0, 2, 4, 5, 7, 9, 11, 12]
        while t < 7.5:
            d = float(rng.choice([0.15, 0.25, 0.5, 0.75])); leg = float(rng.choice([0.5, 0.9, 1.0]))
            n.append((t, t + d * leg, centro + int(rng.choice(escala)) - 5, int(rng.integers(60, 120)))); t += d
    elif nombre == "densidad":
        r = centro - 6
        acorde(0.3, 7.0, r - 12, (0, 7, 16), vel=(60, 80))
        t = 0.3
        while t < 7.3:
            n.append((t, t + 0.12, r + int(rng.choice([12, 16, 19, 24])), int(rng.integers(70, 110)))); t += 0.125
    elif nombre == "intervalos_sucesivos":     # saltos amplios, de uno en uno (para presets de una voz)
        t = 0.3
        while t < 7.3:
            g = centro - 12 + int(rng.integers(-3, 4))
            n.append((t, t + 0.4, g, 100)); n.append((t + 0.5, t + 0.9, g + int(rng.choice([12, 19, 24])), 100)); t += 1.0
    elif nombre == "dinamica_mono":            # notas fuertes y muy débiles alternadas
        t = 0.3
        while t < 7.4:
            n.append((t, t + 0.35, centro + int(rng.integers(-5, 6)), int(rng.choice([25, 35, 110, 120])))); t += 0.45
    elif nombre == "registros":
        for j, t in enumerate(np.arange(0.3, 7.5, 0.9)):
            n.append((float(t), float(t) + 0.7, int(np.clip(centro - 24 + 6 * j + int(rng.integers(-2, 3)), 24, 100)), 100))
    return [(round(a, 4), round(b, 4), int(p), int(v)) for a, b, p, v in n]


def limitar_polifonia(notas, voces: int):
    """Nunca más notas a la vez que voces tiene el preset: una nota que no cabe no se escribe en la partitura
    (así la partitura describe exactamente lo que suena; no hay robo de voces que etiquetar)."""
    out = []
    for s, e, p, v in sorted(notas):
        activas = [x for x in out if x[0] <= s < x[1]]
        if len(activas) < voces and not any(x[2] == p for x in activas):
            out.append((s, e, p, v))
    return out


def escribir_midi(notas, ruta: Path, programa=81):
    import pretty_midi
    pm = pretty_midi.PrettyMIDI(); ins = pretty_midi.Instrument(program=programa)
    for s, e, p, v in notas:
        ins.notes.append(pretty_midi.Note(velocity=v, pitch=p, start=s, end=e))
    pm.instruments.append(ins); pm.write(str(ruta))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vital", required=True); ap.add_argument("--presets", required=True, type=Path)
    ap.add_argument("--salida", required=True, type=Path); ap.add_argument("--clips-por-preset", type=int, default=8)
    ap.add_argument("--presets-max", type=int, default=0); ap.add_argument("--semilla", type=int, default=316)
    a = ap.parse_args()
    for sub in ("audio", "midi", "etiquetas", "eventos"):
        (a.salida / sub).mkdir(parents=True, exist_ok=True)
    presets = sorted(a.presets.rglob("*.vital"))
    if a.presets_max:
        presets = presets[:a.presets_max]
    rng = np.random.default_rng(a.semilla)
    procedencia = {"fuente": "github.com/alanjyu/vital_sounds", "licencia": "CC BY-SA 4.0", "renderizador":
                   "Vital (github.com/mtytel/vital 636ca0e) sin interfaz + parche render-events", "semilla": a.semilla}
    indice = []
    for ip, pr in enumerate(presets):
        datos = json.loads(pr.read_text()); familia = pr.parent.name
        info = capas_del_preset(datos["settings"])
        if info["principal"] is None:
            continue
        # registro de la nota MIDI para que la altura principal caiga en una zona musical de su familia
        centro_sonoro = {"Bass": 40, "Pad": 60, "Lead": 67, "Keys": 60}.get(familia, 60)
        centro = int(centro_sonoro - info["transposicion_principal"] - info["voice_transpose"])
        for k in range(a.clips_por_preset):
            lista = ESCENARIOS_MONO if info["polifonia"] <= 1 else ESCENARIOS
            esc = lista[(k + 4 * ip) % len(lista)]   # cada preset rota escenarios
            notas = limitar_polifonia(escenario(esc, rng, centro), max(1, info["polifonia"]))
            nombre = f"{familia}_{pr.stem}_{esc}".replace(" ", "_").replace("'", "")
            ev = a.salida / "eventos" / f"{nombre}.txt"
            ev.write_text("".join(f"{s} 1 {p} {v}\n{e} 0 {p} 0\n" for s, e, p, v in notas))
            wav = a.salida / "audio" / f"{nombre}.wav"
            r = subprocess.run([a.vital, "--render-events", str(pr), str(ev), str(wav), "44100", "9.5"], capture_output=True, text=True)
            if r.returncode:
                print("ERROR", nombre, r.stderr.strip()); continue
            escribir_midi(notas, a.salida / "midi" / f"{nombre}.mid")
            etiquetas = {"clip": nombre, "escenario": esc, "preset": pr.name, "familia": familia, "procedencia": procedencia,
                         "preset_capas": info,
                         "notas": [{"nota_midi": p, "inicio": s, "fin": e, "velocity": v,
                                    "altura_principal": p + int(round(info["transposicion_principal"] + info["voice_transpose"])),
                                    "posible_glide_desde": (notas[j - 1][2] + int(round(info["transposicion_principal"] + info["voice_transpose"]))
                                                            if info["portamento_s"] > 0 and info["polifonia"] <= 1 and j > 0 else None),
                                    "capas": [{"altura": p + int(round(c["transposicion"] + info["voice_transpose"])), "clase": c["clase"], "fuente": c["fuente"],
                                               "nivel": c["nivel"], "unison_voces": c["unison_voces"]} for c in info["capas"]]}
                                   for j, (s, e, p, v) in enumerate(notas)],
                         "procesado": "limpio"}
            (a.salida / "etiquetas" / f"{nombre}.json").write_text(json.dumps(etiquetas, ensure_ascii=False, indent=1))
            indice.append({"clip": nombre, "preset": pr.name, "familia": familia, "escenario": esc})
            print(nombre, len(notas), "notas", flush=True)
    (a.salida / "indice.json").write_text(json.dumps({"procedencia": procedencia, "clips": indice}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
