"""
musica/revision.py - Revisión automática con audio (bucle con límite de iteraciones):

  1. generar el MIDI (o partir de uno dado)
  2. renderizarlo con instrumentos (sintetizador interno o Vital)
  3. analizar el AUDIO resultante: tonalidad y tempo que se oyen, claridad de las notas de cada pista (se
     transcribe el audio de la pista y se compara con su MIDI), saturación, graves empastados
  4. comparar con lo pedido + la evaluación simbólica (musica/evaluador.py)
  5. identificar problemas
  6. corregir (correcciones simbólicas del evaluador + ajustes de arreglo: octava del bajo, registro de los acordes,
     velocity)
  7. volver a evaluar. Se para al llegar a max_iter o cuando una corrección no mejora la puntuación.
"""
from __future__ import annotations

import copy

import numpy as np

from . import evaluador as V
from . import instrumentos as I
from . import teoria as T


def analizar_audio(pz, audio: np.ndarray, sr: int, pet=None, claridad: bool = True, audios_pista: list | None = None) -> dict:
    import librosa
    y = audio.mean(0)
    res = {}
    # tonalidad que se oye (cromagrama del audio + perfiles de Krumhansl)
    croma = librosa.feature.chroma_cqt(y=librosa.resample(y, orig_sr=sr, target_sr=22050), sr=22050).sum(1)
    ton = T.tonalidad(croma)
    res["tonalidad_oida"] = ton["nombre"]
    if pet is not None:
        # en fragmentos cortos varias tonalidades encajan casi igual (p. ej. Sol mayor con Bm muy presente puede
        # salir "Si menor"): vale si la pedida explica el audio casi tan bien como la mejor (correlación −0,08)
        pedida_modo = T.MODO_BASE[pet.escala]
        ref = T.PERFIL_MAYOR if pedida_modo == "mayor" else T.PERFIL_MENOR
        r_pedida = float(np.corrcoef(croma, np.roll(ref, pet.tonica))[0, 1])
        res["correlacion_pedida"] = round(r_pedida, 3)
        res["correlacion_mejor"] = ton["confianza"]
        res["tonalidad_ok"] = bool(r_pedida >= ton["confianza"] - 0.08)
    # tempo que se oye (se admite el doble / la mitad)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=librosa.resample(y, orig_sr=sr, target_sr=22050), sr=22050)[0])[0])
    res["tempo_oido"] = round(tempo, 1)
    if pet is not None:
        cand = [tempo, tempo * 2, tempo / 2, tempo * 1.5, tempo / 1.5]
        res["tempo_ok"] = bool(min(abs(c - pet.bpm) / pet.bpm for c in cand) < 0.04)
    # saturación
    res["pico"] = round(float(np.abs(audio).max()), 3)
    # claridad de cada pista con notas
    if claridad and audios_pista:
        res["claridad"] = {}
        for p, a in zip(pz.pistas, audios_pista):
            # sub y 808: fundamentales por debajo de lo que el transcriptor reconoce bien (no se mide)
            if not p.bateria and p.notas and p.rol not in ("sub", "808"):
                res["claridad"][p.nombre] = I.claridad(p, a, sr)
    # graves empastados: dos pistas graves sonando a la vez en la misma octava
    graves = [p for p in pz.pistas if p.rol in ("bajo", "sub", "808")]
    choques_graves = 0
    for i in range(len(graves)):
        for j in range(i + 1, len(graves)):
            for n in graves[i].notas:
                for m in graves[j].notas:
                    if m[0] < n[1] and m[1] > n[0] and abs(m[2] - n[2]) < 12 and m[2] != n[2]:
                        choques_graves += 1
    acordes_bajos = sum(1 for p in pz.pistas if p.rol in ("acordes", "pad") for n in p.notas if n[2] < 50)
    res["graves_empastados"] = choques_graves
    res["acordes_demasiado_graves"] = acordes_bajos
    return res


def problemas_audio(a: dict) -> list:
    out = []
    if a.get("tonalidad_ok") is False:
        out.append({"tipo": "tonalidad_audio", "detalle": f"se oye {a['tonalidad_oida']}"})
    if a.get("tempo_ok") is False:
        out.append({"tipo": "tempo_audio", "detalle": f"se oyen {a['tempo_oido']} BPM"})
    for nombre, c in (a.get("claridad") or {}).items():
        if c and c["f1"] < 0.35:
            out.append({"tipo": "notas_poco_claras", "pista": nombre,
                        "detalle": f"del audio solo se reconocen bien el {100 * c['f1']:.0f} % de las notas"})
    if a.get("graves_empastados", 0) > 4:
        out.append({"tipo": "graves_empastados", "detalle": f"{a['graves_empastados']} solapes entre bajos"})
    if a.get("acordes_demasiado_graves", 0) > 8:
        out.append({"tipo": "acordes_graves", "detalle": "acordes por debajo de D3: suenan turbios"})
    return out


def corregir_audio(pz, problemas: list) -> list:
    cambios = []
    tipos = {p["tipo"] for p in problemas}
    if "graves_empastados" in tipos:
        graves = [p for p in pz.pistas if p.rol in ("sub", "808")]
        if graves and any(p.rol == "bajo" for p in pz.pistas):
            for p in pz.pistas:
                if p.rol == "bajo":
                    p.notas = [[s, e, h + 12, v] for s, e, h, v in p.notas]
                    cambios.append(f"{p.nombre}: subido una octava para dejar sitio al {graves[0].nombre}")
    if "acordes_graves" in tipos:
        for p in pz.pistas:
            if p.rol in ("acordes", "pad"):
                p.notas = [[s, e, h + 12 if h < 50 else h, v] for s, e, h, v in p.notas]
                cambios.append(f"{p.nombre}: notas graves subidas una octava (menos turbio)")
    for pr in problemas:
        if pr["tipo"] == "notas_poco_claras":
            for p in pz.pistas:
                if p.nombre == pr.get("pista"):
                    # notas muy cortas o muy flojas no se oyen: alarga las mínimas y sube la velocity floja
                    sp = 60 / pz.tempo
                    p.notas = [[s, max(e, s + sp * 0.2), h, max(v, 55)] for s, e, h, v in p.notas]
                    cambios.append(f"{p.nombre}: notas muy cortas o flojas reforzadas para que se oigan")
    return cambios


def revisar(pz, pet=None, max_iter: int = 3, presets: dict | None = None, sr: int = 32000, claridad: bool = True,
            progreso=None) -> tuple:
    """Bucle de revisión. Devuelve (pieza final, historial, audio final)."""
    actual = copy.deepcopy(pz)
    escala = pet.escala if pet else None
    comp = pet.complejidad if pet else None
    historial = []
    mejor = None
    for it in range(max_iter + 1):
        if progreso:
            progreso(it / (max_iter + 1), f"Revisión {it + 1}: renderizando y escuchando…")
        fin = max((n[1] for _, n in actual.notas(True)), default=1.0)
        audios = [I.render_pista(p, sr, (presets or {}).get(p.nombre) if isinstance((presets or {}).get(p.nombre), str) else None,
                                 None, fin)[0] for p in actual.pistas]
        mezcla, _ = I.render_pieza(actual, sr, presets)
        aud = analizar_audio(actual, mezcla, sr, pet, claridad, audios)
        ev = V.evaluar(actual, escala, comp)
        pa = problemas_audio(aud)
        punt = ev["puntuacion"] - 4 * len(pa)
        historial.append({"iteracion": it, "puntuacion_musical": ev["puntuacion"], "puntuacion": round(punt, 1),
                          "audio": aud, "problemas_audio": pa, "problemas": ev["problemas"][:15],
                          "criterios": {k: round(v["puntuacion"], 3) for k, v in ev["criterios"].items()}})
        if mejor is None or punt > mejor[0] + 0.05:
            mejor = (punt, copy.deepcopy(actual), mezcla)
        elif it > 0:
            historial[-1]["descartada"] = True
            break
        if it == max_iter or (not pa and not ev["problemas"]):
            break
        # corregir: primero el arreglo según lo que se oye, después lo simbólico
        cambios = corregir_audio(actual, pa)
        actual, h = V.corregir(actual, escala, max_iter=1, complejidad=comp)
        cambios += [c for x in h[1:] if not x.get("descartada") for c in x["cambios"]]
        historial[-1]["cambios"] = cambios
        if not cambios:
            break
    return mejor[1], historial, mejor[2]
