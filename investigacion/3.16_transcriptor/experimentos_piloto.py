#!/usr/bin/env python3
"""
3.16 · Experimentos específicos sobre los clips piloto (etiquetas verificadas), para los tres sistemas.

Convierte cada clip en una «canción» de un solo stem (salida/stems/<cat>.wav a 22,05 kHz mono + verdad.json) para poder
usar linea_base.py e hibrido.py tal cual. Dos verdades:
  principal          solo la altura principal de cada nota
  principal+octavas  además las capas de octava (clase C) como notas reales

Grupos de experimento:
  acordes_5_6     clips «acordes» (contienen acordes de 5 y 6 notas) en presets/programas polifónicos
  capas_octava    presets de Vital con capa de octava (clase C) en cualquier escenario
  unison          presets de Vital con >= 5 voces de unison
  tres_octavas    clips «intervalo_amplio» (bajo + nota a 2–3 octavas)
  guitarras / voces / ataques_lentos (Vital con ataque >= 0,2 s y cuerdas/pads GM)

  python experimentos_piloto.py preparar --piloto /ruta/piloto_vital /ruta/piloto_fs --salida /ruta/exp_piloto
  (después: linea_base.py transcribir, hibrido.py rasgos/evaluar sobre /ruta/exp_piloto)
  python experimentos_piloto.py resumir --salida /ruta/exp_piloto --res res.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CAT_FAMILIA = {"Bass": "bass", "Bajo": "bass", "Lead": "other", "Pad": "other", "Keys": "piano", "Piano": "piano",
               "Teclados": "piano", "Guitarra": "guitar", "Voz": "vocals", "Cuerdas": "other", "Viento": "other", "Sinte": "other"}


def grupos_de(et):
    g = []
    capas = et.get("preset_capas", {}).get("capas", [])
    if et["escenario"] == "acordes" and et.get("preset_capas", {}).get("polifonia", 16) >= 5:
        g.append("acordes_5_6")
    if any(c.get("clase", "").startswith("C_") for c in capas):
        g.append("capas_octava")
    if any(c.get("unison_voces", 1) >= 5 for c in capas):
        g.append("unison")
    if et["escenario"] in ("intervalo_amplio", "intervalos_sucesivos"):
        g.append("tres_octavas")
    if et["familia"] == "Guitarra":
        g.append("guitarras")
    if et["familia"] == "Voz":
        g.append("voces")
    if et.get("preset_capas", {}).get("ataque_s", 0) >= 0.2 or et["preset"].startswith(("GM 48", "GM 49", "GM 89")):
        g.append("ataques_lentos")
    return g


def preparar(pilotos, salida: Path):
    import librosa
    import soundfile as sf
    indice = {}
    for b in pilotos:
        for f in sorted((b / "etiquetas").glob("*.json")):
            et = json.loads(f.read_text())
            if et.get("procesado", "limpio") != "limpio":
                continue
            cat = CAT_FAMILIA.get(et["familia"], "other")
            for verdad in ("principal", "principal+octavas"):
                d = salida / verdad / f"cancion_{et['clip']}"
                (d / "salida" / "stems").mkdir(parents=True, exist_ok=True)
                wav = d / "salida" / "stems" / f"{cat}.wav"
                if not wav.exists():
                    y, _ = librosa.load(str(b / "audio" / f"{et['clip']}.wav"), sr=22050, mono=True)
                    sf.write(str(wav), y, 22050)
                notas = []
                for n in et["notas"]:
                    notas.append([n["inicio"], n["fin"], n["altura_principal"]])
                    if verdad == "principal+octavas":
                        notas += [[n["inicio"], n["fin"], c["altura"]] for c in n["capas"]
                                  if c["clase"].startswith("C_") and c["altura"] != n["altura_principal"]]
                (d / "verdad.json").write_text(json.dumps({"verdad": {cat: notas}, "clip": et["clip"]}))
            indice[et["clip"]] = {"grupos": grupos_de(et), "familia": et["familia"], "preset": et["preset"], "escenario": et["escenario"]}
    (salida / "indice.json").write_text(json.dumps(indice, ensure_ascii=False, indent=1))
    print(len(indice), "clips")


def resumir(salida: Path, res_json: Path):
    indice = json.loads((salida / "indice.json").read_text())
    res = json.loads(res_json.read_text())
    tabla = {}
    for k, r in res.items():
        verdad, cancion = k.split("/")
        clip = cancion[len("cancion_"):]
        for g in indice[clip]["grupos"] + ["TODOS"]:
            for sis, m in r.items():
                if "f1" not in m:
                    continue
                t = tabla.setdefault((verdad, g, sis), {"tp": 0, "ref": 0, "est": 0, "octava": 0, "dup": 0, "clips": 0})
                tp = m["n_ref"] - m["faltantes"]
                t["tp"] += tp; t["ref"] += m["n_ref"]; t["est"] += tp + m["falsas"]; t["octava"] += m["errores_octava"]
                t["dup"] += m["duplicados"]; t["clips"] += 1
    out = {}
    for (verdad, g, sis), t in sorted(tabla.items()):
        p = t["tp"] / max(1, t["est"]); r = t["tp"] / max(1, t["ref"])
        out.setdefault(verdad, {}).setdefault(g, {})[sis] = {"precision": round(p, 3), "recall": round(r, 3),
                                                            "f1": round(2 * p * r / max(1e-9, p + r), 3), "omitidas": t["ref"] - t["tp"],
                                                            "falsas": t["est"] - t["tp"], "errores_octava": t["octava"],
                                                            "duplicados": t["dup"], "clips": t["clips"]}
    (salida / "resumen.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for verdad, gs in out.items():
        print(f"== verdad: {verdad}")
        for g, ss in gs.items():
            print(f"  {g:14s} " + " · ".join(f"{s} R {v['recall']:.2f} P {v['precision']:.2f}" for s, v in ss.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden"); ap.add_argument("--piloto", nargs="*", type=Path, default=[])
    ap.add_argument("--salida", type=Path, required=True); ap.add_argument("--res", type=Path)
    a = ap.parse_args()
    if a.orden == "preparar":
        preparar(a.piloto, a.salida)
    else:
        resumir(a.salida, a.res)


if __name__ == "__main__":
    main()
