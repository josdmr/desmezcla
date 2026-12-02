#!/usr/bin/env python3
"""
3.16 · Experimentos específicos sobre los clips piloto (etiquetas verificadas), para los tres sistemas.

Cada clip se convierte en una «canción» de un solo stem (salida/stems/<cat>.wav, 22,05 kHz mono, más verdad.json) para
usar linea_base.py e hibrido.py tal cual.

Identificador único: <banco>__<clip>, donde <banco> lo da el usuario («vital», «fluidsynth»). Dos bancos con un clip del
mismo nombre nunca comparten carpeta, audio ni entrada del índice. Cada carpeta guarda en origen.json la ruta y el
MD5 del audio fuente; si una carpeta ya existe con otro origen, se detiene con error en lugar de reutilizarla.

Dos verdades (dos representaciones del MISMO audio, nunca repartidas entre particiones distintas):
  principal          solo la altura principal de cada nota
  principal+octavas  además las capas de octava (clase C) que se OYEN en el audio (pico en su tecla y presencia
                     >= máximo - 50 dB), sin duplicados (misma altura y mismos tiempos = una sola nota)

Grupos, todos calculados desde la partitura o el audio y no desde el nombre del escenario:
  acordes_3_4 / acordes_5 / acordes_6 / acordes_5_6   máximo de alturas DISTINTAS sonando a la vez en la verdad principal
  intervalo_amplio_simultaneo   dos alturas a >= 24 semitonos sonando a la vez
  intervalo_amplio_sucesivo     dos notas consecutivas que suenan solas (sin solaparse con nada) a >= 19 semitonos
  capas_octava                  alguna capa de octava audible incluida en la verdad principal+octavas
  unison                        preset de Vital con >= 5 voces de unison en una capa (configuración del preset)
  ataques_lentos_medidos        mediana del tiempo de subida 10 %->90 % de la envolvente, medido en notas aisladas, >= 0,15 s
  instrumentos_gm_cuerdas_pads  programas GM 48, 49 y 89 (solo agrupa por programa; no implica ataque lento)
  guitarras / voces             por familia

  python experimentos_piloto.py preparar --piloto vital=/ruta/piloto_vital fluidsynth=/ruta/piloto_fs --salida /ruta/exp
  python experimentos_piloto.py resumir --salida /ruta/exp --res resultados_hibrido.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

CAT_FAMILIA = {"Bass": "bass", "Bajo": "bass", "Lead": "other", "Pad": "other", "Keys": "piano", "Piano": "piano",
               "Teclados": "piano", "Guitarra": "guitar", "Voz": "vocals", "Cuerdas": "other", "Viento": "other", "Sinte": "other"}
CAMPOS_ETIQUETA = ("clip", "escenario", "familia", "preset", "notas")
VERDADES = ("principal", "principal+octavas")


def leer_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def escribir_json(p: Path, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- medidas desde la partitura
def max_simultaneas(notas) -> int:
    """Máximo de alturas DISTINTAS sonando a la vez (en cada inicio + 10 ms)."""
    mejor = 0
    for s, _, _ in notas:
        t = s + 0.01
        mejor = max(mejor, len({p for a, b, p in notas if a <= t < b}))
    return mejor


def intervalo_simultaneo_max(notas) -> int:
    m = 0
    for s, _, _ in notas:
        t = s + 0.01
        ps = [p for a, b, p in notas if a <= t < b]
        if len(ps) >= 2:
            m = max(m, max(ps) - min(ps))
    return m


def intervalo_sucesivo_max(notas) -> int:
    """Mayor salto entre dos notas CONSECUTIVAS que suenan SOLAS (ninguna se solapa con otra nota). Así un pasaje de
    pares simultáneos (grave + aguda) no cuenta como salto sucesivo."""
    orden = sorted(notas)
    solas = [(s, e, p) for i, (s, e, p) in enumerate(orden)
             if not any(a < e and b > s for j, (a, b, q) in enumerate(orden) if j != i)]
    m = 0
    for (s, e, p), (s2, e2, p2) in zip(solas, solas[1:]):
        # consecutivas de verdad: no hay otra nota (sola o no) que empiece entre las dos
        if not any(e <= a < s2 for a, b, q in orden):
            m = max(m, abs(p2 - p))
    return m


def sin_duplicados(notas):
    vistas, out = set(), []
    for s, e, p in notas:
        k = (round(s, 4), round(e, 4), int(p))
        if k not in vistas:
            vistas.add(k); out.append([s, e, int(p)])
    return out


# ----------------------------------------------------------------------------- medidas desde el audio
def _cqt_db(y):
    import librosa
    C = np.abs(librosa.cqt(y, sr=22050, hop_length=256, fmin=librosa.midi_to_hz(21), n_bins=88, bins_per_octave=12))
    return 20 * np.log10(C + 1e-7)


def capa_audible(db, tope, s, e, altura, otras_alturas) -> bool:
    """Una capa de octava cuenta como nota si en su tecla hay presencia (>= tope - 50 dB) y es un pico frente a las teclas
    vecinas que no son otras notas que suenan a la vez."""
    k = altura - 21
    if not 0 <= k < 88:
        return False
    fps = 22050 / 256
    a = int((s + 0.05) * fps); z = max(a + 3, int(min(e, s + 0.45) * fps)); z = min(z, db.shape[1])
    if z <= a:
        return False
    nivel = float(db[k, a:z].mean())
    vec = [float(db[j, a:z].mean()) for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < 88 and (j + 21) not in otras_alturas]
    return nivel >= tope - 50 and (not vec or nivel > max(vec))


def ataque_medido(y, notas, sr=22050) -> float | None:
    """Mediana del tiempo de subida 10 %->90 % de la envolvente en notas AISLADAS (nada suena en los 150 ms previos ni
    empieza otra nota en los 300 ms siguientes)."""
    env = np.abs(y)
    win = int(0.005 * sr)
    env = np.convolve(env, np.ones(win) / win, mode="same")
    tiempos = []
    for s, e, p in notas:
        if any(b > s - 0.15 and a < s for a, b, q in notas) or any(s < a < s + 0.3 for a, b, q in notas):
            continue
        i0, i1 = int(s * sr), int(min(e + 0.05, s + 1.2) * sr)
        seg = env[i0:i1]
        if seg.size < 10 or seg.max() <= 1e-6:
            continue
        pico = seg.max()
        t10 = np.argmax(seg >= 0.1 * pico); t90 = np.argmax(seg >= 0.9 * pico)
        tiempos.append((t90 - t10) / sr)
    return float(np.median(tiempos)) if tiempos else None


# ----------------------------------------------------------------------------- preparar
def validar_etiqueta(et: dict, origen: Path):
    falta = [c for c in CAMPOS_ETIQUETA if c not in et]
    if falta:
        raise ValueError(f"{origen}: faltan campos {falta}")
    for n in et["notas"]:
        for c in ("inicio", "fin", "altura_principal", "capas"):
            if c not in n:
                raise ValueError(f"{origen}: una nota no tiene «{c}»")


def preparar(pilotos: dict, salida: Path):
    import librosa
    import soundfile as sf
    salida.mkdir(parents=True, exist_ok=True)
    indice, problemas = {}, []
    for banco, ruta in pilotos.items():
        for f in sorted((ruta / "etiquetas").glob("*.json")):
            et = leer_json(f)
            validar_etiqueta(et, f)
            if et.get("procesado", "limpio") != "limpio":
                continue
            audio = ruta / "audio" / f"{et['clip']}.wav"
            if not audio.exists():
                problemas.append(f"sin audio: {audio}"); continue
            uid = f"{banco}__{et['clip']}"
            if uid in indice:
                raise ValueError(f"identificador repetido: {uid}")
            origen = {"banco": banco, "etiquetas": str(f), "audio": str(audio), "md5_audio": md5(audio)}
            cat = CAT_FAMILIA.get(et["familia"], "other")
            y, _ = librosa.load(str(audio), sr=22050, mono=True)
            db = _cqt_db(y); tope = float(db.max())
            principal = sin_duplicados([[n["inicio"], n["fin"], n["altura_principal"]] for n in et["notas"]])
            capas, capas_no_oidas = [], 0
            for n in et["notas"]:
                otras = {p for a, b, p in principal if a < n["fin"] and b > n["inicio"]}
                for c in n["capas"]:
                    if c["clase"].startswith("C_") and c["altura"] != n["altura_principal"]:
                        if capa_audible(db, tope, n["inicio"], n["fin"], c["altura"], otras - {c["altura"]}):
                            capas.append([n["inicio"], n["fin"], c["altura"]])
                        else:
                            capas_no_oidas += 1
            con_octavas = sin_duplicados(principal + capas)
            for verdad, notas in (("principal", principal), ("principal+octavas", con_octavas)):
                d = salida / verdad / f"cancion_{uid}"
                st = d / "salida" / "stems"; st.mkdir(parents=True, exist_ok=True)
                previo = d / "origen.json"
                if previo.exists() and leer_json(previo)["md5_audio"] != origen["md5_audio"]:
                    raise ValueError(f"{d} ya existe con otro audio de origen: no se reutiliza")
                for viejo in st.glob("*.wav"):
                    if viejo.stem != cat:
                        raise ValueError(f"{d} tiene un stem de otra categoría ({viejo.name})")
                sf.write(str(st / f"{cat}.wav"), y, 22050)
                escribir_json(d / "verdad.json", {"verdad": {cat: notas}, "uid": uid})
                escribir_json(previo, origen)
            ms = max_simultaneas(principal)
            grupos = []
            if 3 <= ms <= 4: grupos.append("acordes_3_4")
            if ms == 5: grupos.append("acordes_5")
            if ms >= 6: grupos.append("acordes_6")
            if ms >= 5: grupos.append("acordes_5_6")
            if intervalo_simultaneo_max(principal) >= 24: grupos.append("intervalo_amplio_simultaneo")
            if intervalo_sucesivo_max(principal) >= 19: grupos.append("intervalo_amplio_sucesivo")
            if capas: grupos.append("capas_octava")
            if any(c.get("unison_voces", 1) >= 5 for c in et.get("preset_capas", {}).get("capas", [])): grupos.append("unison")
            att = ataque_medido(y, principal)
            if att is not None and att >= 0.15: grupos.append("ataques_lentos_medidos")
            if et["preset"].startswith(("GM 48 ", "GM 49 ", "GM 89 ")): grupos.append("instrumentos_gm_cuerdas_pads")
            if et["familia"] == "Guitarra": grupos.append("guitarras")
            if et["familia"] == "Voz": grupos.append("voces")
            indice[uid] = {"banco": banco, "clip": et["clip"], "categoria": cat, "grupos": grupos, "familia": et["familia"],
                           "preset": et["preset"], "escenario": et["escenario"], "max_alturas_simultaneas": ms,
                           "intervalo_simultaneo_max": intervalo_simultaneo_max(principal),
                           "intervalo_sucesivo_max": intervalo_sucesivo_max(principal), "ataque_medido_s": att,
                           "capas_octava_incluidas": len(capas), "capas_octava_no_audibles": capas_no_oidas,
                           "notas_principal": len(principal), "notas_con_octavas": len(con_octavas)}
    escribir_json(salida / "indice.json", {"clips": indice, "problemas": problemas})
    return indice, problemas


# ----------------------------------------------------------------------------- resumir
def resumir(salida: Path, res_json: Path):
    indice = leer_json(salida / "indice.json")["clips"]
    res = leer_json(res_json)
    acum, por_clip, incoherentes = {}, {}, []
    for k, r in res.items():
        verdad, cancion = k.split("/", 1)
        if verdad not in VERDADES or not cancion.startswith("cancion_"):
            continue
        uid = cancion[len("cancion_"):]
        if uid not in indice:
            raise ValueError(f"{k}: no está en el índice")
        for sis, m in r.items():
            if not isinstance(m, dict) or "tp" not in m:
                continue
            if m["tp"] + m["fn"] != m["n_ref"] or m["tp"] + m["fp"] != m["n_est"]:
                incoherentes.append((k, sis)); continue
            for g in indice[uid]["grupos"] + ["TODOS"]:
                t = acum.setdefault((verdad, g, sis), {"tp": 0, "fp": 0, "fn": 0, "octava": 0, "dup": 0, "f1_clips": []})
                t["tp"] += m["tp"]; t["fp"] += m["fp"]; t["fn"] += m["fn"]
                t["octava"] += m["errores_octava"]; t["dup"] += m["duplicados"]; t["f1_clips"].append(m["f1"])
    if incoherentes:
        raise ValueError(f"TP/FP/FN incoherentes en {len(incoherentes)} resultados, p. ej. {incoherentes[:3]}")
    out = {}
    for (verdad, g, sis), t in sorted(acum.items()):
        p = t["tp"] / max(1, t["tp"] + t["fp"]); r = t["tp"] / max(1, t["tp"] + t["fn"])
        out.setdefault(verdad, {}).setdefault(g, {})[sis] = {
            "micro_precision": round(p, 3), "micro_recall": round(r, 3), "micro_f1": round(2 * p * r / max(1e-9, p + r), 3),
            "macro_f1": round(float(np.mean(t["f1_clips"])), 3), "tp": t["tp"], "fp": t["fp"], "fn": t["fn"],
            "errores_octava": t["octava"], "duplicados": t["dup"], "clips": len(t["f1_clips"])}
    escribir_json(salida / "resumen.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=("preparar", "resumir"))
    ap.add_argument("--piloto", nargs="*", default=[], help="banco=ruta, p. ej. vital=/ruta/piloto_vital")
    ap.add_argument("--salida", type=Path, required=True); ap.add_argument("--res", type=Path)
    a = ap.parse_args()
    if a.orden == "preparar":
        pilotos = {}
        for x in a.piloto:
            if "=" not in x:
                ap.error(f"--piloto espera banco=ruta, no «{x}»")
            b, r = x.split("=", 1)
            if b in pilotos:
                ap.error(f"banco repetido: {b}")
            pilotos[b] = Path(r)
        indice, problemas = preparar(pilotos, a.salida)
        print(len(indice), "clips ·", len(problemas), "problemas")
    else:
        if a.res is None:
            ap.error("resumir necesita --res")
        resumir(a.salida, a.res)


if __name__ == "__main__":
    main()
