#!/usr/bin/env python3
"""
3.16 · Experimentos específicos sobre los clips piloto (etiquetas verificadas), para los tres sistemas.

Cada clip se convierte en una «canción» de un solo stem (salida/stems/<cat>.wav, 22,05 kHz mono, más verdad.json) para
usar linea_base.py e hibrido.py tal cual.

Integridad (preparación oficial = estricta; cualquier problema detiene la preparación):
  - bancos y carpetas audio/ y etiquetas/ deben existir; cada etiqueta debe llamarse <clip>.json y tener su audio;
  - identificador <banco>__<clip> con caracteres seguros ([A-Za-z0-9_.+-]); sin clips repetidos;
  - cada carpeta guarda en origen.json el MD5 del audio Y de las etiquetas, y la versión de la preparación: si ya existe
    con otro origen o con otra versión, se detiene en lugar de reutilizarla.

Dos verdades (dos representaciones del MISMO audio: nunca se reparten entre particiones distintas):
  principal          solo la altura principal de cada nota
  principal+octavas  además las capas de octava (clase C) que se consideran AUDIBLES con la regla experimental
                     REGLA_CAPA (abajo), sin duplicados (misma altura y mismos tiempos = una nota). Cada capa guarda sus
                     medidas en indice.json para poder auditar la decisión.

REGLA_CAPA «capa-v2»: solo capas «C_» a 12 o 24 semitonos (OCTAVAS) de su altura principal; en la ventana de la nota (de +50 ms a +450 ms, como mínimo 3 cuadros CQT válidos):
  nivel de la capa >= nivel de su altura principal - 30 dB   (relativo a su propia nota, no al máximo del clip), y
  nivel de la capa >= ruido local de esa tecla + 6 dB        (ruido local = percentil 10 de la tecla en todo el clip)

Grupos (desde la partitura, el audio o datos estructurados; nunca desde el nombre del escenario):
  acordes_3_4 / acordes_5 / acordes_6 / acordes_5_6   máximo de alturas DISTINTAS activas a la vez (barrido de eventos)
  intervalo_amplio_simultaneo   dos alturas activas a la vez a >= 24 semitonos (barrido de eventos)
  intervalo_amplio_sucesivo     dos notas consecutivas que suenan solas a >= 19 semitonos
  capas_octava                  alguna capa de octava incluida en principal+octavas
  unison                        SOLO banco vital: preset con >= 5 voces de unison en una capa
  ataques_lentos_medidos        mediana >= 0,15 s del tiempo de subida 10 %->90 % en notas aisladas y sin energía residual,
                                con al menos MIN_ATAQUES notas válidas (si no, el clip no se clasifica por su ataque)
  instrumentos_gm_cuerdas_pads  programa GM 48, 49 u 89, leído del índice estructurado del banco (no implica ataque lento)
  guitarras / voces             por familia

  python experimentos_piloto.py preparar --piloto vital=/ruta/piloto_vital fluidsynth=/ruta/piloto_fs --salida /ruta/exp
  python experimentos_piloto.py resumir --salida /ruta/exp --res res.json [--sistemas basic_pitch,propio,hibrido]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np

VERSION_PREPARACION = "piloto-v5/capa-v2"
OCTAVAS = (12, 24)          # una capa «C_» solo se acepta si está a 12 o 24 semitonos de su altura principal
MIN_ATAQUES = 3            # notas válidas necesarias para clasificar un clip por su ataque
CAT_FAMILIA = {"Bass": "bass", "Bajo": "bass", "Lead": "other", "Pad": "other", "Keys": "piano", "Piano": "piano",
               "Teclados": "piano", "Guitarra": "guitar", "Voz": "vocals", "Cuerdas": "other", "Viento": "other", "Sinte": "other"}
CAMPOS_ETIQUETA = ("clip", "escenario", "familia", "preset", "notas")
VERDADES = ("principal", "principal+octavas")
SISTEMAS = ("basic_pitch", "propio", "hibrido")
SEGURO = re.compile(r"^[A-Za-z0-9_.+-]+$")
FPS = 22050 / 256
PROGRAMAS_CUERDAS_PADS = {48, 49, 89}


def _sin_claves_repetidas(pares):
    d = {}
    for k, v in pares:
        if k in d:
            raise ValueError(f"clave JSON repetida: {k!r}")
        d[k] = v
    return d


def leer_json(p: Path):
    return json.loads(Path(p).read_text(encoding="utf-8"), object_pairs_hook=_sin_claves_repetidas)


def escribir_json(p: Path, d):
    Path(p).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")


def md5(p: Path) -> str:
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------- medidas desde la partitura
def tramos_activos(notas):
    """Barrido de eventos: lista de (t0, t1, alturas activas) entre cada par de inicios/finales consecutivos."""
    cortes = sorted({float(s) for s, _, _ in notas} | {float(e) for _, e, _ in notas})
    out = []
    for t0, t1 in zip(cortes, cortes[1:]):
        if t1 - t0 <= 1e-6:
            continue
        act = {int(p) for s, e, p in notas if s < t1 and e > t0 and min(e, t1) - max(s, t0) > 1e-6}
        out.append((t0, t1, act))
    return out


def max_simultaneas(notas) -> int:
    return max((len(a) for _, _, a in tramos_activos(notas)), default=0)


def intervalo_simultaneo_max(notas) -> int:
    return max((max(a) - min(a) for _, _, a in tramos_activos(notas) if len(a) >= 2), default=0)


def intervalo_sucesivo_max(notas) -> int:
    """Mayor salto entre dos notas CONSECUTIVAS que suenan SOLAS (ninguna se solapa con otra nota)."""
    orden = sorted(notas)
    solas = [(s, e, p) for i, (s, e, p) in enumerate(orden)
             if not any(a < e and b > s for j, (a, b, q) in enumerate(orden) if j != i)]
    m = 0
    for (s, e, p), (s2, e2, p2) in zip(solas, solas[1:]):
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
def cqt_db(y):
    import librosa
    C = np.abs(librosa.cqt(y, sr=22050, hop_length=256, fmin=librosa.midi_to_hz(21), n_bins=88, bins_per_octave=12))
    db = 20 * np.log10(C + 1e-7)
    if not np.all(np.isfinite(db)):
        raise ValueError("CQT con valores no finitos")
    return db


def nivel_segmento(db, altura, s, e, desde=0.05, hasta=0.45, min_cuadros=3):
    """Nivel medio (dB) de la tecla en [s+desde, min(e, s+hasta)], o None si no hay al menos min_cuadros válidos."""
    k = int(altura) - 21
    if not 0 <= k < db.shape[0]:
        return None
    T = db.shape[1]
    a = max(0, int(np.floor((s + desde) * FPS)))
    z = min(T, int(np.ceil(min(e, s + hasta) * FPS)))
    if z - a < min_cuadros:
        return None
    v = float(np.mean(db[k, a:z]))
    return v if np.isfinite(v) else None


def medir_capa(db, s, e, altura_capa, altura_principal) -> dict:
    """REGLA_CAPA capa-v1. Devuelve las medidas y la decisión (o la razón para no decidir)."""
    nc = nivel_segmento(db, altura_capa, s, e); npri = nivel_segmento(db, altura_principal, s, e)
    k = int(altura_capa) - 21
    ruido = float(np.percentile(db[k], 10)) if 0 <= k < db.shape[0] and db.shape[1] >= 3 else None
    if nc is None or npri is None or ruido is None:
        return {"audible": False, "razon": "segmento sin cuadros válidos o fuera de rango"}
    rel, sobre = nc - npri, nc - ruido
    return {"audible": bool(rel >= -30 and sobre >= 6), "rel_principal_db": round(rel, 1), "sobre_ruido_db": round(sobre, 1)}


def ataques_medidos(y, notas, sr=22050) -> list[dict]:
    """Tiempo de subida 10 %->90 % de la envolvente en notas AISLADAS: nada en la partitura suena en los 150 ms previos ni
    empieza en los 300 ms siguientes, y el audio previo (de -60 a -10 ms) está por debajo del 10 % del pico de la nota (sin colas)."""
    env = np.abs(y)
    win = max(1, int(0.005 * sr))
    env = np.convolve(env, np.ones(win) / win, mode="same")
    out = []
    for s, e, p in notas:
        if any(b > s - 0.15 and a < s for a, b, q in notas) or any(s < a < s + 0.3 for a, b, q in notas):
            continue
        i0, i1 = int(s * sr), int(min(e + 0.05, s + 1.2) * sr)
        seg = env[i0:i1]
        if seg.size < 10 or seg.max() <= 1e-6:
            continue
        pico = float(seg.max())
        # ventana previa de -60 ms a -10 ms: el suavizado de 5 ms no deja que la subida de la propia nota entre en ella
        previo = env[max(0, i0 - int(0.06 * sr)):max(0, i0 - int(0.01 * sr))]
        if previo.size and float(previo.max()) > 0.1 * pico:
            out.append({"inicio": s, "altura": p, "descartada": "energía residual antes del inicio"}); continue
        if not (np.any(seg >= 0.1 * pico) and np.any(seg >= 0.9 * pico)):
            out.append({"inicio": s, "altura": p, "descartada": "no alcanza el 10 % o el 90 % del pico"}); continue
        t10 = int(np.argmax(seg >= 0.1 * pico)); t90 = int(np.argmax(seg >= 0.9 * pico))
        if t90 < t10:
            out.append({"inicio": s, "altura": p, "descartada": "el 90 % llega antes que el 10 %"}); continue
        out.append({"inicio": s, "altura": p, "subida_s": round((t90 - t10) / sr, 4)})
    return out


def ataque_medido(y, notas, sr=22050):
    v = [x["subida_s"] for x in ataques_medidos(y, notas, sr) if "subida_s" in x]
    return float(np.median(v)) if v else None


# ----------------------------------------------------------------------------- preparar
def validar_etiqueta(et: dict, origen: Path):
    falta = [c for c in CAMPOS_ETIQUETA if c not in et]
    if falta:
        raise ValueError(f"{origen}: faltan campos {falta}")
    if origen.stem != et["clip"]:
        raise ValueError(f"{origen}: el archivo no se llama como su clip ({et['clip']})")
    if not SEGURO.match(et["clip"]):
        raise ValueError(f"{origen}: el clip «{et['clip']}» tiene caracteres no permitidos")
    def altura_ok(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) and float(x) == int(x) and 0 <= int(x) <= 127
    if not isinstance(et["notas"], list) or not et["notas"]:
        raise ValueError(f"{origen}: «notas» debe ser una lista no vacía")
    for i, n in enumerate(et["notas"]):
        for c in ("inicio", "fin", "altura_principal", "capas"):
            if c not in n:
                raise ValueError(f"{origen}: la nota {i} no tiene «{c}»")
        s, e = n["inicio"], n["fin"]
        if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and np.isfinite(x) for x in (s, e)):
            raise ValueError(f"{origen}: la nota {i} tiene inicio/fin no numérico o no finito")
        if s < 0 or e <= s:
            raise ValueError(f"{origen}: la nota {i} tiene inicio negativo o duración <= 0 ({s}, {e})")
        if not altura_ok(n["altura_principal"]):
            raise ValueError(f"{origen}: la nota {i} tiene una altura principal no válida ({n['altura_principal']})")
        if not isinstance(n["capas"], list):
            raise ValueError(f"{origen}: «capas» de la nota {i} no es una lista")
        for c in n["capas"]:
            if not isinstance(c, dict) or not isinstance(c.get("clase"), str) or not altura_ok(c.get("altura")):
                raise ValueError(f"{origen}: la nota {i} tiene una capa mal formada ({c})")


def programas_gm(ruta: Path) -> dict:
    """clip -> programa GM, desde el índice estructurado del banco (piloto_fluidsynth.py guarda «programa»)."""
    f = ruta / "indice.json"
    if not f.exists():
        return {}
    return {c["clip"]: int(c["programa"]) for c in leer_json(f).get("clips", []) if "programa" in c}


def preparar(pilotos: dict, salida: Path):
    import librosa
    import soundfile as sf
    for banco, ruta in pilotos.items():
        if not SEGURO.match(banco):
            raise ValueError(f"nombre de banco no permitido: {banco}")
        for sub in ("audio", "etiquetas"):
            if not (ruta / sub).is_dir():
                raise ValueError(f"el banco {banco} no tiene la carpeta {ruta / sub}")
    salida.mkdir(parents=True, exist_ok=True)
    indice = {}
    for banco, ruta in pilotos.items():
        gm = programas_gm(ruta)
        vistos = set()
        for f in sorted((ruta / "etiquetas").glob("*.json")):
            et = leer_json(f)
            validar_etiqueta(et, f)
            if et["clip"] in vistos:
                raise ValueError(f"etiqueta repetida para {et['clip']} en {banco}")
            vistos.add(et["clip"])
            if et.get("procesado", "limpio") != "limpio":
                continue
            audio = ruta / "audio" / f"{et['clip']}.wav"
            if not audio.exists():
                raise ValueError(f"sin audio: {audio}")
            uid = f"{banco}__{et['clip']}"
            if uid in indice:
                raise ValueError(f"identificador repetido: {uid}")
            origen = {"banco": banco, "etiquetas": str(f), "audio": str(audio), "md5_audio": md5(audio),
                      "md5_etiquetas": md5(f), "version": VERSION_PREPARACION}
            cat = CAT_FAMILIA.get(et["familia"], "other")
            y, _ = librosa.load(str(audio), sr=22050, mono=True)
            if y.size < int(0.1 * 22050) or not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) <= 0:
                raise ValueError(f"audio vacío, demasiado corto, silencioso o no finito: {audio}")
            db = cqt_db(y)
            principal = sin_duplicados([[n["inicio"], n["fin"], n["altura_principal"]] for n in et["notas"]])
            capas, medidas = [], []
            for n in et["notas"]:
                for c in n["capas"]:
                    if c["clase"].startswith("C_") and c["altura"] != n["altura_principal"]:
                        if abs(int(c["altura"]) - int(n["altura_principal"])) not in OCTAVAS:
                            medidas.append({"inicio": n["inicio"], "altura": c["altura"], "principal": n["altura_principal"],
                                            "audible": False, "razon": "clase C_ pero no está a 12 ni a 24 semitonos"})
                            continue
                        m = medir_capa(db, n["inicio"], n["fin"], c["altura"], n["altura_principal"])
                        medidas.append({"inicio": n["inicio"], "altura": c["altura"], "principal": n["altura_principal"], **m})
                        if m["audible"]:
                            capas.append([n["inicio"], n["fin"], c["altura"]])
            capas = sin_duplicados(capas)
            con_octavas = sin_duplicados(principal + capas)
            for verdad, notas in (("principal", principal), ("principal+octavas", con_octavas)):
                d = salida / verdad / f"cancion_{uid}"
                st = d / "salida" / "stems"
                previo = d / "origen.json"
                if previo.exists():
                    o = leer_json(previo)
                    if (o.get("md5_audio"), o.get("md5_etiquetas"), o.get("version")) != (origen["md5_audio"], origen["md5_etiquetas"], origen["version"]):
                        raise ValueError(f"{d} ya existe con otro origen (audio, etiquetas o versión): no se reutiliza")
                st.mkdir(parents=True, exist_ok=True)
                for viejo in st.glob("*.wav"):
                    if viejo.stem != cat:
                        raise ValueError(f"{d} tiene un stem de otra categoría ({viejo.name})")
                sf.write(str(st / f"{cat}.wav"), y, 22050)
                escribir_json(d / "verdad.json", {"verdad": {cat: notas}, "uid": uid})
                escribir_json(previo, origen)
            ms = max_simultaneas(principal); isim = intervalo_simultaneo_max(principal); isuc = intervalo_sucesivo_max(principal)
            ataques = ataques_medidos(y, principal)
            vals = [x["subida_s"] for x in ataques if "subida_s" in x]
            att = float(np.median(vals)) if len(vals) >= MIN_ATAQUES else None
            programa = gm.get(et["clip"]) if banco == "fluidsynth" else None
            grupos = []
            if 3 <= ms <= 4: grupos.append("acordes_3_4")
            if ms == 5: grupos.append("acordes_5")
            if ms >= 6: grupos.append("acordes_6")
            if ms >= 5: grupos.append("acordes_5_6")
            if isim >= 24: grupos.append("intervalo_amplio_simultaneo")
            if isuc >= 19: grupos.append("intervalo_amplio_sucesivo")
            if capas: grupos.append("capas_octava")
            if banco == "vital" and any(c.get("unison_voces", 1) >= 5 for c in et.get("preset_capas", {}).get("capas", [])):
                grupos.append("unison")
            if att is not None and att >= 0.15: grupos.append("ataques_lentos_medidos")
            if programa in PROGRAMAS_CUERDAS_PADS: grupos.append("instrumentos_gm_cuerdas_pads")
            if et["familia"] == "Guitarra": grupos.append("guitarras")
            if et["familia"] == "Voz": grupos.append("voces")
            indice[uid] = {"banco": banco, "clip": et["clip"], "categoria": cat, "grupos": grupos, "familia": et["familia"],
                           "preset": et["preset"], "programa_gm": programa, "escenario": et["escenario"],
                           "max_alturas_simultaneas": ms, "intervalo_simultaneo_max": isim, "intervalo_sucesivo_max": isuc,
                           "ataque_medido_s": att, "ataques_validos": len(vals),
                           "ataques_descartados": sum(1 for x in ataques if "descartada" in x), "ataques_por_nota": ataques, "capas_medidas": medidas,
                           "capas_octava_incluidas": len(capas), "notas_principal": len(principal), "notas_con_octavas": len(con_octavas)}
    escribir_json(salida / "indice.json", {"version": VERSION_PREPARACION, "clips": indice})
    return indice


# ----------------------------------------------------------------------------- resumir
def f1_de(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def resumir(salida: Path, res_json: Path, sistemas=SISTEMAS):
    indice = leer_json(salida / "indice.json")["clips"]
    res = leer_json(res_json)
    esperados = {(v, uid) for v in VERDADES for uid in indice}
    presentes, acum, incoherentes, faltan = set(), {}, [], []
    for k, r in res.items():
        verdad, cancion = k.split("/", 1)
        if verdad not in VERDADES or not cancion.startswith("cancion_"):
            raise ValueError(f"clave de resultado inesperada: {k}")
        uid = cancion[len("cancion_"):]
        if uid not in indice:
            raise ValueError(f"{k}: no está en el índice")
        presentes.add((verdad, uid))
        for sis in sistemas:
            m = r.get(sis)
            if not isinstance(m, dict) or not all(c in m for c in ("tp", "fp", "fn", "n_ref", "n_est")):
                faltan.append((k, sis)); continue
            if not all(isinstance(m[c], int) and not isinstance(m[c], bool) and m[c] >= 0
                       for c in ("tp", "fp", "fn", "n_ref", "n_est", "errores_octava", "duplicados") if c in m):
                incoherentes.append((k, sis)); continue
            if m["tp"] + m["fn"] != m["n_ref"] or m["tp"] + m["fp"] != m["n_est"]:
                incoherentes.append((k, sis)); continue
            for g in indice[uid]["grupos"] + ["TODOS"]:
                t = acum.setdefault((verdad, g, sis), {"tp": 0, "fp": 0, "fn": 0, "octava": 0, "dup": 0, "f1_clips": []})
                t["tp"] += m["tp"]; t["fp"] += m["fp"]; t["fn"] += m["fn"]
                t["octava"] += m.get("errores_octava", 0); t["dup"] += m.get("duplicados", 0)
                t["f1_clips"].append(f1_de(m["tp"], m["fp"], m["fn"]))
    sin = sorted(esperados - presentes)
    if sin or faltan or incoherentes:
        raise ValueError(f"resultados incompletos o incoherentes: {len(sin)} clip/verdad sin resultado (p. ej. {sin[:2]}), "
                         f"{len(faltan)} sistemas ausentes (p. ej. {faltan[:2]}), {len(incoherentes)} con TP/FP/FN incoherentes")
    out = {}
    for (verdad, g, sis), t in sorted(acum.items()):
        p = t["tp"] / max(1, t["tp"] + t["fp"]); r = t["tp"] / max(1, t["tp"] + t["fn"])
        out.setdefault(verdad, {}).setdefault(g, {})[sis] = {
            "micro_precision": round(p, 3), "micro_recall": round(r, 3), "micro_f1": round(f1_de(t["tp"], t["fp"], t["fn"]), 3),
            "macro_f1": round(float(np.mean(t["f1_clips"])), 3), "tp": t["tp"], "fp": t["fp"], "fn": t["fn"],
            "errores_octava": t["octava"], "duplicados": t["dup"], "clips": len(t["f1_clips"])}
    escribir_json(salida / "resumen.json", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=("preparar", "resumir"))
    ap.add_argument("--piloto", nargs="*", default=[], help="banco=ruta, p. ej. vital=/ruta/piloto_vital")
    ap.add_argument("--salida", type=Path, required=True); ap.add_argument("--res", type=Path)
    ap.add_argument("--sistemas", default=",".join(SISTEMAS))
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
        if not pilotos:
            ap.error("hace falta al menos un --piloto")
        print(len(preparar(pilotos, a.salida)), "clips")
    else:
        if a.res is None:
            ap.error("resumir necesita --res")
        resumir(a.salida, a.res, tuple(a.sistemas.split(",")))


if __name__ == "__main__":
    main()
