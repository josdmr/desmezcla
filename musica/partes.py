"""
musica/partes.py - Trabajar una canción POR PARTES y volver a montarla en el Playlist, ordenada por secciones.

  1. analizar():  la canción se corta en FRASES de N compases (2, 4 u 8) dentro de cada sección (rejilla de
                  compases de secciones.json) y se buscan las que se repiten: A, A, B, A' ...
                  (mismo largo y notas parecidas: los bucles de un drop, Coro 1 y Coro 2...).
  2. acciones:    en cada frase eliges de dónde salen sus notas y qué se le hace:
                    fuente  = "original" | "igual" (copia otra frase) | "consenso" (lo que comparten sus
                              repeticiones) | "silencio"
                    retoque = "ninguno" | "pulir" (Compositor IA: escala, acordes, choques, finales) |
                              "variar" (variación con IA que conserva ritmo y contorno)
                  y a qué pistas se aplica (todas o algunas).
  3. montar():    vuelve a escribir la canción completa, en orden, y el arreglo (qué frase va en cada sitio)
                  para el Playlist de la app y los patterns del .flp (frases iguales = el mismo pattern).

Medido en 72 canciones con partitura conocida (pruebas/metricas.py): hacer consenso o pulir TODAS las frases
de forma automática baja la exactitud de notas (F1 0.669 -> 0.621 / 0.615 en b2test; el relleno suave por
consenso +0.008 allí pero -0.002 en otras 60). Por eso nada se aplica solo: son herramientas que eliges parte
por parte, con vista previa, y lo que no tocas queda exactamente igual.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

PASO = 0.25            # rejilla de comparación: semicorchea (en pulsos)
UMBRAL_GRUPO = 0.45    # parecido mínimo (solo notas) para considerar dos frases "la misma"
UMBRAL_MIXTO = 0.60    # parecido mínimo con notas + audio (la mitad de cada uno)
# Recalibrado con 8 canciones REALES hechas en FL (la verdad son sus patterns repetidos, idénticos): con 0,47
# F1 0,539 (marcaba muchas frases parecidas como repetidas); eligiendo el umbral sin ver cada canción sale 0,61
# en 7 de 8 y F1 0,653. En el banco sintético (repeticiones con variaciones) 0,47 era mejor; manda la música real.
# Calibrado en 72 canciones con partitura (3146 pares de frases; "se repite" = notas reales parecidas >= 0.7):
# solo notas F1 0.782, solo audio 0.758, notas + audio 0.816. Además las pistas melódicas (juntas) deben
# parecerse al menos MIN_MELODIA (no cuesta nada: 0.817) para no juntar frases que solo comparten la batería.
MIN_MELODIA = 0.10
PISTA_PARECIDA = 0.30  # "Igualar repeticiones" solo copia las pistas que se parecen al menos esto


# ----------------------------------------------------------------------------- troceado
def rejilla(sal: Path) -> tuple[list[float], list[dict]]:
    sj = json.loads((Path(sal) / "secciones.json").read_text())
    compases = [float(x) for x in sj["compases"]]
    return compases, sj["secciones"]


def trocear(compases: list[float], secciones: list[dict], largo: int = 4) -> list[dict]:
    """Frases de `largo` compases dentro de cada sección: [{seccion, k, c0, c1, inicio, fin}]."""
    frases = []
    for si, s in enumerate(secciones):
        c_ini = int(s["compas_inicio"]) - 1
        c_fin = min(int(s["compas_fin"]), len(compases) - 1)
        c = c_ini
        k = 0
        while c < c_fin:
            c1 = min(c + largo, c_fin)
            frases.append({"seccion": si, "nombre": s["nombre"], "k": k, "c0": c, "c1": c1,
                           "inicio": compases[c], "fin": compases[c1]})
            c = c1
            k += 1
    return frases


def _a_pulsos(t: float, compases: list[float]) -> float:
    """Segundos -> pulsos desde el inicio (4 por compás, interpolando en la rejilla de compases)."""
    i = int(np.clip(np.searchsorted(compases, t, side="right") - 1, 0, len(compases) - 2))
    dur = compases[i + 1] - compases[i]
    return 4 * (i + (t - compases[i]) / dur)


def _a_segundos(p: float, compases: list[float]) -> float:
    i = int(np.clip(np.floor(p / 4), 0, len(compases) - 2))
    return compases[i] + (p / 4 - i) * (compases[i + 1] - compases[i])


def contenido(pistas: list, frase: dict, compases: list[float]) -> list[list]:
    """Notas de cada pista dentro de la frase, en pulsos relativos a su inicio: [[pos, dur, altura, vel], ...]."""
    p0 = frase["c0"] * 4
    out = []
    for p in pistas:
        ns = []
        for n in p["notas"]:
            if frase["inicio"] - 1e-6 <= n[0] < frase["fin"] - 1e-6:
                a = _a_pulsos(n[0], compases) - p0
                b = _a_pulsos(n[1], compases) - p0
                ns.append([a, max(b - a, 0.05), int(n[2]), int(n[3])])
        out.append(ns)
    return out


# ----------------------------------------------------------------------------- repeticiones
def _firma(ns: list) -> set:
    return {(int(round(n[0] / PASO)), n[2]) for n in ns}


def parecido(a: list[list], b: list[list]) -> float:
    """Parecido entre dos frases (todas las pistas): Jaccard de (posición en semicorcheas, altura), con
    tolerancia de una semicorchea, ponderado por el número de notas de cada pista."""
    num = den = 0.0
    for x, y in zip(a, b):
        fx, fy = _firma(x), _firma(y)
        if not fx and not fy:
            continue
        comunes = sum(1 for (t, h) in fx if (t, h) in fy or (t - 1, h) in fy or (t + 1, h) in fy)
        union = len(fx) + len(fy) - comunes
        peso = len(fx) + len(fy)
        num += peso * (comunes / union if union else 1.0)
        den += peso
    return num / den if den else 0.0


def rasgos_audio(sal: Path, audio: Path, compases: list[float]) -> np.ndarray:
    """Un vector por pulso de la rejilla de compases: croma (armonía) + MFCC (timbre), normalizados.
    Se guarda en partes_rasgos.npz (se recalcula si cambia la rejilla)."""
    import hashlib
    sal = Path(sal)
    firma = hashlib.md5(json.dumps([round(x, 3) for x in compases]).encode()).hexdigest()
    cache = sal / "partes_rasgos.npz"
    if cache.exists():
        try:
            z = np.load(cache)
            if str(z["firma"]) == firma:
                return z["r"]
        except Exception:
            pass
    import librosa
    sr, hop = 22050, 512
    y, _ = librosa.load(str(audio), sr=sr, mono=True)
    croma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, hop_length=hop, n_mfcc=20)[1:]
    mfcc = (mfcc - mfcc.mean(1, keepdims=True)) / (mfcc.std(1, keepdims=True) + 1e-9)
    filas = []
    for b in range(4 * (len(compases) - 1)):
        t0, t1 = _a_segundos(b, compases), _a_segundos(b + 1, compases)
        a = min(int(t0 * sr / hop), croma.shape[1] - 1)
        z_ = max(a + 1, int(t1 * sr / hop))
        c, m = croma[:, a:z_].mean(1), mfcc[:, a:z_].mean(1)
        filas.append(np.concatenate([c / (np.linalg.norm(c) + 1e-9), m / (np.linalg.norm(m) + 1e-9)]))
    r = np.array(filas, dtype=np.float32)
    np.savez(cache, r=r, firma=firma)
    return r


def parecido_audio(r: np.ndarray, a: dict, b: dict) -> float:
    """Parecido del audio de dos frases pulso a pulso (0..1; 0.5 = nada en común)."""
    A, B = r[a["c0"] * 4:a["c1"] * 4], r[b["c0"] * 4:b["c1"] * 4]
    n = min(len(A), len(B))
    return float(np.mean(np.sum(A[:n] * B[:n], 1) / 2)) if n else 0.0


def parecido_pistas(a: list[list], b: list[list]) -> list:
    """Parecido de cada pista por separado (None si está vacía en las dos frases)."""
    return [None if not x and not y else round(parecido([x], [y]), 3) for x, y in zip(a, b)]


def agrupar(frases: list[dict], contenidos: list[list], umbral: float | None = None,
            audio: np.ndarray | None = None, bateria: list[bool] | None = None) -> list[int]:
    """Grupo de cada frase (0, 1, 2...): misma duración en compases y parecido >= umbral con la primera del grupo.
    Con `audio` (rasgos_audio) el parecido es la media de notas y audio."""
    umbral = umbral if umbral is not None else (UMBRAL_MIXTO if audio is not None else UMBRAL_GRUPO)
    grupos, reps = [], []
    for i, f in enumerate(frases):
        largo = f["c1"] - f["c0"]
        mejor, g = umbral, None
        for k, r in enumerate(reps):
            if frases[r]["c1"] - frases[r]["c0"] != largo:
                continue
            s = parecido(contenidos[i], contenidos[r])
            if bateria is not None:
                mi = [x for x, b in zip(contenidos[i], bateria) if not b]
                mr = [x for x, b in zip(contenidos[r], bateria) if not b]
                if any(mi) and any(mr) and parecido(mi, mr) < MIN_MELODIA:
                    continue
            if audio is not None:
                s = 0.5 * s + 0.5 * float(np.clip((parecido_audio(audio, f, frases[r]) - 0.5) / 0.5, 0, 1))
            if s >= mejor:
                mejor, g = s, k
        if g is None:
            reps.append(i)
            g = len(reps) - 1
        grupos.append(g)
    return grupos


def consenso(miembros: list[list[list]], minimo: float = 0.5) -> list[list]:
    """Una frase "media" de varias repeticiones: nota que aparece (±1 semicorchea, misma altura) en al menos
    `minimo` de ellas. Devuelve el contenido por pista."""
    k = len(miembros)
    out = []
    for pista in range(len(miembros[0])):
        cand = {}
        for m, frase in enumerate(miembros):
            for n in frase[pista]:
                clave = (int(round(n[0] / PASO)), n[2])
                cand.setdefault(clave, []).append((m, n))
        usadas, notas = set(), []
        for (t, h), lst in sorted(cand.items(), key=lambda x: -len(x[1])):
            if (t, h) in usadas:
                continue
            grupo = list(lst)
            for d in (-1, 1):                         # junta las que caen una semicorchea antes o después
                if (t + d, h) in cand and (t + d, h) not in usadas:
                    grupo += cand[(t + d, h)]
                    usadas.add((t + d, h))
            usadas.add((t, h))
            presentes = len({m for m, _ in grupo})
            if presentes >= max(2, int(np.ceil(minimo * k))) or k == 1:
                notas.append([float(np.median([n[0] for _, n in grupo])), float(np.median([n[1] for _, n in grupo])),
                              h, int(np.median([n[3] for _, n in grupo]))])
        out.append(sorted(notas))
    return out


# ----------------------------------------------------------------------------- análisis
FUENTES = ("original", "igual", "consenso", "silencio")
RETOQUES = ("ninguno", "pulir", "variar")


def _letra(g: int) -> str:
    return chr(ord("A") + g) if g < 26 else f"Z{g}"


def base_de(sal: Path) -> str:
    """Archivo del que parten las partes: una copia fija (partes_base.json) de la versión que había al empezar,
    para que montar varias veces no acumule cambios."""
    sal = Path(sal)
    if not (sal / "partes_base.json").exists():
        reiniciar(sal)
    return "partes_base.json"


def reiniciar(sal: Path) -> str:
    """Empieza de nuevo desde la versión actual (tu edición si la hay; si no, la corregida)."""
    sal = Path(sal)
    for f in ("edicion.json", "correccion.json", "resumen.json"):
        if (sal / f).exists():
            d = json.loads((sal / f).read_text())
            if f == "edicion.json" and (sal / "partes.json").exists() and json.loads((sal / "partes.json").read_text()).get("montado"):
                continue                                   # la edición ES un montaje anterior: se parte de lo de antes
            base = {"pistas": d["pistas"], "tonalidad": d.get("tonalidad"), "acordes": d.get("acordes"), "desde": f}
            if f != "edicion.json" and (sal / "correccion.json").exists():
                c = json.loads((sal / "correccion.json").read_text())
                base["tonalidad"] = base["tonalidad"] or c.get("tonalidad")
            (sal / "partes_base.json").write_text(json.dumps(base, ensure_ascii=False))
            (sal / "partes.json").unlink(missing_ok=True)
            return f
    raise FileNotFoundError("el proyecto no tiene notas")


def _cargar(sal: Path):
    sal = Path(sal)
    datos = json.loads((sal / base_de(sal)).read_text())
    if not datos.get("tonalidad") and (sal / "correccion.json").exists():
        datos["tonalidad"] = json.loads((sal / "correccion.json").read_text()).get("tonalidad")
    return datos


def analizar(sal: Path, largo: int = 4, umbral: float | None = None, audio: Path | None = None) -> dict:
    """Frases ordenadas por secciones, con su grupo de repetición, letra (A, A', B...) y parecido.
    Con `audio` (la mezcla) las repeticiones se buscan en las notas Y en el sonido."""
    sal = Path(sal)
    datos = _cargar(sal)
    pistas = datos["pistas"]
    compases, secciones = rejilla(sal)
    frases = trocear(compases, secciones, largo)
    cont = [contenido(pistas, f, compases) for f in frases]
    ra = None
    if audio is not None and Path(audio).exists():
        try:
            ra = rasgos_audio(sal, Path(audio), compases)
        except Exception:
            ra = None
    bat = [bool(p.get("bateria")) for p in pistas]
    grupos = agrupar(frases, cont, umbral, ra, bat)
    rep = {}
    for i, g in enumerate(grupos):
        rep.setdefault(g, i)
    salida = []
    for i, f in enumerate(frases):
        r = rep[grupos[i]]
        sim = 1.0 if r == i else parecido(cont[i], cont[r])
        if r != i and ra is not None:
            sim = 0.5 * sim + 0.5 * float(np.clip((parecido_audio(ra, f, frases[r]) - 0.5) / 0.5, 0, 1))
        igual = r == i or sim >= 0.97
        salida.append({**f, "i": i, "grupo": grupos[i], "letra": _letra(grupos[i]) + ("" if igual else "′"),
                       "parecido": round(sim, 3), "representante": r,
                       "parecido_pistas": parecido_pistas(cont[i], cont[r]) if r != i else None,
                       "notas": [len(x) for x in cont[i]]})
    previo = _leer_partes(sal)
    acciones = {}
    for k, a in (previo.get("acciones") or {}).items():   # se conservan las acciones de frases que siguen igual
        c0, c1 = (int(x) for x in k.split("-"))
        if any(f["c0"] == c0 and f["c1"] == c1 for f in frases):
            acciones[k] = a
    info = {"largo": largo, "frases": salida, "acciones": acciones, "grupos": len(rep),
            "repetidas": len(frases) - len(rep), "pistas": [p.get("nombre", "") for p in pistas],
            "base": datos.get("desde", "correccion.json"), "montado": previo.get("montado"),
            "con_audio": ra is not None, "grupos_por_frase": {clave(f): g for f, g in zip(frases, grupos)}}
    _escribir_partes(sal, {**previo, **info})
    return info


def _leer_partes(sal: Path) -> dict:
    f = Path(sal) / "partes.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _escribir_partes(sal: Path, d: dict):
    (Path(sal) / "partes.json").write_text(json.dumps(d, ensure_ascii=False))


def clave(f: dict) -> str:
    return f"{f['c0']}-{f['c1']}"


# ----------------------------------------------------------------------------- montaje
def montar(sal: Path, acciones: dict | None = None, largo: int | None = None, guardar: bool = True) -> dict:
    """Aplica las acciones (por clave "c0-c1") y vuelve a montar la canción completa en orden.
    Devuelve {'pistas', 'arreglo', 'cambios'}. Con guardar=True recuerda las acciones en partes.json."""
    sal = Path(sal)
    previo = _leer_partes(sal)
    largo = int(largo or previo.get("largo") or 4)
    acciones = dict(previo.get("acciones") or {}) if acciones is None else dict(acciones)
    datos = _cargar(sal)
    pistas = datos["pistas"]
    compases, secciones = rejilla(sal)
    frases = trocear(compases, secciones, largo)
    cont = [contenido(pistas, f, compases) for f in frases]
    claves = [clave(f) for f in frases]
    guardados = previo.get("grupos_por_frase") or {}
    if int(previo.get("largo") or 0) == largo and all(k in guardados for k in claves):
        grupos = [int(guardados[k]) for k in claves]          # los mismos grupos que se vieron al analizar
    else:
        grupos = agrupar(frases, cont, bateria=[bool(p.get("bateria")) for p in pistas])
    acc = [_normalizar(acciones.get(k), len(pistas)) for k in claves]
    final: list = [None] * len(frases)
    cambios = {"frases_tocadas": 0, "pulidas": 0, "variadas": 0, "copiadas": 0, "consenso": 0, "silencio": 0,
               "notas_antes": 0, "notas_despues": 0}

    def resolver(i, visto=()):
        if final[i] is not None:
            return final[i]
        a = acc[i]
        base = cont[i]
        if a["fuente"] == "igual":
            j = claves.index(a["de"]) if a.get("de") in claves else None
            if j is not None and j != i and j not in visto:
                otra = resolver(j, visto + (i,))
                if a.get("parecidas"):           # solo las pistas que de verdad se parecen (las demás quedan como están)
                    pp = parecido_pistas(cont[i], cont[j])
                    a["pistas"] = {k for k in a["pistas"] if pp[k] is not None and pp[k] >= PISTA_PARECIDA}
                base = [_encajar(otra[k], frases[i], frases[j]) if k in a["pistas"] else cont[i][k] for k in range(len(pistas))]
                cambios["copiadas"] += 1
        elif a["fuente"] == "consenso":
            miembros = [cont[j] for j in range(len(frases)) if grupos[j] == grupos[i]]
            if len(miembros) >= 2:
                c = consenso(miembros)
                base = [c[k] if k in a["pistas"] else cont[i][k] for k in range(len(pistas))]
                cambios["consenso"] += 1
        elif a["fuente"] == "silencio":
            base = [[] if k in a["pistas"] else cont[i][k] for k in range(len(pistas))]
            cambios["silencio"] += 1
        if a["retoque"] == "pulir":
            base = _pulir_frase(base, pistas, datos, frases[i], a["pistas"])
            cambios["pulidas"] += 1
        elif a["retoque"] == "variar":
            base = _variar_frase(base, pistas, datos, frases[i], a["pistas"], a.get("grado", 0.3), a.get("semilla", i))
            cambios["variadas"] += 1
        final[i] = base
        return base

    for i in range(len(frases)):
        resolver(i)
        if acc[i]["fuente"] != "original" or acc[i]["retoque"] != "ninguno":
            cambios["frases_tocadas"] += 1
    nuevas = [dict(p, notas=[]) for p in pistas]
    for i, f in enumerate(frases):
        p0 = f["c0"] * 4
        for k, ns in enumerate(final[i]):
            for n in ns:
                a = _a_segundos(p0 + n[0], compases)
                b = _a_segundos(p0 + n[0] + n[1], compases)
                if a < f["fin"] - 1e-6 and b > a:
                    nuevas[k]["notas"].append([round(a, 4), round(b, 4), int(n[2]), int(max(1, min(127, n[3])))])
    t0, t1 = compases[0], compases[-1]
    for k, p in enumerate(pistas):
        # notas fuera de la rejilla de secciones (antes del primer compás o después del último) se conservan
        nuevas[k]["notas"] += [list(n) for n in p["notas"] if n[0] < t0 or n[0] >= t1]
        nuevas[k]["notas"].sort()
        for campo in ("origen", "confianza"):
            nuevas[k].pop(campo, None)
    cambios["notas_antes"] = sum(len(p["notas"]) for p in pistas)
    cambios["notas_despues"] = sum(len(p["notas"]) for p in nuevas)
    # arreglo final: frases con las MISMAS notas comparten pattern (letra) en el Playlist y en FL
    firmas, arreglo = {}, []
    for i, f in enumerate(frases):
        lim = (f["c1"] - f["c0"]) * 4                    # las colas que pasan del final no cuentan (FL las corta)
        firma = json.dumps([sorted([round(n[0], 2), round(min(n[1], lim - n[0]), 2), n[2], n[3]] for n in ns if n[0] < lim)
                            for ns in final[i]])
        firmas.setdefault(firma, len(firmas))
        arreglo.append({"frase": i, "clave": claves[i], "seccion": f["nombre"], "s": f["seccion"], "c0": f["c0"], "c1": f["c1"],
                        "inicio": f["inicio"], "fin": f["fin"], "grupo": grupos[i], "pattern": firmas[firma],
                        "accion": {**acc[i], "pistas": sorted(acc[i]["pistas"])}})
        if acc[i]["fuente"] == "igual" and acc[i].get("parecidas") and not acc[i]["pistas"]:
            cambios["copiadas"] -= 1             # ninguna pista se parecía: no se copió nada
    letras = _letras_patterns(arreglo)
    for a in arreglo:
        a["letra"] = letras[a["pattern"]]
    # letra por pista (en FL cada instrumento tiene sus patterns): mismas notas en esa pista = misma letra
    for k in range(len(pistas)):
        por_pista = []
        for i, f in enumerate(frases):
            lim = (f["c1"] - f["c0"]) * 4
            ns = final[i][k]
            firma = json.dumps(sorted([round(n[0], 2), round(min(n[1], lim - n[0]), 2), n[2], n[3]] for n in ns if n[0] < lim))
            por_pista.append({"grupo": grupos[i], "pattern": firma if ns else None})
        ids = {}
        for x in por_pista:
            if x["pattern"] is not None:
                x["pattern"] = ids.setdefault(x["pattern"], len(ids))
        sub = [x for x in por_pista if x["pattern"] is not None]
        lp = _letras_patterns(sub)
        for a, x in zip(arreglo, por_pista):
            a.setdefault("letras", []).append(lp[x["pattern"]] if x["pattern"] is not None else None)
    if guardar:
        _escribir_partes(sal, {**previo, "largo": largo, "acciones": {k: a for k, a in acciones.items() if k in claves}})
    return {"pistas": nuevas, "arreglo": arreglo, "cambios": cambios, "tonalidad": datos.get("tonalidad"),
            "patterns": len(firmas)}


def _letras_patterns(arreglo: list[dict]) -> dict:
    """A, B, C por grupo de repetición; dentro de un grupo, cada pattern distinto lleva ′, ″..."""
    letras, por_grupo = {}, {}
    for a in arreglo:
        if a["pattern"] in letras:
            continue
        n = por_grupo.get(a["grupo"], 0)
        letras[a["pattern"]] = _letra(a["grupo"]) + (("", "′", "″", "‴")[n] if n < 4 else str(n + 1))
        por_grupo[a["grupo"]] = n + 1
    return letras


def marcar_montado(sal: Path, arreglo: list[dict], cambios: dict):
    import time
    previo = _leer_partes(sal)
    _escribir_partes(sal, {**previo, "arreglo": arreglo, "cambios": cambios, "montado": time.time()})


def _normalizar(a: dict | None, n_pistas: int) -> dict:
    a = dict(a or {})
    a["fuente"] = a.get("fuente") if a.get("fuente") in FUENTES else "original"
    a["retoque"] = a.get("retoque") if a.get("retoque") in RETOQUES else "ninguno"
    ps = a.get("pistas")
    a["parecidas"] = ps == "parecidas"
    a["pistas"] = set(range(n_pistas)) if ps in (None, "todas", "parecidas") else {int(k) for k in ps if 0 <= int(k) < n_pistas}
    return a


def _encajar(ns: list, destino: dict, origen: dict) -> list:
    """Notas de otra frase en el largo de esta (si es más corta se cortan)."""
    lim = (destino["c1"] - destino["c0"]) * 4
    return [[n[0], min(n[1], lim - n[0]), n[2], n[3]] for n in ns if n[0] < lim - 1e-6]


def _pieza_frase(cont, pistas, datos, frase):
    from .pieza import Pieza, Pista, rejilla_constante, rol_de
    largo = max(1, frase["c1"] - frase["c0"])
    ps = []
    for k, (p, ns) in enumerate(zip(pistas, cont)):
        notas = [[n[0], n[0] + n[1], n[2], n[3]] for n in ns]
        rol = rol_de(p.get("nombre", ""), notas, int(p.get("programa", 0)), bool(p.get("bateria")))
        ps.append(Pista(p.get("nombre", f"Pista {k + 1}"), notas, int(p.get("programa", 0)), bool(p.get("bateria")), rol))
    pz = Pieza(ps, rejilla_constante(60.0, largo * 4 + 1), 4, 0, "frase")   # 1 pulso = 1 s
    ton = datos.get("tonalidad") or {}
    if ton.get("tonica") is not None:
        pz.anotaciones["tonalidad"] = {"tonica": int(ton["tonica"]), "modo": ton.get("modo", "mayor")}
    return pz


def _de_pieza(pz, cont, cuales) -> list:
    return [[[n[0], n[1] - n[0], int(n[2]), int(n[3])] for n in p.notas] if k in cuales else cont[k]
            for k, p in enumerate(pz.pistas)]


def _pulir_frase(cont, pistas, datos, frase, cuales) -> list:
    """Compositor IA (musica/evaluador.py) sobre la frase, con la tonalidad de la canción."""
    from . import evaluador as V
    pz = _pieza_frase(cont, pistas, datos, frase)
    ton = datos.get("tonalidad") or {}
    nueva, _ = V.corregir(pz, ton.get("modo") or None)
    return _de_pieza(nueva, cont, cuales)


def _variar_frase(cont, pistas, datos, frase, cuales, grado, semilla) -> list:
    """Variación con IA (musica/generador.variar): mismo ritmo y contorno, algunas notas vecinas en la escala."""
    from . import generador as G
    pz = _pieza_frase(cont, pistas, datos, frase)
    for k in sorted(cuales):
        if k < len(pz.pistas) and pz.pistas[k].notas:
            pz = G.variar(pz, k, float(grado), int(semilla) + k)
    return _de_pieza(pz, cont, cuales)


# ----------------------------------------------------------------------------- MIDI por partes
def midis_por_parte(sal: Path, pistas: list, arreglo: list[dict], tempo: float, destino: Path) -> list[Path]:
    """Un MIDI por pattern único ("03 Coro 1 - A.mid"), cada uno empezando en 0, para arrastrarlo a FL."""
    import exportar
    destino = Path(destino)
    destino.mkdir(parents=True, exist_ok=True)
    rutas, hechos = [], set()
    for a in arreglo:
        if a["pattern"] in hechos:
            continue
        hechos.add(a["pattern"])
        trozo = []
        for p in pistas:
            ns = [[round(n[0] - a["inicio"], 4), round(min(n[1], a["fin"]) - a["inicio"], 4), n[2], n[3]]
                  for n in p["notas"] if a["inicio"] - 1e-6 <= n[0] < a["fin"] - 1e-6]
            trozo.append({**{k: v for k, v in p.items() if k not in ("origen", "confianza")}, "notas": [n for n in ns if n[1] > n[0]]})
        if not any(p["notas"] for p in trozo):
            continue
        nombre = f"{len(rutas) + 1:02d} {a['seccion']} - {a['letra']}".replace("/", "-")
        rutas.append(exportar.escribir([p for p in trozo if p["notas"]], tempo, destino / f"{nombre}.mid"))
    return rutas
