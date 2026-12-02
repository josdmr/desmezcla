#!/usr/bin/env python3
"""
3.16 · Integridad de los bancos antes de la ejecución oficial. Registra cada problema por canción, sigue con las demás
y con el resto de comprobaciones de la misma canción, y termina con código 1 si hay alguno. El informe JSON se
construye al final, con todo lo recogido; si no se puede escribir, se dice por consola (el propio informe no puede
contener el error que impide escribirlo) y el código de salida es 1.

Contratos (comun_316.py): verdad.json (con identidad: semilla entera y/o uid cadena), notas, linea_base.json.
Por canción (cada bloque se comprueba aunque otro falle):
  - verdad.json válido; categorías vacías se informan como aviso;
  - stems: solo «.wav» en minúsculas (cualquier otra grafía de la extensión es un error: el proyecto la ignoraría);
    batería = exactamente «drums.wav»; cualquier otro stem que empiece por «drums» es un ERROR y NO se trata como
    melódico; los melódicos: frecuencia y canales válidos, >= 2048 cuadros, muestras finitas (por bloques), no todo cero;
  - linea_base.json: objeto con EXACTAMENTE una entrada por stem melódico; «cat» en las categorías conocidas y nunca
    «drums»; «silencio», si está, booleano; un stem en silencio no tiene notas; notas de 4 campos;
  - con --rasgos (solo entonces se importa hibrido.py): h316.npz vigente, claves, dimensiones, al menos una candidata,
    filas iguales en X/cands/stems, valores finitos, stems como cadenas existentes, candidatas con tiempos y alturas válidos.
Identidad: semilla y uid por separado; no se repiten entre canciones (ni del mismo banco ni de otros). Excepción
explícita: «--misma-particion A B ...» lista los ÚNICOS bancos que pueden compartir identidad (p. ej. las dos verdades
del piloto), y solo si la canción tiene el mismo nombre de carpeta y stems idénticos byte a byte (mismo material).

  python verificar_bancos.py banco1 [...] [--rasgos] [--esperadas banco=N ...] [--misma-particion A B ...] [--json informe.json]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun_316 import (BATERIA, CATEGORIAS, categorias_vacias, error_nota, es_bateria, identidad,  # noqa: E402
                       inicios_negativos_tolerados, leer_json, validar_verdad)

CLAVES_NPZ = ("X", "cands", "stems", "esquema", "huellas")


def revisar_audio(p: Path) -> str | None:
    import soundfile as sf
    try:
        info = sf.info(str(p))
        if info.samplerate <= 0 or info.channels < 1:
            return "frecuencia o canales no válidos"
        if info.frames < 2048:
            return "vacío o demasiado corto"
        alguno = False
        for bloque in sf.blocks(str(p), blocksize=1 << 16, dtype="float32", always_2d=True):
            if not np.all(np.isfinite(bloque)):
                return "muestras no finitas"
            alguno = alguno or bool(np.any(bloque != 0))
        return None if alguno else "todas las muestras son cero"
    except Exception as e:
        return f"no se puede leer ({e})"


def clasificar_stems(carpeta: Path):
    """(melódicos, batería, errores). Solo «.wav» en minúsculas; «drums.wav» es batería; «drums_x.wav» es un error y no
    entra en ninguna lista."""
    melodicos, bateria, errores = [], [], []
    for p in sorted(carpeta.glob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() == ".wav" and p.suffix != ".wav":
            errores.append(f"extensión «{p.suffix}» en {p.name}: el proyecto solo lee «.wav»"); continue
        if p.suffix != ".wav":
            continue
        if es_bateria(p.stem):
            bateria.append(p)
        elif p.stem.lower().startswith(BATERIA):
            errores.append(f"stem de batería con nombre no estándar «{p.name}»: no se trata como melódico")
        else:
            melodicos.append(p)
    return melodicos, bateria, errores


def revisar_linea_base(lb: Path, stems: set) -> list[str]:
    try:
        d = leer_json(lb)
    except Exception as e:
        return [f"linea_base.json ilegible ({e})"]
    if not isinstance(d, dict):
        return ["linea_base.json no es un objeto"]
    out = []
    if set(d) != stems:
        out.append(f"linea_base.json: faltan {sorted(stems - set(d))}, sobran {sorted(set(d) - stems)}")
    for st, x in d.items():
        if not isinstance(x, dict) or not isinstance(x.get("bp"), list) or not isinstance(x.get("propio"), list):
            out.append(f"linea_base.json[{st}]: estructura no válida"); continue
        if x.get("cat") not in CATEGORIAS or es_bateria(x.get("cat")):
            out.append(f"linea_base.json[{st}]: categoría no válida para un stem melódico ({x.get('cat')!r})")
        if "silencio" in x and not isinstance(x["silencio"], bool):
            out.append(f"linea_base.json[{st}]: «silencio» no es booleano ({x['silencio']!r})"); continue
        if x.get("silencio") is True and (x["bp"] or x["propio"]):
            out.append(f"linea_base.json[{st}]: marcado como silencio pero con notas")
        malas = [e for n in x["bp"] + x["propio"] if (e := error_nota(n, con_velocity=True))]
        if malas:
            out.append(f"linea_base.json[{st}]: {len(malas)} notas no válidas (p. ej. {malas[0]})")
    return out


def revisar_npz(d: Path, HB, esq) -> list[str]:
    f = d / "salida" / "h316.npz"
    if not f.exists():
        return ["falta h316.npz"]
    try:
        with np.load(f, allow_pickle=False) as z:
            falta = [k for k in CLAVES_NPZ if k not in z.files]
            if falta:
                return [f"h316.npz sin claves {falta}"]
            X, C, S = z["X"], z["cands"], z["stems"]
            if X.ndim != 2 or X.shape[1] != HB.n_rasgos():
                return [f"h316.npz: X con forma {X.shape}, se esperaban {HB.n_rasgos()} columnas"]
            if C.ndim != 2 or C.shape[1] < 3 or S.ndim != 1 or not (len(X) == len(C) == len(S)):
                return ["h316.npz: X, cands y stems no tienen las mismas filas"]
            if len(X) == 0:
                return ["h316.npz sin candidatas"]
            if not np.all(np.isfinite(X)) or not np.all(np.isfinite(C)):
                return ["h316.npz: valores no finitos"]
            if S.dtype.kind != "U" or any(str(s).strip() == "" for s in S):
                return ["h316.npz: stems que no son cadenas o están vacíos"]
            if np.any(C[:, 0] < 0) or np.any(C[:, 1] <= C[:, 0]) or np.any(C[:, 2] != np.round(C[:, 2])) or np.any((C[:, 2] < 0) | (C[:, 2] > 127)):
                return ["h316.npz: candidatas con tiempos o alturas no válidos"]
            stems_wav = {p.stem for p in (d / "salida" / "stems").glob("*.wav")}
            ajenos = {str(s) for s in S} - stems_wav
            if ajenos:
                return [f"h316.npz: candidatas de stems que no existen {sorted(ajenos)}"]
        if not HB.rasgos_vigentes(d, esq):
            return ["h316.npz obsoleto (esquema o huellas de stems/verdad)"]
    except Exception as e:
        return [f"h316.npz ilegible ({e})"]
    return []


def huella_stems(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted((d / "salida" / "stems").glob("*.wav")):
        h.update(p.name.encode()); h.update(p.read_bytes())
    return h.hexdigest()


def parse_esperadas(lista, ap):
    out = {}
    for x in lista:
        if "=" not in x:
            ap.error(f"--esperadas espera banco=N, no «{x}»")
        b, n = x.split("=", 1)
        if b in out:
            ap.error(f"--esperadas repite el banco {b}")
        if not n.isdigit():
            ap.error(f"--esperadas: «{n}» no es un entero >= 0")
        out[b] = int(n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bancos", nargs="+"); ap.add_argument("--rasgos", action="store_true"); ap.add_argument("--json")
    ap.add_argument("--esperadas", nargs="*", default=[], help="nombre_banco=N")
    ap.add_argument("--misma-particion", nargs="*", default=[],
                    help="nombres de los ÚNICOS bancos que pueden compartir identidad (mismo material, otra verdad)")
    a = ap.parse_args()
    esperadas = parse_esperadas(a.esperadas, ap)
    nombres = [Path(b).resolve().name for b in a.bancos]
    autorizados = set(a.misma_particion)
    if a.misma_particion and (len(autorizados) < 2 or not autorizados <= set(nombres)):
        ap.error("--misma-particion necesita al menos dos bancos, y todos deben estar entre los revisados")
    HB = esq = None
    if a.rasgos:
        import hibrido as HB
        esq = HB.esquema()
    problemas, resumen, avisos = {}, {}, {}
    vistos = {"semilla": {}, "uid": {}}             # identidad -> (banco, canción, huella de stems)
    if len(set(nombres)) != len(nombres):
        problemas["(general)"] = ["dos bancos con el mismo nombre de carpeta: sus resultados se mezclarían"]
    for b in a.bancos:
        b = Path(b); nb = b.resolve().name
        try:
            canciones = sorted(d for d in b.iterdir() if d.is_dir() and d.name.startswith("cancion_"))
        except Exception as e:
            problemas.setdefault(str(b), []).append(f"no se puede leer el banco ({e})"); continue
        if not canciones:
            problemas.setdefault(str(b), []).append("banco sin canciones")
        ok = 0
        for d in canciones:
            pr, av = [], []
            # 1. verdad e identidad
            try:
                v = leer_json(d / "verdad.json")
                err = validar_verdad(v)
                pr += err
                if not err:
                    tol = inicios_negativos_tolerados(v)
                    if tol:
                        av.append(f"{tol} notas de la verdad con inicio en [-5 ms, 0): se tratan como 0 (como pruebas/metricas)")
                    if categorias_vacias(v):
                        av.append(f"categorías sin notas: {categorias_vacias(v)}")
                    hu = huella_stems(d)
                    for campo, val in identidad(v).items():
                        previo = vistos[campo].get(val)
                        if previo and previo[:2] != (nb, d.name):
                            mismo_material = (previo[0] != nb and {previo[0], nb} <= autorizados and previo[1] == d.name and previo[2] == hu)
                            if not mismo_material:
                                pr.append(f"{campo} {val!r} repetido: también en {previo[0]}/{previo[1]}")
                        vistos[campo].setdefault(val, (nb, d.name, hu))
            except Exception as e:
                pr.append(f"verdad.json: {type(e).__name__}: {e}")
            # 2. stems
            stems = []
            try:
                stems, _, err_st = clasificar_stems(d / "salida" / "stems")
                pr += err_st
                if not stems:
                    pr.append("sin stems melódicos")
                for p in stems:
                    m = revisar_audio(p)
                    if m:
                        pr.append(f"stem {p.name}: {m}")
            except Exception as e:
                pr.append(f"stems: {type(e).__name__}: {e}")
            # 3. línea base
            try:
                lb = d / "salida" / "linea_base.json"
                pr += revisar_linea_base(lb, {p.stem for p in stems}) if lb.exists() else ["falta linea_base.json"]
            except Exception as e:
                pr.append(f"linea_base.json: {type(e).__name__}: {e}")
            # 4. rasgos
            if a.rasgos:
                try:
                    pr += revisar_npz(d, HB, esq)
                except Exception as e:
                    pr.append(f"h316.npz: {type(e).__name__}: {e}")
            if av:
                avisos[str(d)] = av
            if pr:
                problemas[str(d)] = pr
            else:
                ok += 1
        resumen[nb] = {"canciones": len(canciones), "correctas": ok, "con_problemas": len(canciones) - ok}
        if nb in esperadas and len(canciones) != esperadas[nb]:
            problemas.setdefault(str(b), []).append(f"se esperaban {esperadas[nb]} canciones y hay {len(canciones)}")
    for b in esperadas:
        if b not in nombres:
            problemas.setdefault("(general)", []).append(f"--esperadas menciona el banco {b}, que no se ha revisado")
    salida = {"bancos": resumen, "problemas": problemas, "avisos": avisos, "esquema": esq,
              "misma_particion": sorted(autorizados)}
    codigo = 1 if problemas else 0
    if a.json:
        try:
            Path(a.json).write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as e:
            print(f"ERROR: no se pudo escribir el informe {a.json}: {e}"); codigo = 1
    print(json.dumps({"bancos": resumen, "n_entradas_con_problemas": len(problemas), "n_avisos": len(avisos),
                      "primeros_problemas": dict(list(problemas.items())[:5])}, ensure_ascii=False, indent=1))
    sys.exit(codigo)


if __name__ == "__main__":
    main()
