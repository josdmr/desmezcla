#!/usr/bin/env python3
"""
3.16 · Integridad de los bancos antes de la ejecución oficial. Registra cada problema por canción, sigue con las demás
y termina con código 1 si hay alguno.

Por canción:
  - verdad.json: objeto legible con notas, alturas enteras;
  - stems (salvo batería, sin distinguir mayúsculas): frecuencia y canales válidos, >= 2048 cuadros, todas las muestras
    finitas (leídas por bloques) y no todas cero (no se exige un nivel mínimo: hay stems legítimos muy flojos);
  - linea_base.json: objeto con EXACTAMENTE una entrada por stem; cada entrada {"cat", "bp", "propio"} con listas de
    notas [inicio, fin, altura, velocity] finitas (o "silencio": true con listas vacías), contrato de linea_base.py;
  - con --rasgos: h316.npz vigente (esquema + huellas), claves X/cands/stems/esquema/huellas, X de 2 dimensiones con las
    columnas del esquema y finito, y el mismo número de filas en X, cands y stems.
Por partitura: la semilla y el uid se comprueban POR SEPARADO; ninguno puede aparecer en dos bancos distintos (el
nombre de carpeta no cuenta como identidad: cancion_001 puede repetirse legítimamente).
Con --esperadas banco=N comprueba el número de canciones.

  python verificar_bancos.py banco1 [...] [--rasgos] [--esperadas ajuste=24 ...] [--json informe.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
CLAVES_NPZ = ("X", "cands", "stems", "esquema", "huellas")


def es_bateria(nombre: str) -> bool:
    return nombre.lower().startswith("drums")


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


def nota_valida(n) -> bool:
    return (isinstance(n, list) and len(n) >= 3 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
                                                       for x in n) and n[1] > n[0] and float(n[2]) == int(n[2]))


def revisar_linea_base(lb: Path, stems: set) -> list[str]:
    try:
        d = json.loads(lb.read_text(encoding="utf-8"))
    except Exception as e:
        return [f"linea_base.json ilegible ({e})"]
    if not isinstance(d, dict):
        return ["linea_base.json no es un objeto"]
    out = []
    if set(d) != stems:
        out.append(f"linea_base.json: faltan {sorted(stems - set(d))}, sobran {sorted(set(d) - stems)}")
    for st, x in d.items():
        if not isinstance(x, dict) or not isinstance(x.get("cat"), str) or not isinstance(x.get("bp"), list) or not isinstance(x.get("propio"), list):
            out.append(f"linea_base.json[{st}]: estructura no válida"); continue
        if x.get("silencio") and (x["bp"] or x["propio"]):
            out.append(f"linea_base.json[{st}]: marcado como silencio pero con notas")
        malas = sum(1 for n in x["bp"] + x["propio"] if not nota_valida(n))
        if malas:
            out.append(f"linea_base.json[{st}]: {malas} notas no válidas")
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
            if not np.all(np.isfinite(X)) or not np.all(np.isfinite(C)):
                return ["h316.npz: valores no finitos"]
            stems_wav = {p.stem for p in (d / "salida" / "stems").glob("*.wav")}
            ajenos = {str(s) for s in S} - stems_wav
            if ajenos:
                return [f"h316.npz: candidatas de stems que no existen {sorted(ajenos)}"]
        if not HB.rasgos_vigentes(d, esq):
            return ["h316.npz obsoleto (esquema o huellas de stems/verdad)"]
    except Exception as e:
        return [f"h316.npz ilegible ({e})"]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bancos", nargs="+"); ap.add_argument("--rasgos", action="store_true"); ap.add_argument("--json")
    ap.add_argument("--esperadas", nargs="*", default=[], help="nombre_banco=N")
    a = ap.parse_args()
    import hibrido as HB
    esq = HB.esquema() if a.rasgos else None
    esperadas = {}
    for x in a.esperadas:
        b, n = x.split("=", 1); esperadas[b] = int(n)
    problemas, resumen = {}, {}
    vistos = {"semilla": {}, "uid": {}}
    nombres = [Path(b).resolve().name for b in a.bancos]
    if len(set(nombres)) != len(nombres):
        problemas["(general)"] = ["dos bancos con el mismo nombre de carpeta: sus resultados se mezclarían"]
    for b in a.bancos:
        b = Path(b); nb = b.resolve().name
        try:
            canciones = sorted(d for d in b.iterdir() if d.is_dir() and d.name.startswith("cancion_"))
        except Exception as e:
            problemas.setdefault(str(b), []).append(f"no se puede leer el banco ({e})"); continue
        ok = 0
        for d in canciones:
            pr = []
            try:
                v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
                notas = [n for c, x in v["verdad"].items() if not es_bateria(c) for n in x]
                if not notas:
                    pr.append("verdad sin notas")
                if any(not nota_valida(list(n)) for n in notas):
                    pr.append("verdad con notas no válidas")
                for campo in ("semilla", "uid"):
                    val = v.get(campo)
                    if val is not None:
                        clave = str(val)
                        if clave in vistos[campo] and vistos[campo][clave] != nb:
                            pr.append(f"{campo} {clave} también está en el banco {vistos[campo][clave]}")
                        vistos[campo].setdefault(clave, nb)
                stems = sorted(p for p in (d / "salida" / "stems").glob("*.wav") if not es_bateria(p.stem))
                if not stems:
                    pr.append("sin stems")
                for p in stems:
                    m = revisar_audio(p)
                    if m:
                        pr.append(f"stem {p.name}: {m}")
                lb = d / "salida" / "linea_base.json"
                pr += revisar_linea_base(lb, {p.stem for p in stems}) if lb.exists() else ["falta linea_base.json"]
                if a.rasgos:
                    pr += revisar_npz(d, HB, esq)
            except Exception as e:
                pr.append(f"error al revisar ({type(e).__name__}: {e})")
            if pr:
                problemas[str(d)] = pr
            else:
                ok += 1
        resumen[nb] = {"canciones": len(canciones), "correctas": ok, "con_problemas": len(canciones) - ok}
        if nb in esperadas and len(canciones) != esperadas[nb]:
            problemas.setdefault(str(b), []).append(f"se esperaban {esperadas[nb]} canciones y hay {len(canciones)}")
    salida = {"bancos": resumen, "problemas": problemas, "esquema": esq}
    if a.json:
        try:
            Path(a.json).write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as e:
            print("no se pudo escribir el informe:", e)
    print(json.dumps({"bancos": resumen, "n_canciones_con_problemas": len(problemas),
                      "primeros": dict(list(problemas.items())[:5])}, ensure_ascii=False, indent=1))
    sys.exit(1 if problemas else 0)


if __name__ == "__main__":
    main()
