#!/usr/bin/env python3
"""
3.16 · Integridad de los bancos antes de la ejecución oficial. Registra cada problema por canción, sigue con las demás
y termina con código 1 si hay alguno (también si no puede escribir el informe pedido).

Contratos (comun_316.py): verdad.json, notas, linea_base.json, batería = exactamente «drums».
Por canción:
  - verdad.json válido (objeto, categorías conocidas, listas, notas finitas, inicio < fin, alturas 0..127);
  - stems .wav (en minúsculas: el resto del proyecto solo lee «*.wav»; un «.WAV» se señala porque se ignoraría),
    sin batería: frecuencia y canales válidos, >= 2048 cuadros, muestras finitas (por bloques) y no todas cero;
  - linea_base.json: objeto con EXACTAMENTE una entrada por stem; «silencio», si está, es booleano; un stem en
    silencio no tiene notas; notas de 4 campos válidas;
  - con --rasgos: h316.npz vigente, claves, dimensiones, filas iguales en X/cands/stems, valores finitos, stems como
    cadenas no vacías y existentes, candidatas con inicio >= 0, fin > inicio y altura 0..127.
Identidad de las partituras: semilla y uid por separado; no pueden estar vacíos; no pueden repetirse en dos canciones
(ni del mismo banco ni de bancos distintos), salvo con --misma-particion, que solo admite la repetición ENTRE bancos
listados (p. ej. las dos verdades del mismo audio del piloto). El nombre de carpeta no es identidad.

  python verificar_bancos.py banco1 [...] [--rasgos] [--esperadas banco=N ...] [--misma-particion] [--json informe.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comun_316 import error_nota, es_bateria, inicios_negativos_tolerados, leer_json, validar_verdad  # noqa: E402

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
        if not isinstance(x, dict) or not isinstance(x.get("cat"), str) or not isinstance(x.get("bp"), list) or not isinstance(x.get("propio"), list):
            out.append(f"linea_base.json[{st}]: estructura no válida"); continue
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
            if not np.all(np.isfinite(X)) or not np.all(np.isfinite(C)):
                return ["h316.npz: valores no finitos"]
            if S.dtype.kind != "U" or any(str(s).strip() == "" for s in S):
                return ["h316.npz: stems que no son cadenas o están vacíos"]
            if len(C) and (np.any(C[:, 0] < 0) or np.any(C[:, 1] <= C[:, 0]) or np.any(C[:, 2] != np.round(C[:, 2]))
                           or np.any((C[:, 2] < 0) | (C[:, 2] > 127))):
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
    ap.add_argument("--misma-particion", action="store_true",
                    help="los bancos son representaciones del MISMO material (p. ej. dos verdades del piloto)")
    a = ap.parse_args()
    esperadas = parse_esperadas(a.esperadas, ap)
    import hibrido as HB
    esq = HB.esquema() if a.rasgos else None
    problemas, resumen, avisos = {}, {}, {}
    vistos = {"semilla": {}, "uid": {}}             # identidad -> (banco, canción)
    nombres = [Path(b).resolve().name for b in a.bancos]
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
            pr = []
            try:
                v = leer_json(d / "verdad.json")
                pr += validar_verdad(v)
                tol = inicios_negativos_tolerados(v)
                if tol:
                    avisos[str(d)] = f"{tol} notas de la verdad con inicio en [-5 ms, 0): se tratan como 0 (como pruebas/metricas)"
                for campo in ("semilla", "uid"):
                    if isinstance(v, dict) and v.get(campo) not in (None, "") and not isinstance(v.get(campo), bool):
                        clave = str(v[campo])
                        previo = vistos[campo].get(clave)
                        if previo and previo != (nb, d.name):
                            entre_bancos = previo[0] != nb
                            if not (entre_bancos and a.misma_particion):
                                pr.append(f"{campo} {clave} repetido: también en {previo[0]}/{previo[1]}")
                        vistos[campo].setdefault(clave, (nb, d.name))
                mayus = [p.name for p in (d / "salida" / "stems").glob("*") if p.suffix == ".WAV"]
                if mayus:
                    pr.append(f"stems con extensión en mayúsculas (el proyecto los ignoraría): {mayus}")
                todos = sorted((d / "salida" / "stems").glob("*.wav"))
                raras = [p.name for p in todos if p.stem.lower().startswith("drums") and not es_bateria(p.stem)]
                if raras:
                    pr.append(f"stems de batería con nombre no estándar: {raras}")
                stems = [p for p in todos if not es_bateria(p.stem)]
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
    for b in esperadas:
        if b not in nombres:
            problemas.setdefault("(general)", []).append(f"--esperadas menciona el banco {b}, que no se ha revisado")
    salida = {"bancos": resumen, "problemas": problemas, "avisos": avisos, "esquema": esq}
    if a.json:
        try:
            Path(a.json).write_text(json.dumps(salida, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as e:
            problemas.setdefault("(general)", []).append(f"no se pudo escribir el informe {a.json}: {e}")
    print(json.dumps({"bancos": resumen, "n_entradas_con_problemas": len(problemas), "avisos": avisos,
                      "primeros": dict(list(problemas.items())[:5])}, ensure_ascii=False, indent=1))
    sys.exit(1 if problemas else 0)


if __name__ == "__main__":
    main()
