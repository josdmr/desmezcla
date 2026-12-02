#!/usr/bin/env python3
"""
3.16 · Tiempo y memoria de los tres sistemas sobre EXACTAMENTE los mismos stems. Cada medida es un proceso nuevo
(ninguna vuelta es «caliente» en memoria; solo pueden cambiar las cachés del sistema operativo). Se repite
--repeticiones veces (mínimo 1; 3 para el informe oficial) con el orden de los sistemas barajado de forma reproducible
(semilla); se informa la mediana y el rango, y la 1.ª medición de cada sistema se marca como «primera_medicion».

Alcance de cada sistema (lo mismo que hacen linea_base.py e hibrido.py):
  basic_pitch   ia_a_midi.transcribir_melodico en cada stem
  propio        linea_base.propio: transcriptor.entradas (incluye la inferencia de Basic Pitch que usa como entrada) +
                red + decodificación + rango + monofonía
  hibrido       hibrido.rasgos_cancion (combinador.lecturas = Basic Pitch + propio, candidatas, rasgos) + validador
                congelado + decidir
Stems: no silenciosos (ia_a_midi.es_silencio) y sin batería (comun_316.es_bateria); instrumento con hibrido.cat_de,
la misma regla que linea_base.py e hibrido.py. Se comprueba que los tres sistemas procesan la misma lista de stems.

Tiempos (time.perf_counter):
  observado_s          medido por el proceso padre alrededor de todo el subproceso (arranque del intérprete incluido)
  total_hijo_s         dentro del hijo, desde su primera línea (incluye importar módulos)
  preparacion_s        descubrir stems y, en el híbrido, copiarlos a una carpeta temporal
  inferencia_s         trabajo del sistema (en el híbrido: lecturas + candidatas + rasgos)
  carga_datos_s, carga_modelo_s, validador_s, decidir_s   solo híbrido, por separado; decision_total_s = su suma
  pipeline_total_s     coste completo de la tubería: inferencia_s (+ decision_total_s en el híbrido); es la cifra para
                       comparar sistemas. Ojo: «propio» INCLUYE Basic Pitch (alcance en el informe), no son tres
                       modelos independientes
Cada hijo importa SOLO los módulos de su sistema; el informe guarda cuáles de los otros quedaron cargados.
El informe incluye el entorno (Python, SO, arquitectura, procesador, versiones de numpy/torch/basic-pitch/joblib/...)
y la huella del modelo (SHA-256, tamaño, fecha, esquema, umbrales), que se comprueba igual al terminar.
Memoria: PICO de memoria residente del hijo. Windows: psutil peak_wset; Linux: resource ru_maxrss (KB); macOS:
ru_maxrss (bytes). Si no hay forma de obtener el pico, None con el motivo: nunca se usa la memoria actual como pico.
VRAM: este contenedor no tiene GPU; se informa «no disponible», nunca 0.
Minutos de audio (contrato): mezcla.wav o <nombre_de_la_carpeta>.wav/.mp3 en la carpeta de la canción; si no, el
stem PROCESADO más largo (no silencioso, sin batería), marcado como APROXIMACIÓN; se dice cuál se usó. Si hay varios audios candidatos ambiguos
en la carpeta, se detiene en lugar de elegir uno.
Las canciones se identifican por <banco>/<canción> para que dos «cancion_001» de bancos distintos no se pisen.

  python rendimiento.py --modelo validador.joblib cancion1 [...] --json rendimiento.json [--repeticiones 3]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parents[1]
SISTEMAS = ("basic_pitch", "propio", "hibrido")
CAMPOS_TIEMPO = ("observado_s", "total_hijo_s", "preparacion_s", "inferencia_s", "carga_datos_s", "carga_modelo_s",
                 "validador_s", "decidir_s", "decision_total_s", "pipeline_total_s", "memoria_pico_MB")
ALCANCE = {"basic_pitch": "Basic Pitch de producción en cada stem",
           "propio": "tubería propia COMPLETA: incluye la inferencia de Basic Pitch que usa como entrada",
           "hibrido": "Basic Pitch + propio (lecturas), candidatas, rasgos H316, validador congelado y decisión"}
CATS = ("bass", "piano", "guitar", "vocals", "other")


def categoria_de(stem: str) -> str:
    """La misma regla que hibrido.cat_de y linea_base.cat_de (bass_2 -> bass), sin importar esos módulos."""
    b = stem.split("_")[0]
    return b if b in CATS else "other"


def huella_modelo(ruta: Path) -> dict:
    import hashlib
    import joblib
    h = hashlib.sha256(ruta.read_bytes()).hexdigest()
    M = joblib.load(ruta)
    st = ruta.stat()
    return {"ruta": str(ruta), "sha256": h, "bytes": st.st_size, "modificado": st.st_mtime, "esquema": M.get("esquema"),
            "u_alta": M.get("u_alta"), "u_baja": M.get("u_baja")}


def entorno() -> dict:
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version(), "so": platform.platform(), "arquitectura": platform.machine(),
           "procesador": platform.processor() or "no informado"}
    for paquete in ("numpy", "torch", "basic-pitch", "joblib", "onnxruntime", "scikit-learn", "librosa"):
        try:
            out[paquete] = md.version(paquete)
        except Exception:
            out[paquete] = None
    return out


def extraer_resultado(stdout: str) -> dict:
    lineas = [x for x in stdout.splitlines() if x.startswith("@@RESULTADO@@")]
    if len(lineas) != 1:
        raise RuntimeError(f"el subproceso devolvió {len(lineas)} resultados (se esperaba 1)")
    return json.loads(lineas[0][len("@@RESULTADO@@"):])


def metodo_unico(ms: list[dict]) -> str:
    metodos = {m.get("memoria_metodo") for m in ms}
    if len(metodos) != 1:
        raise ValueError(f"la memoria se midió con métodos distintos en un mismo sistema: {sorted(map(str, metodos))}")
    return metodos.pop()


def fila_sistema(sis: str, ms: list[dict], mins: float, aproximada: bool) -> dict:
    fila = resumir_mediciones(ms)
    fila["alcance"] = ALCANCE[sis]
    fila["pipeline_s_por_minuto_audio"] = round(fila["pipeline_total_s"]["mediana"] / mins, 3)
    fila["por_minuto_es_aproximado"] = aproximada
    fila["memoria_metodo"] = metodo_unico(ms)
    fila["vram"] = "no disponible (sin GPU en este entorno)"
    fila["mediciones"] = ms
    return fila

HIJO = r'''
import time
T0 = time.perf_counter()
import sys, json, shutil, tempfile, platform
from pathlib import Path
sys.path.insert(0, %(raiz)r); sys.path.insert(0, %(aqui)r)
sistema, d, modelo = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
# solo se importa lo que necesita el sistema medido (su coste de importación sí cuenta, el de los demás no)
import ia_a_midi
from comun_316 import es_bateria
from rendimiento import memoria_pico_mb, categoria_de
if sistema == "propio":
    from linea_base import propio
elif sistema == "hibrido":
    import hibrido as HB, joblib, numpy as np

med = {}
tmp = None
try:
    t = time.perf_counter()
    stems = [p for p in sorted((d / "salida" / "stems").glob("*.wav")) if not es_bateria(p.stem) and not ia_a_midi.es_silencio(p)]
    med["stems"] = [p.name for p in stems]
    if sistema == "hibrido":
        tmp = tempfile.TemporaryDirectory(prefix="rend316_"); raiz = Path(tmp.name)
        (raiz / "salida" / "stems").mkdir(parents=True)
        for p in stems: shutil.copy(p, raiz / "salida" / "stems" / p.name)
        shutil.copy(d / "verdad.json", raiz / "verdad.json")
    med["preparacion_s"] = time.perf_counter() - t
    t = time.perf_counter()
    if sistema == "basic_pitch":
        for p in stems: ia_a_midi.transcribir_melodico(p, categoria_de(p.stem), 1.0)
    elif sistema == "propio":
        for p in stems: propio(p, categoria_de(p.stem))
    else:
        HB.rasgos_cancion(raiz, forzar=True)
    med["inferencia_s"] = time.perf_counter() - t
    if sistema == "hibrido":
        t = time.perf_counter()
        with np.load(raiz / "salida" / "h316.npz", allow_pickle=False) as z:
            X, C, S = z["X"], z["cands"], z["stems"]
        med["carga_datos_s"] = time.perf_counter() - t; t = time.perf_counter()
        M = joblib.load(modelo)
        med["carga_modelo_s"] = time.perf_counter() - t; t = time.perf_counter()
        p_ = M["modelo"].predict_proba(X)[:, 1] if len(X) else np.zeros(0)
        med["validador_s"] = time.perf_counter() - t; t = time.perf_counter()
        HB.decidir(C, S, p_, M["u_alta"], M["u_baja"], X)
        med["decidir_s"] = time.perf_counter() - t
        med["decision_total_s"] = med["carga_datos_s"] + med["carga_modelo_s"] + med["validador_s"] + med["decidir_s"]
    med["pipeline_total_s"] = med["inferencia_s"] + med.get("decision_total_s", 0.0)
finally:
    if tmp is not None:
        tmp.cleanup()
med["total_hijo_s"] = time.perf_counter() - T0
med["memoria_pico_MB"], med["memoria_metodo"] = memoria_pico_mb()
med["modulos_otros_sistemas_cargados"] = sorted(m for m in ("hibrido", "linea_base", "combinador") if m in sys.modules)
print("@@RESULTADO@@" + json.dumps(med))
'''


def memoria_pico_mb(sistema_op=None):
    """(pico en MB, método) o (None, motivo). Nunca devuelve la memoria ACTUAL como si fuera el pico."""
    import platform
    so = sistema_op or platform.system()
    if so == "Windows":
        try:
            import psutil
            pico = getattr(psutil.Process().memory_info(), "peak_wset", None)
            return (pico / 2**20, "psutil.peak_wset") if pico else (None, "psutil sin peak_wset")
        except ImportError:
            return None, "psutil no instalado (necesario en Windows)"
    try:
        import resource
    except ImportError:
        return None, "sin módulo resource"
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return (r / 2**20, "ru_maxrss (bytes, macOS)") if so == "Darwin" else (r / 1024, "ru_maxrss (KB, Linux)")


def minutos_audio(d: Path):
    """Duración en minutos y de dónde sale (ver contrato en el encabezado)."""
    import soundfile as sf
    if (d / "mezcla.wav").exists():
        candidatos = [d / "mezcla.wav"]
    else:
        candidatos = [p for p in (d / f"{d.name}.wav", d / f"{d.name}.mp3") if p.exists()]
        if len(candidatos) > 1:
            raise ValueError(f"{d}: varios audios originales posibles {candidatos}: contrato ambiguo")
    for f in candidatos:
        dur = sf.info(str(f)).duration
        if not (math.isfinite(dur) and dur > 0):
            raise ValueError(f"{f}: duración no válida")
        return dur / 60, f.name, False
    sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(RAIZ))
    import ia_a_midi
    from comun_316 import es_bateria
    durs = [(sf.info(str(p)).duration, p.name) for p in sorted((d / "salida" / "stems").glob("*.wav"))
            if not es_bateria(p.stem) and not ia_a_midi.es_silencio(p)]
    if not durs:
        raise ValueError(f"{d}: sin audio original ni stems procesables para medir la duración")
    dur, nombre = max(durs)
    if not (math.isfinite(dur) and dur > 0):
        raise ValueError(f"{d}: duración no válida")
    return dur / 60, f"stem procesado más largo: {nombre} (aproximación)", True


def ordenes(repeticiones: int, semilla: int):
    rng = random.Random(semilla)
    out = []
    for _ in range(repeticiones):
        o = list(SISTEMAS); rng.shuffle(o); out.append(o)
    return out


def resumir_mediciones(ms: list[dict]) -> dict:
    fila = {}
    for c in CAMPOS_TIEMPO:
        v = [m[c] for m in ms if isinstance(m.get(c), (int, float)) and math.isfinite(m[c])]
        if v:
            fila[c] = {"mediana": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3), "n": len(v)}
        elif any(c in m for m in ms):
            fila[c] = None
    return fila


def comprobar_mismos_stems(stems_por_sistema: dict):
    distintos = {tuple(v) for v in stems_por_sistema.values()}
    if len(distintos) != 1:
        raise ValueError(f"los sistemas no procesaron los mismos stems: {stems_por_sistema}")
    return list(next(iter(distintos)))


def stems_procesables(d: Path) -> list[str]:
    sys.path.insert(0, str(AQUI)); sys.path.insert(0, str(RAIZ))
    import ia_a_midi
    from comun_316 import es_bateria
    return [p.name for p in sorted((d / "salida" / "stems").glob("*.wav")) if not es_bateria(p.stem) and not ia_a_midi.es_silencio(p)]


def medir_cancion(d: Path, modelo: str, repeticiones: int, semilla: int, codigo: str) -> dict:
    if not stems_procesables(d):
        raise ValueError(f"{d}: ningún stem procesable (todos en silencio o de batería): no hay nada que medir")
    mins, fuente, aproximada = minutos_audio(d)
    crudo = {s: [] for s in SISTEMAS}
    stems = {}
    for vuelta, orden in enumerate(ordenes(repeticiones, semilla)):
        for sis in orden:
            t = time.perf_counter()
            r = subprocess.run([sys.executable, "-c", codigo, sis, str(d), modelo], capture_output=True, text=True)
            observado = time.perf_counter() - t
            if r.returncode:
                raise RuntimeError(f"{d.name}/{sis} (vuelta {vuelta}): {r.stderr[-1500:]}")
            m = extraer_resultado(r.stdout)
            m["observado_s"] = observado; m["vuelta"] = vuelta; m["primera_medicion"] = len(crudo[sis]) == 0
            stems[f"{sis}#{vuelta}"] = m.pop("stems")
            crudo[sis].append(m)
    lista = comprobar_mismos_stems(stems)
    resumen = {sis: fila_sistema(sis, ms, mins, aproximada) for sis, ms in crudo.items()}
    return {"minutos_audio": round(mins, 4), "duracion_de": fuente, "duracion_aproximada": aproximada, "stems": lista,
            "n_stems": len(lista), "repeticiones": repeticiones,
            "ordenes": ordenes(repeticiones, semilla), "sistemas": resumen}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("canciones", nargs="+"); ap.add_argument("--modelo", required=True); ap.add_argument("--json", required=True)
    ap.add_argument("--repeticiones", type=int, default=3); ap.add_argument("--semilla", type=int, default=316)
    a = ap.parse_args()
    if a.repeticiones < 1:
        ap.error("--repeticiones debe ser >= 1 (3 para el informe oficial)")
    if not Path(a.modelo).is_file():
        ap.error(f"no existe el modelo {a.modelo}")
    for d in a.canciones:
        if not (Path(d) / "salida" / "stems").is_dir():
            ap.error(f"{d} no tiene salida/stems")
    codigo = HIJO % {"raiz": str(RAIZ), "aqui": str(AQUI)}
    modelo_antes = huella_modelo(Path(a.modelo))
    res = {"_metadatos": {"entorno": entorno(), "modelo": modelo_antes, "repeticiones": a.repeticiones, "semilla": a.semilla}}
    for d in a.canciones:
        d = Path(d); clave = f"{d.resolve().parent.name}/{d.name}"
        if clave in res:
            ap.error(f"canción repetida: {clave}")
        res[clave] = medir_cancion(d, a.modelo, a.repeticiones, a.semilla, codigo)
        print(clave, {s: (v["pipeline_total_s"]["mediana"], (v.get("memoria_pico_MB") or {}).get("mediana")) for s, v in res[clave]["sistemas"].items()}, flush=True)
    if huella_modelo(Path(a.modelo))["sha256"] != modelo_antes["sha256"]:
        raise RuntimeError("el modelo cambió durante la medición: resultados no comparables")
    Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
