"""
sistema.py - Rendimiento y mantenimiento de AI MIDI Studio (Fase 5).

  - Detecta con qué se procesa: GPU NVIDIA (CUDA), GPU de Apple (MPS) o CPU, y por qué.
  - Si hay una NVIDIA pero el PyTorch instalado es solo-CPU, permite instalar la versión CUDA
    adecuada al driver en el siguiente arranque (en Windows no se pueden cambiar las DLL en uso).
  - Limpia archivos temporales (zips de exportación, propuestas del asistente, sesiones viejas del
    Synth Designer) y mide cuánto ocupan.
"""
from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

BASE = Path(__file__).resolve().parent
MARCA_CUDA = BASE / ".instalar_cuda"
NVIDIA_SMI = ["nvidia-smi", r"C:\Windows\System32\nvidia-smi.exe",
              r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe"]


def nvidia() -> dict | None:
    """GPU NVIDIA del sistema según el driver (sin cargar PyTorch): nombre, memoria y CUDA máxima del driver."""
    for exe in NVIDIA_SMI:
        if exe != "nvidia-smi" and not Path(exe).exists():
            continue
        try:
            r = subprocess.run([exe], capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.TimeoutExpired):
            continue
        if r.returncode != 0:
            continue
        cuda = re.search(r"CUDA Version:\s*([\d.]+)", r.stdout)
        q = subprocess.run([exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        nombre, mem = (q.stdout.strip().splitlines() or ["NVIDIA,0"])[0].rsplit(",", 1)
        cc = None   # capacidad de cómputo (arquitectura); los drivers viejos no la dan
        c = subprocess.run([exe, "--query-gpu=compute_cap", "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        try:
            cc = float(c.stdout.strip().splitlines()[0])
        except (ValueError, IndexError):
            if re.search(r"RTX\s*50\d0|RTX PRO|B\d{3}", nombre):
                cc = 12.0
        return {"nombre": nombre.strip(), "memoria_gb": round(float(mem) / 1024, 1),
                "cuda_driver": float(cuda.group(1)) if cuda else None, "capacidad": cc, "exe": exe}
    return None


def indice_cuda(cuda_driver: float | None, capacidad: float | None = None) -> str | None:
    """Repositorio de PyTorch compatible con el driver (el driver debe soportar esa versión de CUDA).
    Las RTX serie 50 (Blackwell, capacidad 12.x) solo funcionan con CUDA 12.8 o posterior."""
    if not cuda_driver:
        return None
    minimo = 12.8 if (capacidad or 0) >= 12 else 0
    for v, nombre in ((12.8, "cu128"), (12.6, "cu126"), (12.4, "cu124"), (11.8, "cu118")):
        if cuda_driver >= v and v >= minimo:
            return f"https://download.pytorch.org/whl/{nombre}"
    return None


def gpu_funciona(torch) -> tuple[bool, str]:
    """¿El PyTorch instalado tiene código para esta GPU y de verdad calcula en ella?"""
    try:
        maj, mn = torch.cuda.get_device_capability(0)
        arcos = torch.cuda.get_arch_list()
        if arcos and f"sm_{maj}{mn}" not in arcos and not any(a.startswith(f"sm_{maj}") for a in arcos):
            return False, f"el PyTorch instalado no incluye la arquitectura sm_{maj}{mn} de tu GPU"
        x = torch.ones(256, device="cuda")
        return float((x * 2).sum().item()) == 512.0, ""
    except Exception as e:
        return False, str(e)[:120]


def _mac_chip() -> tuple[str, float]:
    """Nombre del chip (p. ej. "Apple M2 Pro") y memoria unificada en GB."""
    import subprocess
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, timeout=3).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=3).stdout.strip() or 0) / 2 ** 30
        return chip, mem
    except (OSError, ValueError, subprocess.SubprocessError):
        return "", 0.0


def dispositivo() -> dict:
    """Con qué se procesará la separación (Demucs) y por qué."""
    info = {"sistema": f"{platform.system()} {platform.machine()}", "nucleos": os.cpu_count() or 1}
    nv = nvidia() if platform.system() != "Darwin" else None
    info["nvidia"] = nv
    try:
        import torch
        info["torch"] = torch.__version__
        ok_gpu, motivo = gpu_funciona(torch) if torch.cuda.is_available() else (False, "")
        if torch.cuda.is_available() and not ok_gpu:
            info["gpu_incompatible"] = motivo
        if torch.cuda.is_available() and ok_gpu:
            p = torch.cuda.get_device_properties(0)
            info.update(tipo="cuda", nombre=p.name, memoria_gb=round(p.total_memory / 2 ** 30, 1),
                        texto=f"GPU NVIDIA {p.name} ({p.total_memory / 2 ** 30:.0f} GB)")
            if p.total_memory < 3.5 * 2 ** 30:
                info["aviso"] = "Tu GPU tiene poca memoria: si se queda corta, la separación sigue en la CPU automáticamente."
            return info
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            chip, mem = _mac_chip()
            info.update(tipo="mps", nombre=chip or "Apple Silicon",
                        texto=f"GPU de Apple (Metal){' · ' + chip if chip else ''}{f' · {mem:.0f} GB' if mem else ''}")
            if mem and mem <= 8.5:
                info["aviso"] = ("Tu Mac tiene 8 GB de memoria: convierte una canción cada vez y cierra apps pesadas "
                                 "(FL Studio, navegador con muchas pestañas) mientras separa los instrumentos.")
            return info
    except Exception as e:  # sin PyTorch todavía (primera instalación)
        info["torch"] = None
        info["error_torch"] = str(e)[:200]
    info.update(tipo="cpu", nombre=platform.processor() or "CPU", texto=f"CPU ({info['nucleos']} núcleos)")
    if nv:
        idx = indice_cuda(nv["cuda_driver"], nv.get("capacidad"))
        if idx and info.get("gpu_incompatible"):     # p. ej. RTX 5070 con un PyTorch CUDA 12.4
            info["mejorable"] = True
            info["aviso"] = (f"Tu {nv['nombre']} no funciona con el PyTorch instalado ({info['gpu_incompatible']}). "
                             f"Actívala: el próximo arranque instalará la versión correcta (unos 2,5 GB).")
        elif idx and info.get("torch") and "+cu" not in info["torch"]:     # PyTorch de PyPI/CPU: no usa la GPU
            info["mejorable"] = True
            info["aviso"] = (f"Tienes una {nv['nombre']} pero el PyTorch instalado no la usa. Actívala: el próximo "
                             f"arranque descargará la versión con CUDA (unos 2,5 GB, varios minutos).")
        elif idx and "+cu" in str(info.get("torch")):
            info["aviso"] = (f"PyTorch con CUDA está instalado pero la {nv['nombre']} no responde: actualiza el driver de "
                             f"NVIDIA y reinicia el ordenador. Mientras, se usa la CPU.")
        elif not idx:
            extra = " (las RTX serie 50 necesitan un driver con CUDA 12.8 o más, versión 570 o posterior)" \
                if (nv.get("capacidad") or 0) >= 12 else ""
            info["aviso"] = (f"Tu {nv['nombre']} tiene un driver antiguo (CUDA {nv['cuda_driver']}){extra}. "
                             f"Actualiza el driver de NVIDIA para poder usarla.")
    if MARCA_CUDA.exists():
        info["pendiente"] = True
    return info


def pedir_cuda() -> dict:
    nv = nvidia()
    idx = indice_cuda(nv["cuda_driver"], nv.get("capacidad")) if nv else None
    if not idx:
        return {"ok": False, "error": "No se encontró una GPU NVIDIA con un driver compatible."}
    MARCA_CUDA.write_text(idx)
    return {"ok": True, "indice": idx}


def instalar_cuda_si_pedido():
    """Se llama al arrancar, ANTES de importar PyTorch."""
    if not MARCA_CUDA.exists():
        return
    idx = MARCA_CUDA.read_text().strip()
    py = sys.executable.replace("pythonw.exe", "python.exe")
    print(f"Instalando PyTorch con aceleración NVIDIA desde {idx} (puede tardar varios minutos)...", flush=True)
    r = subprocess.run([py, "-m", "pip", "install", "--force-reinstall", "--no-deps", "torch", "torchaudio",
                        "--index-url", idx], capture_output=True, text=True)
    print(r.stdout[-1500:], r.stderr[-1500:], flush=True)
    if r.returncode == 0:   # dependencias nuevas que pudiera necesitar (sin tocar las ya fijadas)
        r2 = subprocess.run([py, "-m", "pip", "install", "torch", "torchaudio", "--index-url", idx,
                             "--extra-index-url", "https://pypi.org/simple"], capture_output=True, text=True)
        print(r2.stdout[-800:], r2.stderr[-800:], flush=True)
    else:
        print("No se pudo instalar PyTorch con CUDA; se sigue usando la CPU.", flush=True)
    MARCA_CUDA.unlink(missing_ok=True)


# ----------------------------------------------------------------------------- limpieza
def _tam(p: Path) -> int:
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


def temporales(proyectos: Path, edad_export=1800, edad_prop=86400, edad_synth=14 * 86400):
    """Lista (ruta, bytes) de lo que se puede borrar sin perder nada del usuario."""
    ahora = time.time()
    res = []
    if not proyectos.exists():
        return res
    for c in proyectos.iterdir():
        if not c.is_dir():
            continue
        if c.name == "_synth":
            for s in c.iterdir():
                if s.is_dir() and ahora - s.stat().st_mtime > edad_synth:
                    res.append((s, _tam(s)))
                elif s.is_file() and s.name.startswith("subida"):
                    res.append((s, _tam(s)))
            continue
        sal = c / "salida"
        exp = sal / "exportar"
        if exp.is_dir():
            for f in exp.iterdir():
                if ahora - f.stat().st_mtime > edad_export:
                    res.append((f, _tam(f)))
        fl = sal / "fl_studio"
        if fl.is_dir() and ahora - fl.stat().st_mtime > edad_export:
            res.append((fl, _tam(fl)))
        asis = sal / "asistente"
        if asis.is_dir():
            for f in asis.glob("propuesta_*.json"):
                if ahora - f.stat().st_mtime > edad_prop:
                    res.append((f, _tam(f)))
    return res


def limpiar(proyectos: Path, **k) -> dict:
    borrados, libre = 0, 0
    for p, b in temporales(proyectos, **k):
        try:
            shutil.rmtree(p) if p.is_dir() else p.unlink()
            borrados += 1
            libre += b
        except OSError:
            pass
    return {"borrados": borrados, "liberado_mb": round(libre / 2 ** 20, 1)}


def uso(proyectos: Path) -> dict:
    total = _tam(proyectos) if proyectos.exists() else 0
    tmp = sum(b for _, b in temporales(proyectos, edad_export=0, edad_prop=0))
    libre = shutil.disk_usage(proyectos if proyectos.exists() else BASE).free
    return {"proyectos_mb": round(total / 2 ** 20), "temporales_mb": round(tmp / 2 ** 20), "disco_libre_gb": round(libre / 2 ** 30, 1)}


# ----------------------------------------------------------------------------- librerías dañadas
MARCA_REPARAR = BASE / ".reparar_librerias"
# módulo que se prueba -> paquete de pip que lo contiene
MODULOS = {"numpy": "numpy", "scipy.signal": "scipy", "sklearn.utils": "scikit-learn", "sklearn.ensemble": "scikit-learn",
           "joblib": "joblib", "librosa": "librosa", "numba": "numba", "llvmlite": "llvmlite", "soundfile": "soundfile",
           "resampy": "resampy", "pretty_midi": "pretty_midi", "mido": "mido", "mir_eval": "mir_eval", "flask": "flask",
           "music21": "music21", "onnxruntime": "onnxruntime", "pedalboard": "pedalboard", "torch": "torch",
           "torchaudio": "torchaudio", "demucs": "demucs", "basic_pitch": "basic-pitch"}
_SONDA = """
import importlib, json, sys
fallos = {}
for m in sys.argv[1:]:
    try:
        importlib.import_module(m)
    except BaseException as e:
        fallos[m] = f"{type(e).__name__}: {e}"[:300]
print(json.dumps(fallos))
"""


def comprobar_librerias(py: str | None = None, modulos=None) -> dict:
    """Importa cada librería en un PROCESO APARTE (así este proceso no deja archivos bloqueados en Windows).
    Devuelve {modulo: error} de las que fallan."""
    import json
    py = py or sys.executable.replace("pythonw.exe", "python.exe")
    r = subprocess.run([py, "-c", _SONDA, *(modulos or MODULOS)], capture_output=True, text=True, timeout=600)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {"(prueba)": (r.stderr or "no se pudo ejecutar la comprobación")[-300:]}


def fijadas(req: Path | None = None) -> dict:
    """{paquete: versión} de las líneas 'paquete==versión' de requirements.txt."""
    req = Path(req or BASE / "requirements.txt")
    out = {}
    if req.exists():
        for linea in req.read_text().splitlines():
            linea = linea.split("#")[0].strip()
            if "==" in linea:
                p, v = (x.strip() for x in linea.split("==", 1))
                out[p] = v
    return out


def _version_fijada(paquete: str) -> str | None:
    f = {k.lower(): v for k, v in fijadas().items()}
    if paquete.lower() in f:
        return f[paquete.lower()]
    try:
        from importlib import metadata
        return metadata.version(paquete)
    except Exception:  # noqa: BLE001 - metadatos rotos o inexistentes
        return None


_VERSIONES = """
import json, sys
from importlib import metadata
out = {}
for p in sys.argv[1:]:
    try:
        out[p] = metadata.version(p)
    except Exception:
        out[p] = None
print(json.dumps(out))
"""


def versiones_instaladas(py: str, paquetes) -> dict:
    import json
    r = subprocess.run([py, "-c", _VERSIONES, *paquetes], capture_output=True, text=True, timeout=120)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {}


def reparar_librerias(py: str | None = None, registro=print, req: Path | None = None) -> dict:
    """1) Devuelve a su versión fijada cualquier librería que se haya movido (p. ej. NumPy 2.5 cuando numba
       necesita <= 2.3); 2) reinstala las que no se pueden importar. Todas las instalaciones van con un archivo de
       RESTRICCIONES (pip -c) con las versiones fijadas, así pip nunca sube una dependencia fijada.
    PyTorch no se reinstala aquí (es enorme y depende de la GPU): solo se informa."""
    import tempfile
    py = py or sys.executable.replace("pythonw.exe", "python.exe")
    pins = fijadas(req)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as t:
        t.write("\n".join(f"{p}=={v}" for p, v in pins.items()) + "\n")
        restr = t.name

    def pip(*args):
        r = subprocess.run([py, "-m", "pip", "install", "--no-cache-dir", "-c", restr, *args], capture_output=True, text=True)
        registro(f"pip install {' '.join(args)} -> {r.returncode} {r.stderr[-400:]}")
        return r.returncode == 0
    try:
        inst = versiones_instaladas(py, list(pins))
        movidas = {p: v for p, v in pins.items() if inst.get(p) != v}
        reparadas = []
        if movidas:
            registro(f"Versiones distintas de las fijadas: {movidas}")
            if pip(*[f"{p}=={v}" for p, v in movidas.items()]):
                reparadas += [f"{p}=={v}" for p, v in movidas.items()]
        fallos = comprobar_librerias(py)
        if fallos:
            registro(f"Librerías que no cargan: {fallos}")
            paquetes = sorted({MODULOS.get(m, m) for m in fallos} - {"torch", "torchaudio"})
            for p in paquetes:
                v = _version_fijada(p)
                objetivo = f"{p}=={v}" if v else p
                # 3.er intento: si al paquete le falta su archivo RECORD, pip no puede desinstalarlo ("uninstall-no-
                # record-file"); --ignore-installed escribe encima sin desinstalar (y --no-deps no toca nada más)
                for extra in (["--force-reinstall", "--no-deps"], ["--ignore-installed", "--no-deps"], ["--force-reinstall"]):
                    if pip(*extra, objetivo) and not comprobar_librerias(py, [m for m in fallos if MODULOS.get(m, m) == p]):
                        reparadas.append(objetivo)
                        break
        restantes = comprobar_librerias(py)
        return {"ok": not restantes, "reparadas": reparadas, "fallos": restantes}
    finally:
        Path(restr).unlink(missing_ok=True)


def reparar_si_hace_falta(registro=print) -> dict | None:
    """Al arrancar: si una conversión falló por una librería (o es la primera vez con este requirements), comprueba
    y repara ANTES de importar nada pesado en este proceso."""
    import hashlib
    req = BASE / "requirements.txt"
    huella = hashlib.sha256(req.read_bytes()).hexdigest() if req.exists() else ""
    marca_ok = BASE / ".librerias_verificadas"
    if not MARCA_REPARAR.exists() and marca_ok.exists() and marca_ok.read_text().strip() == huella:
        return None
    registro("Comprobando que las librerías cargan bien…")
    res = reparar_librerias(registro=registro)
    MARCA_REPARAR.unlink(missing_ok=True)
    if res["ok"]:
        marca_ok.write_text(huella)
    registro(f"Comprobación de librerías: {res}")
    return res


if __name__ == "__main__" and "--reparar-librerias" in sys.argv:
    r = reparar_librerias()
    print(r)
    sys.exit(0 if r["ok"] else 1)
