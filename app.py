#!/usr/bin/env python3
"""
Desmezcla - interfaz local para convertir música a MIDI.

Arranca un servidor en tu computadora (http://127.0.0.1:5173) y abre el navegador.
Nada se sube a internet: las canciones y los MIDI se quedan en tu disco.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from pathlib import Path

from flask import Flask, abort, jsonify, request, send_file, send_from_directory

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import utf8_windows  # noqa: E402,F401 - en Windows: texto siempre en UTF-8 (símbolos ♯ ♭, acentos)

# Sin consola (Windows: pythonw / Desmezcla.exe) no hay stdout: todo va a un archivo de registro
if sys.stdout is None or sys.stderr is None:
    _log = open(Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "Desmezcla" / "desmezcla.log", "a",
                encoding="utf-8", buffering=1) if os.name == "nt" else open(BASE / "desmezcla.log", "a", buffering=1)
    sys.stdout = sys.stdout or _log
    sys.stderr = sys.stderr or _log

PUERTO = int(os.environ.get("DESMEZCLA_PUERTO", "5173"))


def carpeta_proyectos() -> Path:
    if os.environ.get("DESMEZCLA_PROYECTOS"):
        p = Path(os.environ["DESMEZCLA_PROYECTOS"])
    elif (Path.home() / "Music").is_dir():
        p = Path.home() / "Music" / "Desmezcla"
    else:
        p = BASE / "proyectos"
    p.mkdir(parents=True, exist_ok=True)
    return p


PROYECTOS = carpeta_proyectos()
EXT_AUDIO = {".mp3", ".wav", ".flac", ".m4a", ".aac", ".ogg", ".aiff", ".aif", ".opus"}

app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 500 * 1024 * 1024

trabajos: dict[str, dict] = {}
cola = threading.Lock()  # una conversión a la vez (Demucs usa mucha memoria)


def nombre_seguro(nombre: str) -> str:
    base = re.sub(r"[^\w\-. áéíóúñÁÉÍÓÚÑ]", "_", nombre).strip(" ._") or "cancion"
    return base[:80]


def leer_meta(carpeta: Path) -> dict | None:
    m = carpeta / "proyecto.json"
    if not m.exists():
        return None
    try:
        return json.loads(m.read_text())
    except Exception:
        return None


def guardar_meta(carpeta: Path, meta: dict):
    (carpeta / "proyecto.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))


CATEGORIAS = {"vocals": "Voz", "piano": "Piano", "guitar": "Guitarra", "bass": "Bajo", "drums": "Batería",
              "other": "Otros"}
PALABRAS = [("drums", ["drum", "bateria", "batería", "perc", "kick", "snare", "hat", "beat"]),
            ("bass", ["bass", "bajo", "808", "sub"]),
            ("vocals", ["vocal", "voz", "voice", "vox", "coro", "choir", "lead vocal", "backing"]),
            ("piano", ["piano", "keys", "teclado", "rhodes", "epiano"]),
            ("guitar", ["guitar", "guitarra", "gtr"])]


def adivinar_categoria(nombre: str) -> str:
    n = nombre.lower()
    for cat, palabras in PALABRAS:
        if any(w in n for w in palabras):
            return cat
    return "other"


def preparar_stems(carpeta: Path, subidos: list[dict], progreso) -> tuple[Path, Path]:
    """Convierte los stems subidos a WAV, les pone clave por instrumento y crea la mezcla."""
    import numpy as np
    import soundfile as sf
    import librosa
    destino = carpeta / "stems_subidos"
    destino.mkdir(exist_ok=True)
    nombres, cuenta, señales = {}, {}, []
    comun = os.path.commonprefix([st["nombre"] for st in subidos]) if len(subidos) > 1 else ""
    for k, st in enumerate(subidos):
        progreso(0.02 + 0.2 * k / max(1, len(subidos)), f"Leyendo {st['nombre']}...")
        y, _ = librosa.load(str(carpeta / "subidos" / st["archivo"]), sr=44100, mono=False)
        if y.ndim == 1:
            y = np.stack([y, y])
        cat = st["categoria"] if st["categoria"] in CATEGORIAS else "other"
        cuenta[cat] = cuenta.get(cat, 0) + 1
        clave = cat if cuenta[cat] == 1 else f"{cat}_{cuenta[cat]}"
        sf.write(str(destino / f"{clave}.wav"), y.T, 44100, subtype="PCM_16")
        propio = st["nombre"][len(comun):].strip(" _-()[].") if comun else st["nombre"]
        nombres[clave] = (propio or CATEGORIAS[cat])[:40]
        señales.append(y)
    (destino / "stems.json").write_text(json.dumps(nombres, ensure_ascii=False))
    largo = max(x.shape[1] for x in señales)
    mezcla = sum(np.pad(x, ((0, 0), (0, largo - x.shape[1]))) for x in señales)
    mezcla = mezcla / (np.abs(mezcla).max() + 1e-9) * 0.9
    ruta_mezcla = carpeta / "mezcla.wav"
    sf.write(str(ruta_mezcla), mezcla.T, 44100, subtype="PCM_16")
    return destino, ruta_mezcla


def ejecutar(id_: str, carpeta: Path, audio: Path, opciones: dict):
    trabajo = trabajos[id_]
    meta = leer_meta(carpeta)

    class Cancelado(BaseException):   # BaseException: atraviesa los "except Exception" de los pasos opcionales
        pass

    def progreso(frac, msg):
        if trabajo.get("cancelar"):
            raise Cancelado()
        trabajo["progreso"] = frac
        trabajo["mensaje"] = msg
        trabajo["registro"].append(msg)

    try:
        trabajo["mensaje"] = "En cola: empieza cuando termine la conversión anterior..."
        while not cola.acquire(timeout=0.5):        # en cola: se puede cancelar mientras espera
            if trabajo.get("cancelar"):
                raise Cancelado()
        try:
            if trabajo.get("cancelar"):
                raise Cancelado()
            trabajo["estado"] = "procesando"
            progreso(0.01, "Cargando modelos...")
            from ia_a_midi import convertir
            stems_dir, perfil = None, "mezcla"
            if opciones.get("stems"):
                stems_dir, mezcla = preparar_stems(carpeta, opciones["stems"], progreso)
                perfil = "limpio"
                if audio is None:
                    audio = mezcla
                    meta["audio"] = mezcla.name
            convertir(
                audio, carpeta / "salida",
                max_timbres=int(opciones.get("max_timbres", 1)),
                sensibilidad=float(opciones.get("sensibilidad", 1.0)),
                stems_existentes=stems_dir,
                progreso=progreso, perfil=perfil,
                transcriptor=opciones.get("transcriptor", "auto"),
                objetivo=opciones.get("objetivo", "notas"),
                estilo=opciones.get("estilo", "general"),
            )
            meta["objetivo"] = opciones.get("objetivo", "notas")
            meta["estilo"] = opciones.get("estilo", "general")
        finally:
            cola.release()
        meta["estado"] = "listo"
        trabajo["estado"] = "listo"
    except Cancelado:
        trabajo["estado"] = "cancelado"
        trabajo["mensaje"] = "Conversión cancelada."
        shutil.rmtree(carpeta, ignore_errors=True)       # no deja una canción a medias
        return
    except Exception as e:
        traceback.print_exc()
        meta["estado"] = "error"
        texto = f"{e.__class__.__name__}: {e}"
        if "urlopen" in texto or "URLError" in texto or "ConnectionError" in texto:
            texto = ("No se pudo descargar el modelo de separación. La primera conversión necesita "
                     "internet (unos 200 MB); después funciona sin conexión.")
        elif "out of memory" in texto.lower() or isinstance(e, MemoryError):
            texto = "Se acabó la memoria. Cierra otras apps o prueba con una canción más corta."
        elif isinstance(e, ImportError) or "DLL load failed" in texto:
            # librería instalada a medias: se repara sola en el próximo arranque (antes de cargarla)
            try:
                import sistema
                sistema.MARCA_REPARAR.write_text(texto)
            except OSError:
                pass
            texto = (f"Una librería está dañada o incompleta ({texto}). Cierra AI MIDI Studio (botón Salir) y "
                     "vuelve a abrirla: al arrancar se reparará sola (1-3 minutos) y podrás convertir de nuevo.")
        meta["error"] = texto
        trabajo["estado"] = "error"
        trabajo["mensaje"] = meta["error"]
    guardar_meta(carpeta, meta)


# --------------------------------------------------------------------------- rutas
@app.get("/")
def inicio():
    return send_from_directory(BASE / "static", "index.html")


@app.post("/api/convertir")
def api_convertir():
    f = request.files.get("audio")
    stems = [x for x in request.files.getlist("stems") if x and x.filename]
    if (not f or not f.filename) and not stems:
        return jsonify(error="No llegó ningún archivo."), 400
    for x in ([f] if f and f.filename else []) + stems:
        ext = Path(x.filename).suffix.lower()
        if ext not in EXT_AUDIO:
            return jsonify(error=f"{x.filename}: el formato {ext or '(sin extensión)'} no es audio compatible. "
                                 "Usa mp3, wav, flac, m4a, aac, ogg o aiff."), 400
    if len(stems) > 16:
        return jsonify(error="Sube como máximo 16 stems."), 400

    id_ = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
    carpeta = PROYECTOS / id_
    carpeta.mkdir(parents=True)
    opciones = {
        "max_timbres": max(1, min(6, int(request.form.get("max_timbres", 1)))),
        "sensibilidad": max(0.5, min(1.6, float(request.form.get("sensibilidad", 1.0)))),
        "transcriptor": request.form.get("transcriptor") if request.form.get("transcriptor") in ("ia", "clasico", "combinado") else "auto",
        "objetivo": "sonido" if request.form.get("objetivo") == "sonido" else "notas",
        "estilo": "electronica" if request.form.get("estilo") == "electronica" else "general",
    }
    audio = None
    if f and f.filename:
        nombre = nombre_seguro(Path(f.filename).stem)
        audio = carpeta / f"{nombre}{Path(f.filename).suffix.lower()}"
        f.save(audio)
    if stems:
        cats = request.form.getlist("categorias")
        (carpeta / "subidos").mkdir()
        lista = []
        for k, x in enumerate(stems):
            arch = f"{k:02d}{Path(x.filename).suffix.lower()}"
            x.save(carpeta / "subidos" / arch)
            nom = nombre_seguro(Path(x.filename).stem)
            cat = cats[k] if k < len(cats) and cats[k] in CATEGORIAS else adivinar_categoria(nom)
            lista.append({"archivo": arch, "nombre": nom, "categoria": cat})
        opciones["stems"] = lista
        comun = os.path.commonprefix([Path(x.filename).stem for x in stems]).strip(" -_([.")
        if request.form.get("nombre"):
            nombre = nombre_seguro(request.form["nombre"])
        elif not audio:
            nombre = nombre_seguro(comun) if len(comun) >= 3 and len(stems) > 1 else "Stems " + time.strftime("%d-%m %H.%M")
    guardar_meta(carpeta, {"id": id_, "nombre": nombre, "audio": audio.name if audio else "mezcla.wav",
                           "creado": time.time(), "estado": "procesando", "opciones": opciones,
                           "tipo": "stems" if stems else "mezcla"})
    trabajos[id_] = {"estado": "en_cola", "progreso": 0.0, "mensaje": "En cola...", "registro": []}
    threading.Thread(target=ejecutar, args=(id_, carpeta, audio, opciones), daemon=True).start()
    return jsonify(id=id_)


ultimo_latido = time.time()


@app.post("/api/latido")
def api_latido():
    global ultimo_latido
    ultimo_latido = time.time()
    return jsonify(ok=True)


@app.post("/api/salir")
def api_salir():
    """Cierra la app (el servidor local)."""
    if any(t.get("estado") in ("en_cola", "procesando") for t in trabajos.values()):
        return jsonify(error="Hay una conversión en marcha. Espera a que termine para salir."), 409
    threading.Timer(0.5, lambda: os._exit(0)).start()
    return jsonify(ok=True)


def preparar_app_mac():
    """Mac: crea/actualiza "AI MIDI Studio.app" junto a la app (también tras una actualización)."""
    if sys.platform != "darwin":
        return
    try:
        import mac_app
        mac_app.escribir(BASE)
        for c in BASE.glob("*.command"):
            c.chmod(0o755)
    except OSError:
        traceback.print_exc()


def desinstalador() -> Path | None:
    """Ruta del desinstalador de esta instalación (Windows: junto a Desmezcla.exe; Mac: en la carpeta de la app)."""
    if sys.platform.startswith("win"):
        r = BASE.parent / "desinstalar.ps1"
    elif sys.platform == "darwin":
        r = BASE / "desinstalar_mac.command"
    else:
        return None
    return r if r.is_file() else None


def registrar_desinstalador_windows():
    """Windows: quien instaló antes de 3.15.3 y actualizó desde la app no tenía entrada en «Aplicaciones instaladas»
    ni acceso «Desinstalar Desmezcla»: se crea la entrada (solo para este usuario) si falta."""
    des = desinstalador()
    if not sys.platform.startswith("win") or des is None or not (BASE.parent / "Desmezcla.exe").is_file():
        return
    try:
        import winreg
        ruta = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\Desmezcla"
        exe = str(BASE.parent / "Desmezcla.exe")
        with winreg.CreateKey(winreg.HKEY_CURRENT_USER, ruta) as k:
            for nombre, valor in (("DisplayName", "Desmezcla"), ("DisplayVersion", version_actual()), ("Publisher", "Desmezcla"),
                                  ("DisplayIcon", exe + ",0"), ("InstallLocation", str(BASE.parent)),
                                  ("UninstallString", f'powershell.exe -NoProfile -ExecutionPolicy Bypass -File "{des}"')):
                winreg.SetValueEx(k, nombre, 0, winreg.REG_SZ, valor)
            for nombre in ("NoModify", "NoRepair"):
                winreg.SetValueEx(k, nombre, 0, winreg.REG_DWORD, 1)
    except OSError:
        traceback.print_exc()


@app.post("/api/desinstalar")
def api_desinstalar():
    """Abre el desinstalador (que pide confirmación) y cierra la app para que pueda borrar sus archivos."""
    if any(t.get("estado") in ("en_cola", "procesando") for t in trabajos.values()):
        return jsonify(error="Hay una conversión en marcha. Espera a que termine para desinstalar."), 409
    des = desinstalador()
    if des is None:
        return jsonify(error="Esta instalación no tiene desinstalador (¿la ejecutas desde el código fuente?). "
                             "Basta con borrar la carpeta del programa."), 404
    import subprocess
    if sys.platform.startswith("win"):
        flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden",
                          "-File", str(des)], creationflags=flags, close_fds=True, cwd=os.environ.get("TEMP"))
    else:
        des.chmod(0o755)
        subprocess.Popen(["open", "-a", "Terminal", str(des)], start_new_session=True)
    threading.Timer(1.0, lambda: os._exit(0)).start()
    return jsonify(ok=True)


def vigilar_inactividad():
    """Sin ventana de consola, el servidor se cierra solo si nadie tiene la app abierta (20 min)."""
    while True:
        time.sleep(60)
        ocupado = any(t.get("estado") in ("en_cola", "procesando") for t in trabajos.values())
        if not ocupado and time.time() - ultimo_latido > 20 * 60:
            os._exit(0)


@app.get("/api/trabajo/<id_>")
def api_trabajo(id_):
    t = trabajos.get(id_)
    if not t:
        meta = leer_meta(PROYECTOS / id_) if (PROYECTOS / id_).is_dir() else None
        if not meta:
            abort(404)
        estado = meta.get("estado", "error")
        if estado == "procesando":  # el servidor se cerró a mitad
            estado = "error"
            meta["error"] = "La conversión se interrumpió (se cerró la app). Vuelve a subir la canción."
        return jsonify(estado=estado, progreso=1.0, mensaje=meta.get("error", ""), registro=[])
    return jsonify(t)


@app.get("/api/proyectos")
def api_proyectos():
    lista = []
    for c in sorted(PROYECTOS.iterdir(), reverse=True):
        meta = leer_meta(c) if c.is_dir() else None
        if not meta:
            continue
        if meta.get("estado") == "procesando" and c.name not in trabajos:
            meta["estado"] = "error"
        r = c / "salida" / "resumen.json"
        if r.exists() and meta.get("estado") == "listo":
            try:
                res = json.loads(r.read_text())
                meta["tempo"] = res.get("tempo")
                meta["duracion"] = res.get("duracion")
                meta["n_pistas"] = len(res.get("pistas", []))
            except Exception:
                pass
        lista.append(meta)
    return jsonify(lista)


@app.get("/api/proyecto/<id_>")
def api_proyecto(id_):
    carpeta = PROYECTOS / id_
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    r = carpeta / "salida" / "resumen.json"
    if not meta or not r.exists():
        abort(404)
    res = json.loads(r.read_text())
    sal = carpeta / "salida"
    res["id"] = id_
    res["nombre"] = meta["nombre"]
    res["objetivo"] = meta.get("objetivo", "notas")
    res["audio_url"] = f"/archivos/{id_}/{meta['audio']}"
    res["midi_url"] = f"/archivos/{id_}/salida/{Path(res['midi']).name}"
    res["stems"] = {
        st: {"audio": f"/archivos/{id_}/salida/stems/{st}.wav" if (sal / "stems" / f"{st}.wav").exists() else None,
             "midi": f"/archivos/{id_}/salida/por_stem/{st}.mid" if (sal / "por_stem" / f"{st}.mid").exists() else None}
        for st in res.get("stems", {})
    }
    res.pop("midi", None)
    c = sal / "correccion.json"
    if c.exists():
        corr = json.loads(c.read_text())
        corr.pop("midi", None)
        m = next((sal / "corregido").glob("*.mid"), None)
        corr["midi_url"] = f"/archivos/{id_}/salida/corregido/{m.name}" if m else None
        res["correccion"] = corr
    e = sal / "edicion.json"
    if e.exists():
        ed = json.loads(e.read_text())
        m = next((sal / "editado").glob("*.mid"), None)
        ed["midi_url"] = f"/archivos/{id_}/salida/editado/{m.name}" if m else None
        res["edicion"] = {"pistas": ed["pistas"], "midi_url": ed["midi_url"], "guardado": ed.get("guardado")}
    si = sal / "sonidos" / "sonidos.json"
    if si.exists():
        idx = json.loads(si.read_text())
        for ent in idx["pistas"]:
            for m in ent["muestras"]:
                m["url"] = f"/archivos/{id_}/salida/sonidos/{m['archivo']}"
        res["sonidos"] = idx
    oj = sal / "onda.json"
    if not oj.exists():
        try:
            import numpy as np
            import librosa
            y_, _ = librosa.load(str(carpeta / meta["audio"]), sr=8000, mono=True)
            n = 1600
            trozos = np.array_split(np.abs(y_), n)
            picos = np.array([t.max() if t.size else 0 for t in trozos])
            picos = picos / (picos.max() + 1e-9)
            oj.write_text(json.dumps([round(float(x), 3) for x in picos]))
        except Exception:
            traceback.print_exc()
    if oj.exists():
        res["onda"] = json.loads(oj.read_text())
    ha = sal / "asistente" / "historial.json"
    res["asistente"] = json.loads(ha.read_text()) if ha.exists() else []
    ej = sal / "escucha" / "escucha.json"
    if ej.exists():
        esc = json.loads(ej.read_text())
        if esc.get("audio"):
            esc["audio_url"] = f"/archivos/{id_}/salida/{esc['audio']}?v={int(ej.stat().st_mtime)}"
        res["escucha"] = esc
    sj = sal / "secciones.json"
    if not sj.exists():
        try:
            import estructura
            with cola:
                estructura.detectar(sal, carpeta / meta["audio"])
        except Exception:
            traceback.print_exc()
    if sj.exists():
        res["secciones"] = json.loads(sj.read_text())
    res["versiones"] = {}
    for ver in ("autocorregido", "sonido", "expresion"):
        vj = sal / f"{ver}.json"
        if vj.exists():
            try:
                vd = json.loads(vj.read_text())
                mid = Path(vd.get("midi", ""))
                res["versiones"][ver] = {"pistas": vd["pistas"], "resumen": vd.get("resumen", {}), "segundos": vd.get("segundos"),
                                         "aviso": vd.get("aviso"),
                                         "midi_url": f"/archivos/{id_}/salida/{ver}/{mid.name}" if mid.name else None}
            except (ValueError, KeyError):
                pass
    pj = sal / "partes.json"
    if pj.exists():
        try:
            pd = json.loads(pj.read_text())
            if pd.get("montado") and (sal / "edicion.json").exists():
                res["partes"] = {"arreglo": pd.get("arreglo", []), "montado": pd["montado"], "largo": pd.get("largo", 4)}
        except (ValueError, KeyError):
            pass
    res["tipo"] = meta.get("tipo", "mezcla")
    res["perfil"] = res.get("perfil", "mezcla")
    return jsonify(res)


def escribir_midi(pistas: list[dict], tempo: float, ruta: Path, programas_por_pista=False):
    """MIDI multipista (un único escritor para toda la app: exportar.escribir, con pista de tempo,
    960 ticks por negra y notas iguales solapadas resueltas). programas_por_pista: el programa de cada
    pista = su número (para «Cancion completa.sf2»)."""
    import exportar
    if programas_por_pista:
        pistas = [p if p["bateria"] else {**p, "programa": i % 128} for i, p in enumerate(pistas)]
    return exportar.escribir(pistas, tempo, Path(ruta), formato=1, nombre=Path(ruta).stem)


@app.post("/api/guardar/<id_>")
def api_guardar(id_):
    """Guarda la versión editada a mano."""
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "resumen.json").exists():
        abort(404)
    pedido = request.get_json(silent=True) or {}
    notas = pedido.get("pistas")
    base = json.loads(((sal / "edicion.json") if (sal / "edicion.json").exists() else (sal / "correccion.json")
                       if (sal / "correccion.json").exists() else (sal / "resumen.json")).read_text())
    if not isinstance(notas, list) or len(notas) != len(base["pistas"]):
        return jsonify(error="La edición no coincide con las pistas del proyecto. Recarga la página."), 400
    pistas = []
    for p, ns in zip(base["pistas"], notas):
        limpias = []
        for n in ns:
            try:
                s_, e_, pt, v = float(n[0]), float(n[1]), int(n[2]), int(n[3])
                c_ = None if len(n) < 5 or n[4] is None else max(0.0, min(1.0, float(n[4])))
            except (TypeError, ValueError, IndexError):
                continue
            if e_ > s_ >= 0 and 0 <= pt <= 127:
                limpias.append(([round(s_, 4), round(e_, 4), pt, max(1, min(127, v))], c_))
        limpias.sort(key=lambda x: x[0])
        q = {k: v for k, v in p.items() if k not in ("origen", "confianza")}
        pistas.append({**q, "notas": [x[0] for x in limpias], "confianza": [x[1] for x in limpias]})
    res = json.loads((sal / "resumen.json").read_text())
    ruta = escribir_midi(pistas, res["tempo"], sal / "editado" / f"{meta['nombre']} (editado).mid")
    (sal / "edicion.json").write_text(json.dumps({"pistas": pistas, "midi": str(ruta), "guardado": time.time()},
                                                  ensure_ascii=False))
    aprender_de_edicion(id_, sal, pistas)
    return api_proyecto(id_)


def aprender_de_edicion(id_, sal, pistas):
    """La IA aprende de tus correcciones de notas (en segundo plano, no retrasa el guardado)."""
    if not aprend().ajustes().get("aprender_ediciones", True):
        return

    def tarea():
        try:
            aprend().añadir_edicion(id_, sal, pistas)
        except Exception:
            traceback.print_exc()
    threading.Thread(target=tarea, daemon=True).start()


@app.delete("/api/guardar/<id_>")
def api_descartar(id_):
    sal = PROYECTOS / id_ / "salida"
    if not sal.is_dir():
        abort(404)
    (sal / "edicion.json").unlink(missing_ok=True)
    shutil.rmtree(sal / "editado", ignore_errors=True)
    return api_proyecto(id_)


@app.post("/api/secciones/<id_>")
def api_secciones(id_):
    """Guarda las secciones editadas a mano, o las vuelve a detectar con {"detectar": true}."""
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "resumen.json").exists():
        abort(404)
    pedido = request.get_json(silent=True) or {}
    import estructura
    if pedido.get("detectar"):
        params = {"usar_tipos": True, "unir_iguales": False} if pedido.get("modo") == "ia" else None
        with cola:
            estructura.detectar(sal, carpeta / meta["audio"], params=params)
        return api_proyecto(id_)
    actual = json.loads((sal / "secciones.json").read_text())
    compases = actual["compases"]
    nuevas = []
    for x in pedido.get("secciones", []):
        try:
            ini, fin = float(x["inicio"]), float(x["fin"])
        except (KeyError, TypeError, ValueError):
            continue
        if fin - ini < 0.2:
            continue
        nombre = str(x.get("nombre") or "Sección")[:40].strip() or "Sección"
        tipo = str(x.get("tipo") or nombre.split(" ")[0])[:20]
        ci = 1 + min(range(len(compases)), key=lambda k: abs(compases[k] - ini))
        cf = min(range(len(compases)), key=lambda k: abs(compases[k] - fin))
        nuevas.append({"nombre": nombre, "tipo": tipo, "letra": str(x.get("letra") or "?")[:2],
                       "color": str(x.get("color") or "#7A8BA8")[:9], "inicio": round(ini, 3), "fin": round(fin, 3),
                       "compas_inicio": ci, "compas_fin": max(ci, cf), "energia": float(x.get("energia") or 0),
                       "suenan": x.get("suenan") or []})
    if not nuevas:
        return jsonify(error="No hay secciones válidas para guardar."), 400
    nuevas.sort(key=lambda x: x["inicio"])
    actual.update(secciones=nuevas, automatico=False)
    (sal / "secciones.json").write_text(json.dumps(actual, ensure_ascii=False, indent=1))
    return api_proyecto(id_)


@app.post("/api/sonidos/<id_>")
def api_sonidos(id_):
    sal = PROYECTOS / id_ / "salida"
    if not (sal / "resumen.json").exists():
        abort(404)
    import sonidos
    with cola:
        sonidos.extraer(sal)
    return api_proyecto(id_)


LEEME_FL = """CÓMO ABRIR ESTA CANCIÓN EN FL STUDIO
====================================

OPCIÓN 0 (EXPERIMENTAL): el proyecto .flp
  En "0 - Proyecto FL Studio (experimental)" hay un .flp con un canal Sampler por cada sonido
  sacado de la canción, un pattern por parte e instrumento y el Playlist ya ordenado, con
  marcadores. Ábrelo con doble clic. Si FL no encuentra los samples, elige la carpeta
  "Samples" que está al lado. Si FL no lo abre, usa la opción A (siempre funciona).

Hecho con AI MIDI Studio (Desmezcla). Versión del MIDI: {version}. Tempo: {tempo:.2f} BPM.
El MIDI completo lleva el tempo, el compás, la tonalidad y un marcador por cada parte.

CARPETAS
  1 - MIDI ......................... el MIDI completo y uno por instrumento
  2 - Instrumentos SoundFont ....... un .sf2 por instrumento, hecho con SUS PROPIOS sonidos
  3 - SFZ y samples ................ los mismos sonidos en .wav + .sfz (Kontakt, Sforzando, etc.)
  4 - Bateria one-shots ............ cada golpe de batería en .wav (bombo, caja, hi-hat...)
  5 - Stems de audio ............... el audio separado de cada instrumento
  6 - Presets de sintetizador ...... presets .vital aproximados (AI Synth Designer), si los hay
  7 - Instrumentos completos ....... UNA CARPETA POR INSTRUMENTO con todo junto: su MIDI, sus
                                     sonidos (.sf2, .sfz y samples .wav), su preset Vital con el sonido
                                     ORIGINAL y (si lo creaste) el preset reconstruido

GLIDE Y VIBRATO: los deslizamientos (portamento) y el vibrato de bajos y sintes van en el MIDI como pitch bend.
  Si una pista desliza más de 2 semitonos, su MIDI pide un rango de pitch bend de ±12 (mensaje RPN estándar).
  Los presets de Vital ya vienen con ese rango. En otros plugins de FL, si el glide suena corto, pon en el canal
  (Channel settings > «Pitch bend range» o el rango del plugin) 12 semitonos.

OPCIÓN A: rápida, todo con los sonidos originales
  1. Pon el tempo del proyecto de FL en {tempo:.2f} BPM (clic derecho en el tempo > Type in value).
  2. Arrastra "1 - MIDI/{nombre}.mid" al Channel Rack (o File > Import > MIDI file).
     Marca "Start new project" si te lo pregunta. FL crea un canal por instrumento.
  3. En cada canal: clic derecho > Replace > Fruity Soundfont Player.
     Dentro del plugin, abre la carpeta "2 - Instrumentos SoundFont" y carga el .sf2
     con el mismo número y nombre que el canal (01_Voz_1.sf2 para "Voz 1", etc.).
  4. La batería: carga su .sf2 igual, o usa FPC y arrastra los .wav de "4 - Bateria one-shots"
     a los pads (bombo = nota 36, caja = 38, hi-hat cerrado = 42, abierto = 46, plato = 49).

OPCIÓN V: cada instrumento en Vital con SU SONIDO ORIGINAL (lo más parecido a la canción)
  1. Abre la carpeta del instrumento en "7 - Instrumentos completos".
  2. Añade Vital a un canal (Channel Rack > + > Vital) y ARRASTRA el archivo
     "<instrumento> (Vital, sonido original).vital" encima de la ventana de Vital
     (o menú de presets de Vital > Import Preset).
     El preset lleva dentro la grabación real de la canción en el oscilador SAMPLE, afinada
     a su nota: con Vital puedes cambiarle filtro, envolvente, efectos, etc.
  3. Arrastra el .mid de esa carpeta a ese canal.
  FL no permite dejar el preset ya cargado dentro de Vital desde fuera: este paso de arrastrar
  es necesario una vez por instrumento (después guarda tu proyecto de FL y queda guardado).
  Lejos de la nota de la muestra el timbre cambia (se transpone); para todo el rango el .sf2
  multimuestra (OPCIÓN A) es más fiel.

OPCIÓN C: un instrumento con su preset de sintetizador (Vital, gratuito)
  1. Abre la carpeta del instrumento en "7 - Instrumentos completos".
  2. Añade el plugin Vital a un canal y, en Vital, abre el menú de presets > Import / Open y elige
     "<instrumento> (preset).vital" (necesita Vital 1.5 o posterior).
  3. Arrastra el .mid de esa carpeta a ese canal: las notas suenan con el preset.
  El preset es una APROXIMACIÓN del sonido (no el preset original de la canción): compara con el
  "(preset, referencia).wav" y con los samples, y quédate con lo que suene más parecido.

OPCIÓN B: un solo plugin para toda la canción
  1. Arrastra "1 - MIDI/{nombre} (SoundFont).mid".
  2. En cada canal usa Fruity Soundfont Player con "2 - Instrumentos SoundFont/Cancion completa.sf2".
     El número de programa (Patch) de cada canal ya apunta a su instrumento.

STEMS DE AUDIO
  Arrastra los .wav de "5 - Stems de audio" al Playlist, al inicio (compás 1). Sirven para
  comparar con el MIDI o para mezclar el audio original con tus nuevos sonidos.

NOTAS
  - Los sonidos se recortaron de los stems de la canción: suenan como el original, pero son
    muestras (no un instrumento completo). Las notas muy largas de sonidos que se apagan
    (piano, guitarra) duran lo que dura la muestra.
  - Los MIDI mantienen los tiempos exactos de la canción (sin cuantizar). Si quieres que encajen
    en la cuadrícula, en el Piano Roll de FL usa Tools > Quick quantize.
"""


def recortar(pistas: list[dict], ini: float, fin: float) -> list[dict]:
    """Notas que empiezan dentro de [ini, fin), movidas para que la sección empiece en 0."""
    out = []
    for p in pistas:
        notas = []
        for n in p["notas"]:
            if ini - 0.02 <= n[0] < fin - 0.02:
                s_ = max(0.0, n[0] - ini)
                e_ = min(n[1], fin) - ini
                if e_ > s_:
                    notas.append([round(s_, 4), round(e_, 4), n[2], n[3]])
        out.append({**p, "notas": notas})
    return out


def poner_marcadores(ruta: Path, secciones: list[dict]):
    """Añade marcadores con el nombre de cada sección (FL los muestra en el Playlist)."""
    import mido
    mf = mido.MidiFile(str(ruta))
    pista0 = mf.tracks[0]
    tempo = 500000
    for m in pista0:
        if m.type == "set_tempo":
            tempo = m.tempo
            break
    eventos, t = [], 0
    for m in pista0:
        t += m.time
        eventos.append((t, m))
    for sec in secciones:
        tick = int(round(mido.second2tick(sec["inicio"], mf.ticks_per_beat, tempo)))
        eventos.append((tick, mido.MetaMessage("marker", text=sec["nombre"])))
    eventos.sort(key=lambda x: (x[0], x[1].type != "set_tempo", x[1].type == "end_of_track"))
    fin_pista = [e for e in eventos if e[1].type == "end_of_track"]
    eventos = [e for e in eventos if e[1].type != "end_of_track"]
    nueva, prev = mido.MidiTrack(), 0
    for tick, m in eventos:
        nueva.append(m.copy(time=tick - prev))
        prev = tick
    nueva.append(mido.MetaMessage("end_of_track", time=max(0, (fin_pista[0][0] - prev) if fin_pista else 0)))
    mf.tracks[0] = nueva
    mf.save(str(ruta))


def tabla_secciones(secciones: list[dict], tempo: float = 120.0) -> str:
    if not secciones:
        return ""
    compas_fl = 4 * 60 / tempo  # duración de un compás 4/4 en FL con el tempo del proyecto
    def pos_fl(t):
        c = t / compas_fl
        barra = int(c) + 1
        tiempo = int(round((c - int(c)) * 4)) + 1
        if tiempo > 4:
            barra, tiempo = barra + 1, 1
        return f"{barra}" + (f" (tiempo {tiempo})" if tiempo > 1 else "")
    filas = ["", "PARTES DE LA CANCIÓN (para armar el Playlist)",
             "=============================================", "",
             f"  Posición = compás del Playlist de FL con el tempo del proyecto ({tempo:.1f} BPM).",
             "  Si la parte no empieza justo en el tiempo 1, quita el imán (Snap: none) al colocarla.", "",
             "  Nº  Sección              Empieza    Posición en FL          Duración",
             "  --  -------------------  ---------  ----------------------  --------"]
    for k, s_ in enumerate(secciones):
        dur = s_["fin"] - s_["inicio"]
        filas.append(f"  {k + 1:>2}  {s_['nombre'][:19]:19}  {int(s_['inicio'] // 60)}:{s_['inicio'] % 60:05.2f}   "
                     f"{pos_fl(s_['inicio']):22}  {int(dur // 60)}:{dur % 60:04.1f}")
    filas += ["",
              "PATTERNS POR SECCIÓN",
              "  En \"1 - MIDI/Secciones\" hay un MIDI por parte que empieza en el compás 1",
              "  (y dentro de cada carpeta, uno por instrumento).",
              "  1. Abre primero el MIDI completo (Opción A) para tener los canales con sus sonidos.",
              "  2. Crea un pattern nuevo por parte (F4) y ponle el nombre de la tabla.",
              "  3. Con ese pattern elegido, abre el Piano Roll de cada canal y usa",
              "     Piano Roll > File > Import MIDI file con el MIDI de ese instrumento en esa parte.",
              "  4. En el Playlist coloca cada pattern en el compás de la tabla.",
              "  Los marcadores del MIDI completo llevan el nombre de cada parte para guiarte.", ""]
    return "\n".join(filas)


def preparar_fl(carpeta: Path, version: str):
    """Datos de la versión elegida, tempo exacto, secciones y desfase para alinear a la rejilla de FL."""
    import numpy as np
    sal = carpeta / "salida"
    archivo = ARCHIVOS_VERSION.get(version,
                                                                                                         "correccion.json")
    if not (sal / archivo).exists():
        archivo, version = "resumen.json", "original"
    datos = json.loads((sal / archivo).read_text())
    res = json.loads((sal / "resumen.json").read_text())
    tempo = float(res["tempo"])
    secciones = []
    if (sal / "secciones.json").exists():
        sj = json.loads((sal / "secciones.json").read_text())
        secciones = sj["secciones"]
        if sj.get("tempo") and (abs(sj["tempo"] - tempo) / tempo < 0.03 or arreglo_partes(sal, version)):
            # montada por partes: el tempo de la rejilla de compases, para que cada frase caiga en su compás
            tempo = round(float(sj["tempo"]), 2)
    desfase = 0.0
    if len(secciones) > 1:
        compas = 240 / tempo
        fases = np.array([(x["inicio"] / compas) % 1 for x in secciones[1:]])
        fase = float(np.angle(np.mean(np.exp(2j * np.pi * fases))) / (2 * np.pi)) % 1
        if 0.06 < fase < 0.94:
            desfase = round((1 - fase) * compas, 4)
    return datos, secciones, tempo, desfase, version


@app.post("/api/flp/<id_>")
def api_flp(id_):
    """Crea el proyecto .flp (experimental) con los sonidos y, si se pide, lo abre en FL Studio."""
    carpeta = PROYECTOS / id_
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    sal = carpeta / "salida"
    if not meta or not (sal / "resumen.json").exists():
        abort(404)
    import flp
    import sonidos
    with cola:
        if not (sal / "sonidos" / "sonidos.json").exists():
            sonidos.extraer(sal)
        datos, secciones, tempo, desfase, version = preparar_fl(carpeta, request.args.get("version", "corregido"))
        ruta = flp.escribir(sal, meta["nombre"], datos, secciones, tempo, desfase, arreglo=arreglo_partes(sal, version))
        info = flp.verificar(ruta)
    abierto = False
    if request.args.get("abrir") == "1":
        try:
            if sys.platform == "darwin":
                abierto = os.system(f'open "{ruta}"') == 0
            elif os.name == "nt":
                os.startfile(ruta)  # type: ignore[attr-defined]
                abierto = True
            else:
                abierto = os.system(f'xdg-open "{ruta}" >/dev/null 2>&1 &') == 0
        except OSError:
            abierto = False
    return jsonify(ok=True, ruta=str(ruta), abierto=abierto, info=info, version=version)


@app.get("/api/exportar-fl/<id_>")
def api_exportar_fl(id_):
    """Paquete para FL Studio: MIDI, SoundFonts con los sonidos del stem, one-shots y stems."""
    import zipfile
    import numpy as np
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "resumen.json").exists():
        abort(404)
    version = request.args.get("version", "corregido")
    archivo = ARCHIVOS_VERSION.get(version,
                                                                                                         "correccion.json")
    if not (sal / archivo).exists():
        archivo, version = "resumen.json", "original"
    import sonidos
    with cola:
        if not (sal / "sonidos" / "sonidos.json").exists():
            sonidos.extraer(sal)
    datos = json.loads((sal / archivo).read_text())
    res = json.loads((sal / "resumen.json").read_text())
    idx = json.loads((sal / "sonidos" / "sonidos.json").read_text())
    nombre = meta["nombre"]
    raiz = f"{nombre} - FL Studio"
    tmp = sal / "exportar"
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    secciones = []
    if (sal / "secciones.json").exists():
        secciones = json.loads((sal / "secciones.json").read_text())["secciones"]
    # alinea la canción a la rejilla de FL: si las partes empiezan a mitad de compás
    # (anacrusa), se añade silencio al principio para que caigan en el tiempo 1
    desfase = 0.0
    if (sal / "secciones.json").exists():
        t_sec = json.loads((sal / "secciones.json").read_text()).get("tempo")
        if t_sec and abs(t_sec - res["tempo"]) / res["tempo"] < 0.03:
            res["tempo"] = round(float(t_sec), 2)   # tempo exacto medido sobre toda la canción
    import exportar
    if request.args.get("compas") in ("4/4", "3/4", "6/8", "2/4"):
        num, den = (int(x) for x in request.args["compas"].split("/"))
        (sal / "compas.json").write_text(json.dumps({"numerador": num, "denominador": den, "origen": "manual", "confianza": 1}))
    with cola:
        compas = exportar.compas_proyecto(sal, carpeta / meta["audio"], float(res["tempo"]))
    compas = (int(compas["numerador"]), int(compas["denominador"]))
    if request.args.get("alinear", "1") == "1":
        desfase = exportar.desfase_compas(secciones, float(res["tempo"]), compas)
    # presets de sintetizador para todas las pistas melódicas (AI Synth Designer), si se pide
    if request.args.get("presets") == "1":
        from synth import servicio
        (PROYECTOS / "_synth").mkdir(exist_ok=True)
        hechos = json.loads((sal / "synth" / "synth.json").read_text()) if (sal / "synth" / "synth.json").exists() else {}
        for i, p in enumerate(datos["pistas"]):
            if p["bateria"] or str(i) in hechos or not p["notas"]:
                continue
            try:
                with cola:
                    servicio.preset_de_pista(sal, PROYECTOS / "_synth", i, p["nombre"], evaluaciones=200)
            except Exception as e:
                print("Sin preset para", p["nombre"], e)
    if desfase:
        mover = lambda t: round(t + desfase, 4)
        datos = {**datos, "pistas": [{**p, "notas": [[mover(n[0]), mover(n[1]), *n[2:]] for n in p["notas"]]}
                                     for p in datos["pistas"]]}
        secciones_fl = [{**x, "inicio": mover(x["inicio"]), "fin": mover(x["fin"])} for x in secciones]
    else:
        secciones_fl = secciones
    ton = json.loads((sal / "correccion.json").read_text()).get("tonalidad") if (sal / "correccion.json").exists() else None
    exportar.escribir(datos["pistas"], res["tempo"], tmp / f"{nombre}.mid", formato=1, compas=compas, tonalidad=ton,
                      secciones=secciones_fl, nombre=nombre)
    escribir_midi(datos["pistas"], res["tempo"], tmp / f"{nombre} (SoundFont).mid", programas_por_pista=True)
    if secciones:
        poner_marcadores(tmp / f"{nombre} (SoundFont).mid", secciones_fl)
    zpath = tmp / f"{raiz}.zip"
    con_sonido = {e["pista"]: e for e in idx["pistas"]}
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(f"{raiz}/LEEME - Como abrir en FL Studio.txt",
                   LEEME_FL.format(version=version, tempo=res["tempo"], nombre=nombre) + tabla_secciones(secciones_fl, res["tempo"])
                   + (f"\nALINEACIÓN\n  Se añadieron {desfase:.2f} s de silencio al principio del MIDI completo y de los\n"
                      f"  stems para que cada parte empiece justo en el tiempo 1 de un compás de FL.\n" if desfase else ""))
        z.write(tmp / f"{nombre}.mid", f"{raiz}/1 - MIDI/{nombre}.mid")
        z.write(tmp / f"{nombre} (SoundFont).mid", f"{raiz}/1 - MIDI/{nombre} (SoundFont).mid")
        for i, p in enumerate(datos["pistas"]):
            ent = con_sonido.get(i)
            base = ent["carpeta"] if ent else f"{i + 1:02d}_{sonidos.slug(p['nombre'])}"
            unico = tmp / f"pista_{i}.mid"
            escribir_midi([p], res["tempo"], unico)
            z.write(unico, f"{raiz}/1 - MIDI/Pistas/{base}.mid")
            if not ent:
                continue
            z.write(sal / "sonidos" / ent["sf2"], f"{raiz}/2 - Instrumentos SoundFont/{ent['sf2']}")
            z.write(sal / "sonidos" / ent["sfz"], f"{raiz}/3 - SFZ y samples/{ent['sfz']}")
            for m in ent["muestras"]:
                z.write(sal / "sonidos" / m["archivo"], f"{raiz}/3 - SFZ y samples/{m['archivo']}")
                if p["bateria"]:
                    z.write(sal / "sonidos" / m["archivo"],
                            f"{raiz}/4 - Bateria one-shots/{m['raiz']} - {Path(m['archivo']).name}")
        # una carpeta por sección: MIDI de la sección (todas las pistas) y uno por instrumento,
        # empezando en el compás 1 para usarlos como patterns
        for k, sec in enumerate(secciones):
            etiqueta = f"{k + 1:02d} - {sonidos.slug(sec['nombre']).replace('_', ' ')}"
            recorte = recortar(datos["pistas"], sec["inicio"] + desfase, sec["fin"] + desfase)
            ruta_sec = tmp / f"sec_{k}.mid"
            escribir_midi(recorte, res["tempo"], ruta_sec)
            z.write(ruta_sec, f"{raiz}/1 - MIDI/Secciones/{etiqueta}.mid")
            for i, p in enumerate(recorte):
                if not p["notas"]:
                    continue
                ent = con_sonido.get(i)
                base = ent["carpeta"] if ent else f"{i + 1:02d}_{sonidos.slug(p['nombre'])}"
                unico = tmp / f"sec_{k}_{i}.mid"
                escribir_midi([p], res["tempo"], unico)
                z.write(unico, f"{raiz}/1 - MIDI/Secciones/{etiqueta}/{base}.mid")
            if request.args.get("stems_secciones") == "1":
                import soundfile as sf_
                for w in sorted((sal / "stems").glob("*.wav")):
                    info = sf_.info(str(w))
                    a, b = int(sec["inicio"] * info.samplerate), int(sec["fin"] * info.samplerate)
                    y, sr_ = sf_.read(str(w), start=a, stop=b)
                    corte = tmp / f"corte_{k}_{w.stem}.wav"
                    sf_.write(str(corte), y, sr_, subtype="PCM_16")
                    z.write(corte, f"{raiz}/5 - Stems de audio/Por seccion/{etiqueta}/{w.stem}.wav",
                            compress_type=zipfile.ZIP_STORED)
                    corte.unlink()
        # montada por partes: un MIDI por frase distinta (las repetidas no se repiten), en el orden de la canción
        arr = arreglo_partes(sal, version)
        if arr:
            hechos = set()
            for a in arr:
                if a["pattern"] in hechos:
                    continue
                hechos.add(a["pattern"])
                recorte = recortar(datos["pistas"], a["inicio"] + desfase, a["fin"] + desfase)
                if not any(p["notas"] for p in recorte):
                    continue
                ruta_p = tmp / f"parte_{a['pattern']}.mid"
                escribir_midi(recorte, res["tempo"], ruta_p)
                etq = f"{len(hechos):02d} - {sonidos.slug(a['seccion']).replace('_', ' ')} - {a['letra']}"
                z.write(ruta_p, f"{raiz}/1 - MIDI/Por partes/{etq}.mid")
        if (sal / "sonidos" / "Cancion completa.sf2").exists():
            z.write(sal / "sonidos" / "Cancion completa.sf2", f"{raiz}/2 - Instrumentos SoundFont/Cancion completa.sf2")
        # presets de sintetizador reconstruidos (AI Synth Designer), si se crearon
        presets = json.loads((sal / "synth" / "synth.json").read_text()) if (sal / "synth" / "synth.json").exists() else {}
        if (sal / "synth").is_dir():
            for w in sorted((sal / "synth").iterdir()):
                if w.suffix in (".vital", ".json", ".wav") and w.name != "synth.json":
                    z.write(w, f"{raiz}/6 - Presets de sintetizador (aproximados)/{w.name}")
        # una carpeta COMPLETA por instrumento: su MIDI + sus sonidos (SF2, SFZ y samples) + su preset
        for i, p in enumerate(datos["pistas"]):
            if not p["notas"]:
                continue
            ent = con_sonido.get(i)
            nom_i = re.sub(r"[\\/:*?\"<>|]+", "-", p["nombre"]).strip() or f"Pista {i + 1}"
            carpeta_i = f"{raiz}/7 - Instrumentos completos/{i + 1:02d} {nom_i}"
            unico = tmp / f"inst_{i}.mid"
            exportar.escribir([p], res["tempo"], unico, formato=1, compas=compas, tonalidad=ton,
                              secciones=secciones_fl, nombre=p["nombre"])
            z.write(unico, f"{carpeta_i}/{nom_i}.mid")
            if ent:
                z.write(sal / "sonidos" / ent["sf2"], f"{carpeta_i}/{ent['sf2']}")
                z.write(sal / "sonidos" / ent["sfz"], f"{carpeta_i}/{ent['sfz']}")
                for m in ent["muestras"]:
                    z.write(sal / "sonidos" / m["archivo"], f"{carpeta_i}/{m['archivo']}")
                for v in (ent.get("secciones") or {}).values():
                    for m in v["muestras"]:
                        if (sal / "sonidos" / m["archivo"]).exists():
                            z.write(sal / "sonidos" / m["archivo"], f"{carpeta_i}/{m['archivo']}")
            pr = presets.get(str(i))
            if pr:
                for ext in (".vital", ".json"):
                    w = sal / "synth" / f"{pr['base']}{ext}"
                    if w.exists():
                        z.write(w, f"{carpeta_i}/{nom_i} (preset){ext}")
                w = sal / "synth" / f"{pr['base']} (reconstruido).wav"
                if w.exists():
                    z.write(w, f"{carpeta_i}/{nom_i} (preset, referencia).wav")
            if ent and not ent.get("bateria"):
                # preset de Vital con la GRABACIÓN ORIGINAL del instrumento en su oscilador Sample
                try:
                    from synth import servicio as sv
                    r_v = sv.vital_original(sal, ent.get("pista", i), p["nombre"], p["notas"], p.get("articulaciones"))
                    if r_v:
                        z.writestr(f"{carpeta_i}/{nom_i} (Vital, sonido original).vital", json.dumps(r_v[0]))
                except Exception:
                    traceback.print_exc()
        try:
            import flp
            datos_f, secs_f, tempo_f, desf_f, v_f = preparar_fl(carpeta, version)
            ruta_flp = flp.escribir(sal, nombre, datos_f, secs_f, tempo_f, desf_f, arreglo=arreglo_partes(sal, v_f))
            z.write(ruta_flp, f"{raiz}/0 - Proyecto FL Studio (experimental)/{ruta_flp.name}")
            for w in sorted((ruta_flp.parent / "Samples").glob("*.wav")):
                z.write(w, f"{raiz}/0 - Proyecto FL Studio (experimental)/Samples/{w.name}")
        except Exception:
            traceback.print_exc()
        if request.args.get("stems", "1") == "1":
            nombres = {}
            sj = carpeta / "stems_subidos" / "stems.json"
            if sj.exists():
                nombres = json.loads(sj.read_text())
            for w in sorted((sal / "stems").glob("*.wav")):
                destino = f"{raiz}/5 - Stems de audio/{nombres.get(w.stem, w.stem)}.wav"
                if desfase:
                    import soundfile as sf_
                    y, sr_ = sf_.read(str(w), dtype="int16", always_2d=True)
                    y = np.vstack([np.zeros((int(round(desfase * sr_)), y.shape[1]), dtype=np.int16), y])
                    alineado = tmp / f"alineado_{w.stem}.wav"
                    sf_.write(str(alineado), y, sr_, subtype="PCM_16")
                    z.write(alineado, destino, compress_type=zipfile.ZIP_STORED)
                    alineado.unlink()
                else:
                    z.write(w, destino, compress_type=zipfile.ZIP_STORED)
    return send_file(zpath, as_attachment=True, download_name=f"{raiz}.zip")


# --------------------------------------------------------------------------- versiones de una canción
# original: lo que transcribió (resumen) · corregido: la transcripción corregida, que el motor de autocorrección
# NUNCA modifica · autocorregido / sonido: lo que propone el motor (notas exactas / sonido idéntico) · editado: tuyo
ARCHIVOS_VERSION = {"original": "resumen.json", "corregido": "correccion.json", "autocorregido": "autocorregido.json",
                    "sonido": "sonido.json", "editado": "edicion.json", "expresion": "expresion.json"}


# --------------------------------------------------------------------------- espectrograma alineado al piano roll
ESPECTRO = {"fps": 25, "lo": 24, "hi": 107}      # un bin por semitono (Do1-Si7): cada fila = una tecla del piano roll


def _png_rgba(rgba) -> bytes:
    """PNG sin dependencias (zlib + struct)."""
    import struct
    import zlib
    alto, ancho, _ = rgba.shape
    crudo = b"".join(b"\x00" + rgba[y].tobytes() for y in range(alto))
    def trozo(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + trozo(b"IHDR", struct.pack(">IIBBBBB", ancho, alto, 8, 6, 0, 0, 0))
            + trozo(b"IDAT", zlib.compress(crudo, 6)) + trozo(b"IEND", b""))


@app.get("/api/espectro/<id_>")
def api_espectro(id_):
    """Espectrograma CQT de la mezcla o de un stem, 1 fila por semitono y 25 columnas por segundo, como PNG con
    transparencia: se dibuja debajo de las notas para comparar el audio con el MIDI."""
    import numpy as np
    carpeta = PROYECTOS / id_
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta:
        abort(404)
    sal = carpeta / "salida"
    fuente = request.args.get("fuente", "mezcla")
    if fuente != "mezcla" and not re.fullmatch(r"[a-z]+(_\d+)?", fuente):
        abort(400)
    audio = carpeta / meta["audio"] if fuente == "mezcla" else sal / "stems" / f"{fuente}.wav"
    if not audio.exists():
        abort(404)
    cache = sal / "espectro" / f"{fuente}.png"
    if not cache.exists() or cache.stat().st_mtime < audio.stat().st_mtime:
        import librosa
        sr = 22050
        y, _ = librosa.load(str(audio), sr=sr, mono=True)
        n = ESPECTRO["hi"] - ESPECTRO["lo"] + 1
        hop = 512
        C = np.abs(librosa.cqt(y, sr=sr, hop_length=hop, fmin=librosa.midi_to_hz(ESPECTRO["lo"]), n_bins=n))
        db = librosa.amplitude_to_db(C, ref=np.max)
        a = np.clip((db + 50) / 50, 0, 1) ** 2.2                       # 50 dB de rango, realza los picos
        # columnas a 25 por segundo exactos
        t = np.arange(int(len(y) / sr * ESPECTRO["fps"])) / ESPECTRO["fps"]
        idx = np.clip((t * sr / hop).astype(int), 0, a.shape[1] - 1)
        a = a[::-1, idx]                                               # fila 0 = la nota más aguda
        rgba = np.zeros(a.shape + (4,), np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = 70, 120, 255
        rgba[..., 3] = (a * 255).astype(np.uint8)
        cache.parent.mkdir(exist_ok=True)
        cache.write_bytes(_png_rgba(np.ascontiguousarray(rgba)))
    r = send_file(cache, mimetype="image/png")
    r.headers["X-Espectro"] = json.dumps(ESPECTRO)
    return r


# --------------------------------------------------------------------------- Por partes
def arreglo_partes(sal: Path, version: str):
    """El arreglo por partes, si la versión exportada es el montaje (Tu edición montada por partes)."""
    pj = sal / "partes.json"
    if version != "editado" or not pj.exists() or not (sal / "edicion.json").exists():
        return None
    try:
        d = json.loads(pj.read_text())
    except ValueError:
        return None
    return d.get("arreglo") if d.get("montado") else None


def _partes_preparar(id_):
    carpeta = PROYECTOS / id_
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    sal = carpeta / "salida"
    if not meta or not (sal / "resumen.json").exists():
        abort(404)
    if not (sal / "secciones.json").exists():
        import estructura
        with cola:
            estructura.detectar(sal, carpeta / meta["audio"])
    return carpeta, meta, sal


def _largo(v):
    try:
        v = int(v)
    except (TypeError, ValueError):
        return 4
    return v if v in (1, 2, 4, 8) else 4


@app.get("/api/partes/<id_>")
def api_partes(id_):
    """Trocea la canción en frases por secciones y marca las que se repiten (A, A, B, A′...)."""
    carpeta, meta, sal = _partes_preparar(id_)
    from musica import partes
    previo = json.loads((sal / "partes.json").read_text()) if (sal / "partes.json").exists() else {}
    with cola:
        info = partes.analizar(sal, _largo(request.args.get("largo", previo.get("largo", 4))), audio=carpeta / meta["audio"])
    return jsonify(info)


@app.post("/api/partes/<id_>/vista")
def api_partes_vista(id_):
    """Vista previa del montaje con las acciones elegidas (no guarda la versión editada)."""
    _, _, sal = _partes_preparar(id_)
    from musica import partes
    p = request.get_json(force=True, silent=True) or {}
    with cola:
        r = partes.montar(sal, p.get("acciones") or {}, _largo(p.get("largo")))
    return jsonify(pistas=r["pistas"], arreglo=r["arreglo"], cambios=r["cambios"], patterns=r["patterns"])


@app.post("/api/partes/<id_>/montar")
def api_partes_montar(id_):
    """Monta la canción por partes y la guarda como «Tu edición», ordenada por secciones en el Playlist."""
    _, _, sal = _partes_preparar(id_)
    from musica import partes
    p = request.get_json(force=True, silent=True) or {}
    with cola:
        r = partes.montar(sal, p.get("acciones") or {}, _largo(p.get("largo")))
        _guardar_edicion(id_, r["pistas"])
        partes.marcar_montado(sal, r["arreglo"], r["cambios"])
    return api_proyecto(id_)


@app.post("/api/partes/<id_>/reiniciar")
def api_partes_reiniciar(id_):
    """Vuelve a empezar las partes desde la versión actual (se olvidan las acciones)."""
    carpeta, meta, sal = _partes_preparar(id_)
    from musica import partes
    desde = partes.reiniciar(sal)
    previo_largo = _largo((request.get_json(force=True, silent=True) or {}).get("largo"))
    with cola:
        info = partes.analizar(sal, previo_largo, audio=carpeta / meta["audio"])
    return jsonify(desde=desde, **info)


@app.post("/api/partes/<id_>/compositor")
def api_partes_compositor(id_):
    """Abre una frase (con las acciones aplicadas) en el Compositor IA para variarla, regenerarla o corregirla."""
    carpeta, meta, sal = _partes_preparar(id_)
    from musica import partes, pieza as PZ, analisis as A
    p = request.get_json(force=True, silent=True) or {}
    with cola:
        r = partes.montar(sal, p.get("acciones"), p.get("largo"), guardar=False)
    a = next((x for x in r["arreglo"] if x["clave"] == p.get("clave")), None)
    if not a:
        return jsonify(error="No encuentro esa frase."), 404
    sj = json.loads((sal / "secciones.json").read_text())
    tempo = float(sj.get("tempo") or json.loads((sal / "resumen.json").read_text())["tempo"])
    destino = MUSICA / "analisis"
    rutas = partes.midis_por_parte(sal, r["pistas"], [a], tempo, destino)
    if not rutas:
        return jsonify(error="Esa frase no tiene notas."), 400
    pz = PZ.cargar_midi(rutas[0], f"{meta['nombre']} · {a['seccion']} {a['letra']}")
    ton = A.analizar_tonalidad(pz)
    pz.anotaciones["tonalidad"] = {"tonica": ton["tonica"], "modo": ton["modo"]}
    pz.anotaciones["acordes"] = [x[:4] for x in A.acordes(pz)]
    info = {"peticion": {"escala": ton["escala"], "bpm": round(pz.tempo, 2), "genero": "", "compases": pz.n_compases()},
            "importado": f"{meta['nombre']} · {a['seccion']} {a['letra']} (c. {a['c0'] + 1}–{a['c1']})"}
    sid = mus("sesiones").nueva(pz, info, "importado")
    return jsonify(_sesion_json(sid))


@app.get("/api/partes/<id_>/midis")
def api_partes_midis(id_):
    """ZIP con un MIDI por parte distinta del montaje (para arrastrar a FL como patterns)."""
    import zipfile
    carpeta, meta, sal = _partes_preparar(id_)
    from musica import partes
    with cola:
        r = partes.montar(sal, None, guardar=False)
    res = json.loads((sal / "resumen.json").read_text())
    tmp = sal / "partes_midi"
    shutil.rmtree(tmp, ignore_errors=True)
    rutas = partes.midis_por_parte(sal, r["pistas"], r["arreglo"], float(res["tempo"]), tmp)
    zpath = sal / f"{meta['nombre']} - Por partes.zip"
    orden = [f"{a['c0'] + 1:>4}  {a['seccion']:<14} {a['letra']}" for a in r["arreglo"]]
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for w in rutas:
            z.write(w, f"{meta['nombre']} - Por partes/{w.name}")
        z.writestr(f"{meta['nombre']} - Por partes/Orden en el Playlist.txt",
                   "Compás  Parte          Pattern\n" + "\n".join(orden) + "\n\nCada pattern es un MIDI que empieza en 0. "
                   "Las partes con la misma letra usan el mismo MIDI.\n")
    return send_file(zpath, as_attachment=True, download_name=zpath.name)


# --------------------------------------------------------------------------- Export Center
@app.get("/api/exportar/<id_>")
def api_exportar(id_):
    """tipo: midi1 · midi0 · pistas · musicxml · stems · referencia · info.  compas: auto|4/4|3/4|6/8|2/4."""
    import zipfile
    import exportar
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "resumen.json").exists():
        abort(404)
    tipo = request.args.get("tipo", "midi1")
    pistas, tempo, ton, secciones, _, arch = exportar.datos_proyecto(sal, request.args.get("version", "corregido"))
    elegido = request.args.get("compas", "auto")
    if elegido in ("4/4", "3/4", "6/8", "2/4"):
        num, den = (int(x) for x in elegido.split("/"))
        (sal / "compas.json").write_text(json.dumps({"numerador": num, "denominador": den, "origen": "manual", "confianza": 1}))
    with cola:
        info_c = exportar.compas_proyecto(sal, carpeta / meta["audio"], tempo)
    compas = (int(info_c["numerador"]), int(info_c["denominador"]))
    if tipo == "info":
        return jsonify(compas=info_c, tempo=tempo, tonalidad=exportar.tonalidad_mido(ton), secciones=len(secciones),
                       pistas=[p["nombre"] for p in pistas], version=arch)
    desf = exportar.desfase_compas(secciones, tempo, compas) if request.args.get("alinear", "1") == "1" else 0.0
    nombre = meta["nombre"]
    tmp = sal / "exportar"
    tmp.mkdir(exist_ok=True)
    comun = dict(tempo=tempo, compas=compas, tonalidad=ton, secciones=secciones, nombre=nombre, desfase=desf)
    if tipo in ("midi1", "midi0"):
        fmt = 0 if tipo == "midi0" else 1
        r = exportar.escribir(pistas, ruta=tmp / f"{nombre} (Format {fmt}).mid", formato=fmt, **comun)
        return send_file(r, as_attachment=True, download_name=r.name)
    if tipo == "musicxml":
        m = exportar.escribir(pistas, ruta=tmp / "partitura.mid", formato=1, **comun)
        try:
            with cola:
                r = exportar.musicxml(m, tmp / f"{nombre}.musicxml", nombre, compas)
        except ImportError:
            return jsonify(error="Falta la librería music21: reinicia la app para que se instale."), 500
        return send_file(r, as_attachment=True, download_name=r.name)
    if tipo == "referencia":
        return send_file(carpeta / meta["audio"], as_attachment=True, download_name=f"{nombre} (referencia){Path(meta['audio']).suffix}")
    zpath = tmp / f"{nombre} - {tipo}.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        if tipo == "pistas":
            for i, p in enumerate(pistas):
                r = exportar.escribir([p], ruta=tmp / f"p{i}.mid", formato=1, **comun)
                z.write(r, f"{nombre} - MIDI por instrumento/{i + 1:02d} {nombre_seguro(p['nombre'])}.mid")
        elif tipo == "stems":
            import soundfile as sf_
            import numpy as np
            for w in sorted((sal / "stems").glob("*.wav")):
                if desf:
                    y, srw = sf_.read(str(w), always_2d=True)
                    y = np.concatenate([np.zeros((int(desf * srw), y.shape[1])), y])
                    out = tmp / f"st_{w.name}"
                    sf_.write(str(out), y, srw, subtype="PCM_24")
                    z.write(out, f"{nombre} - Stems/{w.name}", compress_type=zipfile.ZIP_STORED)
                    out.unlink()
                else:
                    z.write(w, f"{nombre} - Stems/{w.name}", compress_type=zipfile.ZIP_STORED)
        else:
            abort(400)
    return send_file(zpath, as_attachment=True, download_name=zpath.name)


# --------------------------------------------------------------------------- AI Music Assistant
def _guardar_edicion(id_, pistas):
    """Escribe la versión editada (la misma que guarda el editor) con su MIDI."""
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta)
    res = json.loads((sal / "resumen.json").read_text())
    limpias = []
    for p in pistas:
        q = {k: v for k, v in p.items() if k not in ("origen", "confianza")}
        q["notas"] = sorted([[round(float(n[0]), 4), round(float(n[1]), 4), int(n[2]), int(max(1, min(127, n[3])))]
                             for n in p["notas"] if n[1] > n[0]])
        limpias.append(q)
    ruta = escribir_midi(limpias, res["tempo"], sal / "editado" / f"{meta['nombre']} (editado).mid")
    (sal / "edicion.json").write_text(json.dumps({"pistas": limpias, "midi": str(ruta), "guardado": time.time()},
                                                  ensure_ascii=False))


def _borrar_edicion(id_):
    sal = PROYECTOS / id_ / "salida"
    (sal / "edicion.json").unlink(missing_ok=True)
    shutil.rmtree(sal / "editado", ignore_errors=True)


@app.post("/api/asistente/<id_>")
def api_asistente(id_):
    """Interpreta una instrucción y devuelve una PROPUESTA (no cambia nada todavía)."""
    import asistente
    sal = PROYECTOS / id_ / "salida"
    if not (sal / "resumen.json").exists():
        abort(404)
    texto = str((request.get_json(silent=True) or {}).get("texto") or "").strip()[:400]
    if not texto:
        return jsonify(error="Escribe qué quieres cambiar."), 400
    r = asistente.proponer(sal, texto)
    r["historial"] = asistente.historial(sal)
    return jsonify(r)


@app.post("/api/asistente/<id_>/aplicar")
def api_asistente_aplicar(id_):
    import asistente
    sal = PROYECTOS / id_ / "salida"
    pid = str((request.get_json(silent=True) or {}).get("id") or "")
    if not re.fullmatch(r"[\w-]{3,40}", pid) or not (sal / "asistente" / f"propuesta_{pid}.json").exists():
        return jsonify(error="Esa propuesta ya no existe: vuelve a pedirla."), 400
    with cola:
        asistente.aplicar(sal, pid, lambda pistas: _guardar_edicion(id_, pistas))
    return api_proyecto(id_)


@app.post("/api/asistente/<id_>/deshacer")
def api_asistente_deshacer(id_):
    import asistente
    sal = PROYECTOS / id_ / "salida"
    with cola:
        asistente.deshacer(sal, lambda pistas: _guardar_edicion(id_, pistas), lambda: _borrar_edicion(id_))
    return api_proyecto(id_)


@app.get("/api/asistente/<id_>/historial")
def api_asistente_historial(id_):
    import asistente
    return jsonify(historial=asistente.historial(PROYECTOS / id_ / "salida"))


@app.post("/api/corregir/<id_>")
def api_corregir(id_):
    """Vuelve a corregir con otras opciones (tarda unos segundos)."""
    carpeta = PROYECTOS / id_
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (carpeta / "salida" / "resumen.json").exists():
        abort(404)
    from corrector import corregir, OPCIONES_POR_DEFECTO
    pedido = request.get_json(silent=True) or {}
    # solo lo que pide el usuario: lo demás lo decide el corrector (p. ej. "fugas" se apaga
    # cuando hay modelo aprendido, que es la configuración medida)
    op = {k: pedido[k] for k in OPCIONES_POR_DEFECTO if k in pedido}
    op["cuantizar"] = max(0.0, min(1.0, float(op.get("cuantizar") or 0)))
    if op.get("intensidad", "prudente") not in ("prudente", "agresiva"):
        op["intensidad"] = "prudente"
    if pedido.get("estilo") in ("general", "electronica"):       # se guarda con la canción
        op["estilo"] = pedido["estilo"]
        rj = carpeta / "salida" / "resumen.json"
        r_ = json.loads(rj.read_text())
        r_["estilo"] = pedido["estilo"]
        rj.write_text(json.dumps(r_, ensure_ascii=False))
    with cola:
        corregir(carpeta / "salida", op, audio_mezcla=carpeta / meta["audio"])
        # las pistas pueden haber cambiado (reconstrucción): se vuelven a recortar sus sonidos
        if not (carpeta / "salida" / "edicion.json").exists():
            try:
                import sonidos
                sonidos.extraer(carpeta / "salida")
                import escucha
                escucha.mejorar(carpeta / "salida", velocidad_musical=meta.get("objetivo", "notas") != "sonido")
            except Exception as e:
                print("No se pudieron recortar los sonidos o escuchar:", e)
    return api_proyecto(id_)


@app.post("/api/retranscribir/<id_>")
def api_retranscribir(id_):
    """Vuelve a pasar a MIDI con los stems ya separados, con el transcriptor elegido (clásico o IA propia)."""
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "resumen.json").exists() or not (sal / "stems").is_dir():
        abort(404)
    pedido = request.get_json(silent=True) or {}
    modo = pedido.get("transcriptor") if pedido.get("transcriptor") in ("ia", "clasico", "combinado") else "auto"
    res = json.loads((sal / "resumen.json").read_text())
    op = meta.get("opciones", {})
    with cola:
        secciones = (sal / "secciones.json").read_text() if (sal / "secciones.json").exists() else None
        (sal / "edicion.json").unlink(missing_ok=True)
        shutil.rmtree(sal / "editado", ignore_errors=True)
        from ia_a_midi import convertir
        convertir(carpeta / meta["audio"], sal, max_timbres=int(op.get("max_timbres", 1)),
                  sensibilidad=float(op.get("sensibilidad", 1.0)), stems_existentes=sal / "stems",
                  perfil=res.get("perfil", "mezcla"), transcriptor=modo)
        if secciones:   # las partes que el usuario ajustó se conservan
            (sal / "secciones.json").write_text(secciones)
            try:
                import sonidos
                import escucha
                sonidos.extraer(sal)
                escucha.mejorar(sal, velocidad_musical=meta.get("objetivo", "notas") != "sonido")
            except Exception as e:
                print("No se pudieron recortar los sonidos o escuchar:", e)
        op["transcriptor"] = modo
        meta["opciones"] = op
        guardar_meta(carpeta, meta)
    return api_proyecto(id_)


@app.post("/api/escuchar/<id_>")
def api_escuchar(id_):
    """Vuelve a escuchar: recorta sonidos por parte, toca la reconstrucción y la compara."""
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "correccion.json").exists():
        abort(404)
    import sonidos
    import escucha
    import ia_a_midi
    objetivo = (request.get_json(silent=True) or {}).get("objetivo") or meta.get("objetivo", "notas")
    with cola:
        if not (sal / "secciones.json").exists():
            import estructura
            estructura.detectar(sal, carpeta / meta["audio"])
        if not (sal / "edicion.json").exists():
            sonidos.extraer(sal)
        escucha.mejorar(sal, "edicion.json" if (sal / "edicion.json").exists() else "correccion.json",
                        cambiar_notas=ia_a_midi.OBJETIVO_SONIDO["cambiar_notas"] if objetivo == "sonido" else None,
                        velocidad_musical=objetivo != "sonido")
    meta["objetivo"] = objetivo
    guardar_meta(carpeta, meta)
    return api_proyecto(id_)


@app.post("/api/autocorregir/<id_>")
def api_autocorregir(id_):
    """AI Autocorrection Engine 2.0. Parte SIEMPRE de la transcripción corregida (que no se modifica) y escribe su
    propia versión: «autocorregido» (objetivo notas exactas) o «sonido» (objetivo sonido idéntico), con su MIDI y
    el registro de cada decisión (valor original, propuesto, pérdida antes/después, confianza y motivo)."""
    import time
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "correccion.json").exists():
        abort(404)
    import autocorreccion
    import escucha
    import sonidos
    objetivo = "sonido" if (request.get_json(silent=True) or {}).get("objetivo") == "sonido" else "notas"
    version = "sonido" if objetivo == "sonido" else "autocorregido"
    t0 = time.time()
    with cola:
        if not (sal / "sonidos" / "sonidos.json").exists():
            sonidos.extraer(sal)
        pistas = json.loads((sal / "correccion.json").read_text())["pistas"]
        nuevas, informe = autocorreccion.corregir_pistas_v2(sal, pistas, objetivo=objetivo)
        res = json.loads((sal / "resumen.json").read_text())
        ruta = escribir_midi(nuevas, res["tempo"], sal / version / f"{meta['nombre']} ({'sonido' if objetivo == 'sonido' else 'autocorregido'}).mid")
        resumen = {}
        for nombre, inf in informe.items():
            if nombre.startswith("_") or not isinstance(inf, dict):
                continue
            reg = inf.get("registro", [])
            h = inf.get("historial", [])
            resumen[nombre] = {"perfil": inf.get("perfil"), "omitida": inf.get("omitida"), "sonido": inf.get("sonido"),
                               "propuestas": len(reg), "aceptadas": sum(r["aceptada"] for r in reg),
                               "por_tipo": {t: sum(1 for r in reg if r["aceptada"] and r["parametro"] == t) for t in ("inicio", "final", "velocity")},
                               "stft_antes": h[0].get("mrstft") if h else None, "stft_despues": h[-1].get("mrstft") if h else None,
                               "segundos": inf.get("segundos"), "tiempos": inf.get("tiempos")}
        (sal / f"{version}.json").write_text(json.dumps({"pistas": nuevas, "midi": str(ruta), "objetivo": objetivo,
                                                          "desde": "correccion.json", "resumen": resumen,
                                                          "segundos": round(time.time() - t0, 1)}, ensure_ascii=False))
        (sal / f"autocorreccion_{version}.json").write_text(json.dumps(informe, ensure_ascii=False))
        try:      # relevancia de cada parámetro por instrumento (solo estadística: no cambia el motor)
            autocorreccion.acumular(PROYECTOS.parent / "relevancia_autocorreccion.json",
                                    autocorreccion.estadisticas(informe, objetivo))
        except Exception:
            pass
    return api_proyecto(id_)


@app.post("/api/expresion/<id_>")
def api_expresion(id_):
    """Motor de expresión (3.15): crea o rehace la versión «Expresiva» a partir de la corregida, que no cambia."""
    carpeta = PROYECTOS / id_
    sal = carpeta / "salida"
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    if not meta or not (sal / "correccion.json").exists():
        abort(404)
    import expresion
    with cola:
        expresion.crear(sal, meta["nombre"])
    return api_proyecto(id_)


@app.get("/api/autocorregir/<id_>/<version>/registro")
def api_autocorregir_registro(id_, version):
    """Registro completo de decisiones del motor (para revisar o para entrenar un modelo en el futuro)."""
    if version not in ("autocorregido", "sonido"):
        abort(404)
    f = PROYECTOS / id_ / "salida" / f"autocorreccion_{version}.json"
    if not f.exists():
        abort(404)
    return send_file(f, as_attachment=True, download_name=f"registro {version}.json")


@app.delete("/api/proyecto/<id_>")
def api_borrar(id_):
    carpeta = PROYECTOS / id_
    if not carpeta.is_dir() or not leer_meta(carpeta) or carpeta.parent != PROYECTOS:
        abort(404)
    if trabajos.get(id_, {}).get("estado") in ("en_cola", "procesando"):
        return jsonify(error="Espera a que termine la conversión para borrarla."), 409
    shutil.rmtree(carpeta)
    trabajos.pop(id_, None)
    return jsonify(ok=True)


@app.get("/archivos/<id_>/<path:ruta>")
def archivos(id_, ruta):
    carpeta = (PROYECTOS / id_).resolve()
    destino = (carpeta / ruta).resolve()
    if not destino.is_relative_to(carpeta) or not destino.is_file():
        abort(404)
    descarga = request.args.get("descargar") == "1"
    return send_file(destino, as_attachment=descarga, conditional=True)


@app.post("/api/abrir-carpeta/<id_>")
def abrir_carpeta(id_):
    carpeta = PROYECTOS / id_ / "salida"
    if not carpeta.is_dir():
        abort(404)
    if sys.platform == "darwin":
        os.system(f'open "{carpeta}"')
    elif sys.platform.startswith("win"):
        os.startfile(carpeta)  # type: ignore[attr-defined]
    else:
        os.system(f'xdg-open "{carpeta}" >/dev/null 2>&1 &')
    return jsonify(ok=True)


def crear_ejemplo_si_vacio():
    """La primera vez crea un proyecto de ejemplo para que la app no se abra vacía."""
    if any(leer_meta(c) for c in PROYECTOS.iterdir() if c.is_dir()):
        return
    ejemplo = BASE / "ejemplo"
    if not (ejemplo / "proyecto.json").exists():
        return
    shutil.copytree(ejemplo, PROYECTOS / "00000000-ejemplo")


# --------------------------------------------------------------------------- actualizaciones
EXT_ACTUALIZABLES = {".py", ".html", ".css", ".js", ".json", ".joblib", ".txt", ".md", ".ps1", ".ico", ".png",
                     ".exe", ".command", ".sf2", ".flp", ".onnx", ".npz"}
NO_TOCAR = {"proyectos", "ejemplo", ".respaldo", ".venv", "venv"}
estado_act = {"estado": "inactivo", "mensaje": ""}


def version_actual() -> str:
    v = BASE / "VERSION.txt"
    return v.read_text().strip() if v.exists() else "0.0.0"


def comparar_versiones(a: str, b: str) -> int:
    def t(v):
        return tuple(int(x) if x.isdigit() else 0 for x in re.split(r"[.\-]", v)[:3])
    return (t(a) > t(b)) - (t(a) < t(b))


# --------------------------------------------------------------------------- AI Synth Designer
SYNTH = PROYECTOS / "_synth"


def _sesion_json(sid):
    from synth import servicio
    d = servicio.estado(SYNTH, sid)
    if not d:
        abort(404)
    c = SYNTH / sid
    d["urls"] = {f.stem: f"/archivos/_synth/{sid}/{f.name}?v={int(f.stat().st_mtime)}"
                 for f in sorted(c.glob("*.wav"))}
    return d


@app.get("/api/synth/rangos")
def api_synth_rangos():
    from synth.motor import RANGOS, FILTROS, Parametros
    return jsonify(rangos=RANGOS, filtros=FILTROS, defecto=Parametros().dict())


@app.post("/api/synth/sesion")
def api_synth_sesion():
    """Nueva sesión: con un audio subido, con la pista de un proyecto o vacía (para generar por texto)."""
    from synth import servicio
    SYNTH.mkdir(exist_ok=True)
    f = request.files.get("audio")
    with cola:
        if f and f.filename:
            ext = Path(f.filename).suffix.lower()
            if ext not in EXT_AUDIO:
                return jsonify(error=f"Formato {ext} no compatible."), 400
            tmp = SYNTH / f"subida{ext}"
            f.save(tmp)
            sid = servicio.nueva(SYNTH, tmp, nombre_seguro(Path(f.filename).stem), {"tipo": "audio"})
            tmp.unlink(missing_ok=True)
        elif request.form.get("proyecto") is not None and request.form.get("pista") is not None:
            sal = PROYECTOS / request.form["proyecto"] / "salida"
            pista = int(request.form["pista"])
            s = servicio.mejor_sample(sal, pista)
            if s is None:
                return jsonify(error="Esa pista no tiene sonidos recortados (o es batería)."), 400
            nombre = request.form.get("nombre") or f"Pista {pista + 1}"
            sid = servicio.nueva(SYNTH, s, nombre, {"tipo": "pista", "proyecto": request.form["proyecto"], "pista": pista})
        else:
            sid = servicio.nueva(SYNTH, None, request.form.get("nombre") or "Preset nuevo", {"tipo": "texto"})
    return jsonify(_sesion_json(sid))


@app.get("/api/synth/<sid>")
def api_synth_estado(sid):
    return jsonify(_sesion_json(sid))


@app.post("/api/synth/<sid>/parametros")
def api_synth_parametros(sid):
    from synth import servicio
    servicio.poner_parametros(SYNTH, sid, request.get_json(silent=True) or {})
    return jsonify(_sesion_json(sid))


@app.post("/api/synth/<sid>/texto")
def api_synth_texto(sid):
    from synth import servicio
    txt = str((request.get_json(silent=True) or {}).get("texto") or "")[:300]
    servicio.desde_texto(SYNTH, sid, txt)
    servicio.renderizar(SYNTH, sid, "nota")
    return jsonify(_sesion_json(sid))


@app.post("/api/synth/<sid>/reconstruir")
def api_synth_reconstruir(sid):
    from synth import servicio
    ev = max(60, min(800, int((request.get_json(silent=True) or {}).get("evaluaciones", 300))))
    try:
        with cola:
            servicio.reconstruir(SYNTH, sid, ev)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(_sesion_json(sid))


@app.post("/api/synth/<sid>/render")
def api_synth_render(sid):
    from synth import servicio
    p = request.get_json(silent=True) or {}
    notas = None
    if p.get("modo") == "secuencia":
        d = servicio.estado(SYNTH, sid)
        o = d.get("origen", {})
        if o.get("tipo") == "pista":
            sal = PROYECTOS / o["proyecto"] / "salida"
            arch = "edicion.json" if (sal / "edicion.json").exists() else "correccion.json"
            pistas = json.loads((sal / arch).read_text())["pistas"]
            ns = pistas[o["pista"]]["notas"] if o["pista"] < len(pistas) else []
            t0 = ns[0][0] if ns else 0
            notas = [[n[0] - t0, n[1] - n[0], n[2], n[3] / 127] for n in ns if n[0] - t0 < 16]
        if not notas:
            return jsonify(error="La secuencia usa las notas de la pista del proyecto: crea la sesión desde una pista."), 400
    sr = int(p.get("sr", 44100)) if int(p.get("sr", 44100)) in (22050, 44100, 48000, 96000) else 44100
    bits = int(p.get("bits", 24)) if int(p.get("bits", 24)) in (16, 24, 32) else 24
    with cola:
        servicio.renderizar(SYNTH, sid, p.get("modo", "nota"), sr, bits, notas)
    return jsonify(_sesion_json(sid))


@app.get("/api/vital/estado")
def api_vital_estado():
    from synth import vital_render
    r = vital_render.buscar_vital()
    try:
        import pedalboard  # noqa: F401
        pb = True
    except ImportError:
        pb = False
    return jsonify(ruta=str(r) if r else None, pedalboard=pb)


@app.post("/api/vital/ruta")
def api_vital_ruta():
    """Ruta elegida a mano a Vital.vst3 (o Vital.component en Mac)."""
    from synth import vital_render, servicio
    ruta = str((request.get_json(silent=True) or {}).get("ruta") or "").strip().strip('"')
    p = Path(ruta)
    if not ruta or not p.exists() or p.suffix.lower() not in (".vst3", ".component"):
        return jsonify(error="No existe ese archivo Vital.vst3 (o .component en Mac)."), 400
    vital_render.AJUSTES.write_text(str(p))
    servicio._VITAL = None
    return jsonify(ruta=str(p))


# ----------------------------------------------------------------------------- Vital Studio (sonido original)
def _vital_pistas(id_):
    carpeta = PROYECTOS / id_
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    sal = carpeta / "salida"
    if not meta or not (sal / "resumen.json").exists():
        abort(404)
    if not (sal / "sonidos" / "sonidos.json").exists():
        import sonidos
        with cola:
            sonidos.extraer(sal)
    datos = preparar_fl(carpeta, "editado" if (sal / "edicion.json").exists() else "corregido")[0]
    return meta, sal, datos


@app.get("/api/vital/pistas/<id_>")
def api_vital_pistas(id_):
    from synth import servicio, vital
    meta, sal, datos = _vital_pistas(id_)
    synth_idx = json.loads((sal / "synth" / "synth.json").read_text()) if (sal / "synth" / "synth.json").exists() else {}
    out = []
    for i, p in enumerate(datos["pistas"]):
        if p.get("bateria") or not p["notas"]:
            continue
        m = servicio.sample_para_vital(sal, i, p["notas"])
        out.append({"pista": i, "nombre": p["nombre"], "notas": len(p["notas"]),
                    "sample": None if not m else {"url": f"/archivos/{id_}/salida/sonidos/{m['archivo']}", "raiz": m["raiz"],
                                                  "nombre_nota": exportar_nombre_nota(m["raiz"]),
                                                  "distancia": round(abs(m["raiz"] - m["centro"]))},
                    "sintetizado": synth_idx.get(str(i))})
    destino = vital.carpeta_datos_vital()
    return jsonify(pistas=out, carpeta_vital=str(destino), carpeta_vital_existe=destino.is_dir(), nombre=meta["nombre"])


def exportar_nombre_nota(m):
    return ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"][int(m) % 12] + str(int(m) // 12 - 1)


@app.get("/api/vital/original/<id_>/<int:pista>")
def api_vital_original(id_, pista):
    from synth import servicio
    meta, sal, datos = _vital_pistas(id_)
    if not 0 <= pista < len(datos["pistas"]):
        abort(404)
    p = datos["pistas"][pista]
    r = servicio.vital_original(sal, pista, p["nombre"], p["notas"], p.get("articulaciones"))
    if not r:
        return jsonify(error="Esta pista no tiene sonidos recortados."), 400
    import io
    nombre = re.sub(r"[\\/:*?\"<>|]+", "-", f"{meta['nombre']} - {p['nombre']} (sonido original).vital")
    return send_file(io.BytesIO(json.dumps(r[0]).encode()), as_attachment=True, download_name=nombre,
                     mimetype="application/octet-stream")


@app.post("/api/vital/instalar/<id_>")
def api_vital_instalar(id_):
    """Pone los presets (sonido original) de todas las pistas en la carpeta de presets de Vital."""
    from synth import servicio, vital
    meta, sal, datos = _vital_pistas(id_)
    pedido = request.get_json(silent=True) or {}
    solo = pedido.get("pistas")
    presets = {}
    for i, p in enumerate(datos["pistas"]):
        if p.get("bateria") or not p["notas"] or (solo is not None and i not in solo):
            continue
        r = servicio.vital_original(sal, i, p["nombre"], p["notas"], p.get("articulaciones"))
        if r:
            presets[f"{i + 1:02d} {p['nombre']} (original)"] = r[0]
    if not presets:
        return jsonify(error="No hay pistas con sonidos para crear presets."), 400
    carpeta = pedido.get("carpeta")
    try:
        destino = vital.instalar_en_vital(presets, meta["nombre"], Path(carpeta) if carpeta else None)
    except OSError as e:
        return jsonify(error=f"No se pudo escribir en la carpeta de Vital: {e}"), 400
    return jsonify(ok=True, carpeta=str(destino), presets=sorted(presets))


@app.post("/api/vital/diagnostico")
def api_vital_diagnostico():
    from synth import vital_render
    with cola:
        return jsonify(vital_render.diagnostico())


@app.post("/api/synth/<sid>/vital")
def api_synth_vital(sid):
    from synth import servicio
    try:
        with cola:
            servicio.renderizar_vital(SYNTH, sid)
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"No se pudo usar Vital: {e}"), 400
    return jsonify(_sesion_json(sid))


# --------------------------------------------------------------------------- AI Sound Search
_BIB = None


def biblioteca():
    global _BIB
    if _BIB is None:
        from synth.busqueda import Biblioteca
        aprend()
        _BIB = Biblioteca(PROYECTOS / "_biblioteca", PROYECTOS)
    return _BIB


@app.get("/api/biblioteca/estado")
def api_bib_estado():
    from synth import busqueda, inteligencia
    b = biblioteca()
    cuenta = {}
    for it in b.items:
        cuenta[it["tipo"]] = cuenta.get(it["tipo"], 0) + 1
    return jsonify(estado=b.estado, cuenta=cuenta, total=len(b.items), favoritos=len(b.favoritos()),
                   carpetas=b.cfg.get("carpetas", []),
                   vital=b.cfg.get("vital") or [str(p) for p in busqueda.carpetas_vital_por_defecto()],
                   freesound=bool(b.cfg.get("freesound_clave")), reconocedor=inteligencia.disponible(),
                   categorias=[{"id": c, "nombre": inteligencia.NOMBRES[c]} for c in inteligencia.CLASES])


@app.post("/api/biblioteca/ajustes")
def api_bib_ajustes():
    p = request.get_json(silent=True) or {}
    b = biblioteca()
    carpetas = [c for c in (p.get("carpetas") or []) if Path(c).is_dir()] if "carpetas" in p else None
    vital = [c for c in (p.get("vital") or []) if Path(c).is_dir()] if "vital" in p else None
    clave = str(p["freesound_clave"]).strip()[:80] if "freesound_clave" in p else None
    b.guardar_ajustes(carpetas=carpetas, vital=vital, freesound_clave=clave)
    return api_bib_estado()


@app.post("/api/biblioteca/indexar")
def api_bib_indexar():
    biblioteca().indexar_en_segundo_plano()
    return api_bib_estado()


@app.post("/api/biblioteca/buscar")
def api_bib_buscar():
    """Consulta por audio (archivo subido, pista de un proyecto o sesión del Synth Designer), texto, categoría y tipo."""
    import librosa
    import numpy as np
    from synth import servicio
    b = biblioteca()
    form = request.form if request.files or request.form else (request.get_json(silent=True) or {})
    audio, sr = None, 22050
    f = request.files.get("audio")
    ruta = None
    if f and f.filename:
        ruta = PROYECTOS / "_biblioteca" / f"consulta{Path(f.filename).suffix.lower()}"
        f.save(ruta)
    elif form.get("proyecto") and form.get("pista") not in (None, ""):
        ruta = servicio.mejor_sample(PROYECTOS / form["proyecto"] / "salida", int(form["pista"]))
    elif form.get("sesion"):
        ruta = SYNTH / str(form["sesion"]) / "original.wav"
    if ruta is not None and Path(ruta).exists():
        y, sr = librosa.load(str(ruta), sr=22050, mono=False, duration=8)
        audio = np.stack([y, y]) if y.ndim == 1 else y[:2]
    r = b.buscar(audio, sr, texto=str(form.get("texto") or ""), categoria=str(form.get("categoria") or ""),
                 tipo=str(form.get("tipo") or ""), limite=24)
    if ruta is not None:
        r["consulta_url"] = "/api/biblioteca/consulta?" + str(int(time.time()))
        if Path(ruta).parent != PROYECTOS / "_biblioteca":
            shutil.copy(ruta, PROYECTOS / "_biblioteca" / "consulta.wav")
    return jsonify(r)


@app.get("/api/biblioteca/consulta")
def api_bib_consulta():
    c = sorted((PROYECTOS / "_biblioteca").glob("consulta.*"), key=lambda p: p.stat().st_mtime)
    if not c:
        abort(404)
    return send_file(c[-1], conditional=True)


@app.get("/api/biblioteca/archivo/<iid>")
def api_bib_archivo(iid):
    b = biblioteca()
    it = b.item(iid)
    if not it:
        abort(404)
    if it["tipo"] == "vital":
        if request.args.get("descargar") == "1" or not it.get("previa"):
            return send_file(it["ruta"], as_attachment=True, download_name=Path(it["ruta"]).name)
        return send_file(b.raiz / it["previa"], conditional=True)
    return send_file(it["ruta"], conditional=True, as_attachment=request.args.get("descargar") == "1")


# ----------------------------------------------------------------------------- Compositor IA (musica/)
MUSICA = PROYECTOS / "_musica"
_MUS = {}
trabajos_musica: dict = {}


def mus(nombre):
    """Objetos del compositor, creados al primer uso: sesiones, dataset, entrenador, instrumentos."""
    if nombre not in _MUS:
        if nombre == "sesiones":
            from musica.sesiones import Sesiones
            _MUS[nombre] = Sesiones(MUSICA / "composiciones")
        elif nombre == "dataset":
            from musica.dataset import Dataset
            _MUS[nombre] = Dataset(MUSICA / "biblioteca")
        elif nombre == "entrenador":
            from musica.entrenamiento import Entrenador
            (MUSICA / "entrenamiento").mkdir(parents=True, exist_ok=True)
            _MUS[nombre] = Entrenador(MUSICA / "entrenamiento")
        elif nombre == "instrumentos":
            from musica.instrumentos import Configuraciones
            _MUS[nombre] = Configuraciones(MUSICA / "instrumentos.json")
    return _MUS[nombre]


def _trabajo_musica(fn, *args):
    tid = uuid.uuid4().hex[:10]
    trabajos_musica[tid] = {"estado": "procesando", "progreso": 0.0, "mensaje": "Empezando…"}

    def progreso(f, m):
        trabajos_musica[tid].update(progreso=round(float(f), 3), mensaje=m)

    def correr():
        try:
            res = fn(progreso, *args)
            trabajos_musica[tid].update(estado="listo", progreso=1.0, resultado=res, mensaje="Listo")
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            trabajos_musica[tid].update(estado="error", mensaje=str(e)[:300])
    threading.Thread(target=correr, daemon=True).start()
    return tid


@app.get("/api/musica/trabajo/<tid>")
def api_mus_trabajo(tid):
    t = trabajos_musica.get(tid)
    if not t:
        abort(404)
    return jsonify(t)


def _peticion(d: dict):
    from musica.generador import Peticion, INSTRUMENTOS
    from musica import teoria as T
    pet = Peticion()
    for k in ("genero", "emocion", "estilo", "escala"):
        if d.get(k):
            setattr(pet, k, str(d[k])[:40])
    if pet.escala not in T.ESCALAS:
        pet.escala = "menor"
    if d.get("tonica") not in (None, ""):
        pet.tonica = T.clase(str(d["tonica"])) if not str(d["tonica"]).isdigit() else int(d["tonica"]) % 12
    pet.bpm = float(min(max(float(d.get("bpm", pet.bpm)), 40), 220))
    pet.compases = int(min(max(int(d.get("compases", pet.compases)), 1), 64))
    for k in ("intensidad", "complejidad", "cromatismo"):
        if k in d:
            setattr(pet, k, float(min(max(float(d[k]), 0), 1)))
    ins = [x for x in (d.get("instrumentos") or []) if x in INSTRUMENTOS]
    if ins:
        pet.instrumentos = ins[:10]
    if d.get("progresion"):
        pet.progresion = str(d["progresion"])[:200]
    if d.get("semilla") not in (None, ""):
        pet.semilla = int(d["semilla"])
    return pet


def _sesion_json(sid, k=None):
    s = mus("sesiones")
    d = s.datos(sid)
    pz, k = s.pieza(sid, k)
    return {**d, "k": k, "pieza": pz.dict(), "evaluacion": s.evaluacion(sid, k)}


@app.get("/api/musica/estado")
def api_mus_estado():
    from musica import entrenamiento as E, generador as G, armonia
    from musica import teoria as T
    pm = armonia.Progresiones.cargar()
    e = mus("entrenador")
    return jsonify(compositor=E.info_app(), progresiones=bool(pm), instrumentos=list(G.INSTRUMENTOS),
                   nombres={k: v["nombre"] for k, v in G.INSTRUMENTOS.items()}, emociones=list(G.EMOCIONES),
                   escalas=list(T.ESCALAS), notas=T.NOMBRES, generos=["pop", "rock", "edm", "house", "techno", "trap", "hiphop",
                   "reggaeton", "lofi", "jazz", "funk", "rnb", "dnb", "dubstep", "ambient", "clasica", "folk", "afro"],
                   entrenamiento=e.estado, dataset=mus("dataset").estadisticas(), sesiones=mus("sesiones").lista(20),
                   configuraciones=mus("instrumentos").lista())


@app.post("/api/musica/generar")
def api_mus_generar():
    pet = _peticion(request.get_json(silent=True) or {})
    revisar = bool((request.get_json(silent=True) or {}).get("revisar", True))

    def tarea(progreso, pet):
        from musica import generador as G, evaluador as V
        pz, info = G.generar(pet, progreso=lambda f, m: progreso(0.7 * f, m))
        sid = mus("sesiones").nueva(pz, info, "generado")
        if revisar:
            progreso(0.75, "Evaluando y corrigiendo…")
            pz2, hist = V.corregir(pz, pet.escala, complejidad=pet.complejidad)
            aceptadas = [h for h in hist[1:] if not h.get("descartada")]
            if aceptadas:
                mus("sesiones").añadir_version(sid, pz2, "corregido", {"cambios": [c for h in aceptadas for c in h["cambios"]]})
        return {"id": sid}
    return jsonify(trabajo=_trabajo_musica(tarea, pet))


@app.get("/api/musica/sesion/<sid>")
def api_mus_sesion(sid):
    try:
        return jsonify(_sesion_json(sid, request.args.get("v")))
    except FileNotFoundError:
        abort(404)


@app.delete("/api/musica/sesion/<sid>")
def api_mus_borrar(sid):
    mus("sesiones").borrar(sid)
    return jsonify(ok=True)


@app.post("/api/musica/sesion/<sid>/guardar")
def api_mus_guardar(sid):
    """Versión nueva con las notas editadas en el piano roll."""
    from musica.pieza import Pista
    p = request.get_json(silent=True) or {}
    pz, _ = mus("sesiones").pieza(sid, p.get("desde"))
    pistas = p.get("pistas") or []
    if len(pistas) != len(pz.pistas):
        return jsonify(error="La edición no coincide con las pistas."), 400
    for pista, ns in zip(pz.pistas, pistas):
        limpias = []
        for n in ns:
            try:
                s_, e_, h, v = float(n[0]), float(n[1]), int(n[2]), int(n[3])
            except (TypeError, ValueError, IndexError):
                continue
            if e_ > s_ >= 0 and 0 <= h <= 127:
                limpias.append([round(s_, 4), round(e_, 4), h, max(1, min(127, v))])
        pista.notas = sorted(limpias)
    k = mus("sesiones").añadir_version(sid, pz, "editado")
    return jsonify(_sesion_json(sid, k))


@app.post("/api/musica/sesion/<sid>/variar")
def api_mus_variar(sid):
    from musica.generador import variar
    p = request.get_json(silent=True) or {}
    pz, k0 = mus("sesiones").pieza(sid, p.get("desde"))
    i = int(p.get("pista", 0))
    if not 0 <= i < len(pz.pistas):
        abort(400)
    nueva = variar(pz, i, float(p.get("grado", 0.3)), p.get("semilla"))
    k = mus("sesiones").añadir_version(sid, nueva, f"variación de {pz.pistas[i].nombre} (v{k0 + 1})")
    return jsonify(_sesion_json(sid, k))


@app.post("/api/musica/sesion/<sid>/regenerar")
def api_mus_regenerar(sid):
    """Vuelve a generar UNA pista con la misma progresión (las demás se conservan)."""
    from musica import generador as G
    p = request.get_json(silent=True) or {}
    s = mus("sesiones")
    pz, k0 = s.pieza(sid, p.get("desde"))
    i = int(p.get("pista", 0))
    pet = G.Peticion(**{**G.Peticion().dict(), **(s.datos(sid)["info"].get("peticion") or {})})
    import numpy as np
    rng = np.random.default_rng(p.get("semilla"))
    acordes = [(a[2], a[3]) for a in pz.anotaciones.get("acordes", [])]
    notas, motor = G.generar_parte(pz.pistas[i].rol, pet, acordes, rng)
    pz.pistas[i].notas = sorted(notas)
    k = s.añadir_version(sid, pz, f"{pz.pistas[i].nombre} regenerada ({motor})")
    return jsonify(_sesion_json(sid, k))


@app.post("/api/musica/sesion/<sid>/bpm")
def api_mus_bpm(sid):
    """Cambia el tempo: mismas figuras y compases, otros segundos (versión nueva)."""
    import numpy as np
    p = request.get_json(silent=True) or {}
    s = mus("sesiones")
    pz, _ = s.pieza(sid, p.get("desde"))
    nuevo = float(min(max(float(p.get("bpm", pz.tempo)), 40), 220))
    f = pz.tempo / nuevo
    for pista in pz.pistas:
        pista.notas = [[round(a * f, 4), round(b * f, 4), h, v] for a, b, h, v in pista.notas]
    pz.pulsos = np.asarray(pz.pulsos) * f
    if pz.anotaciones.get("acordes"):
        pz.anotaciones["acordes"] = [[round(a[0] * f, 4), round(a[1] * f, 4), *a[2:]] for a in pz.anotaciones["acordes"]]
    d = s.datos(sid)
    d["info"].setdefault("peticion", {})["bpm"] = nuevo
    s._guardar(sid, d)
    k = s.añadir_version(sid, pz, f"tempo {nuevo:g} BPM")
    return jsonify(_sesion_json(sid, k))


@app.post("/api/musica/sesion/<sid>/corregir")
def api_mus_corregir(sid):
    from musica import evaluador as V
    s = mus("sesiones")
    p = request.get_json(silent=True) or {}
    pz, _ = s.pieza(sid, p.get("desde"))
    pet = s.datos(sid)["info"].get("peticion") or {}
    pz2, hist = V.corregir(pz, pet.get("escala"), complejidad=pet.get("complejidad"))
    aceptadas = [h for h in hist[1:] if not h.get("descartada")]
    if not aceptadas:
        return jsonify(**_sesion_json(sid), aviso="No hay correcciones que mejoren la puntuación: se deja como está.",
                       historia=hist)
    k = s.añadir_version(sid, pz2, "corregido", {"cambios": [c for h in aceptadas for c in h["cambios"]]})
    return jsonify(**_sesion_json(sid, k), historia=hist)


@app.post("/api/musica/sesion/<sid>/revisar")
def api_mus_revisar(sid):
    """Bucle de revisión con audio (render -> análisis -> corrección), en segundo plano."""
    p = request.get_json(silent=True) or {}

    def tarea(progreso):
        from musica import revision as R, generador as G
        import soundfile as sf
        s = mus("sesiones")
        pz, k0 = s.pieza(sid, p.get("desde"))
        pet = G.Peticion(**{**G.Peticion().dict(), **(s.datos(sid)["info"].get("peticion") or {})})
        with cola:
            fin, hist, audio = R.revisar(pz, pet, max_iter=int(min(max(int(p.get("iteraciones", 3)), 1), 5)),
                                         progreso=progreso)
        k = s.añadir_version(sid, fin, "revisado con audio", {"revision": [{kk: v for kk, v in h.items() if kk != "problemas"}
                                                                             for h in hist]})
        sf.write(str(s._c(sid) / f"v{k}.wav"), audio.T, 32000)
        return {"id": sid, "k": k, "historia": hist}
    return jsonify(trabajo=_trabajo_musica(tarea))


@app.get("/api/musica/sesion/<sid>/midi")
def api_mus_midi(sid):
    s = mus("sesiones")
    k = int(request.args.get("v", len(s.datos(sid)["versiones"]) - 1))
    ruta = s.midi(sid, k)
    import exportar
    info = exportar.verificar(ruta)
    pz, _ = s.pieza(sid, k)
    esperadas = sum(len(p.notas) for p in pz.pistas)
    if info["notas"] != esperadas:   # comprobación: el archivo contiene exactamente lo generado
        return jsonify(error=f"El MIDI escrito tiene {info['notas']} notas y la composición {esperadas}."), 500
    return send_file(ruta, as_attachment=True, download_name=f"AI MIDI Studio {sid} v{k + 1}.mid")


@app.get("/api/musica/sesion/<sid>/audio")
def api_mus_audio(sid):
    s = mus("sesiones")
    k = int(request.args.get("v", len(s.datos(sid)["versiones"]) - 1))
    ruta = s._c(sid) / f"v{k}.wav"
    if not ruta.exists():
        from musica import instrumentos as I
        import soundfile as sf
        pz, _ = s.pieza(sid, k)
        conf = {c["nombre"]: c.get("preset") for c in mus("instrumentos").lista()}
        presets = {p.nombre: conf.get(p.nombre) for p in pz.pistas if conf.get(p.nombre)}
        audio, _ = I.render_pieza(pz, 32000, presets)
        sf.write(str(ruta), audio.T, 32000)
    return send_file(ruta, conditional=True)


@app.post("/api/musica/sesion/<sid>/presets")
def api_mus_presets(sid):
    """La misma pista tocada con varios presets: claridad de notas, brillo y nivel (para elegir)."""
    from musica import instrumentos as I
    p = request.get_json(silent=True) or {}
    s = mus("sesiones")
    pz, _ = s.pieza(sid, p.get("desde"))
    i = int(p.get("pista", 0))
    textos = [str(x)[:60] for x in (p.get("presets") or [])][:5] or [I.PRESET_ROL.get(pz.pistas[i].rol, "lead")]
    import soundfile as sf
    filas = I.comparar_presets(pz.pistas[i], {t: t for t in textos}, sr=32000)
    for t, f in zip(textos, filas):
        if "error" not in f:
            a, _ = I.render_pista(pz.pistas[i], 32000, t)
            nombre = f"preset_{i}_{abs(hash(t)) % 10 ** 8}.wav"
            sf.write(str(s._c(sid) / nombre), a.T, 32000)
            f["audio"] = f"/api/musica/sesion/{sid}/archivo/{nombre}"
    return jsonify(pista=pz.pistas[i].nombre, resultados=filas)


@app.get("/api/musica/sesion/<sid>/archivo/<nombre>")
def api_mus_archivo(sid, nombre):
    if not re.fullmatch(r"[\w.\-]+", nombre):
        abort(400)
    return send_file(mus("sesiones")._c(sid) / nombre, conditional=True)


@app.get("/api/musica/sesion/<sid>/vital/<int:pista>")
def api_mus_vital(sid, pista):
    """Preset .vital del sonido usado para esa pista (sintetizador interno -> Vital)."""
    from musica import instrumentos as I
    from synth import vital
    import io
    pz, _ = mus("sesiones").pieza(sid, request.args.get("v"))
    if not 0 <= pista < len(pz.pistas) or pz.pistas[pista].bateria:
        abort(400)
    texto = request.args.get("preset") or I.PRESET_ROL.get(pz.pistas[pista].rol, "lead")
    data, _ = vital.exportar(I.parametros_rol(pz.pistas[pista].rol, texto), f"{pz.pistas[pista].nombre} ({texto})")
    return send_file(io.BytesIO(json.dumps(data).encode()), as_attachment=True,
                     download_name=f"{pz.pistas[pista].nombre} ({texto}).vital", mimetype="application/octet-stream")


@app.post("/api/musica/analizar")
def api_mus_analizar():
    """Análisis musical de un MIDI o de un audio (este se transcribe, con su confianza)."""
    from musica import analisis as A, pieza as PZ, transcripcion as TR
    f = request.files.get("archivo")
    if not f:
        return jsonify(error="Sube un MIDI o un audio."), 400
    ext = Path(f.filename or "").suffix.lower()
    tmp = MUSICA / "analisis"
    tmp.mkdir(parents=True, exist_ok=True)
    ruta = tmp / f"entrada{ext}"
    f.save(ruta)
    info = {}
    try:
        if ext in (".mid", ".midi"):
            pz = PZ.cargar_midi(ruta, Path(f.filename).stem)
        else:
            with cola:
                pz, info = TR.transcribir_instrumento(ruta, Path(f.filename).stem)
            info.pop("confianza_notas", None)
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"No se pudo leer: {e}"), 400
    from musica import evaluador as V
    return jsonify(analisis=A.analizar(pz), transcripcion=info, evaluacion=V.evaluar(pz), pieza=pz.dict())


@app.post("/api/musica/importar-analisis")
def api_mus_importar_analisis():
    """Abre en el Compositor un MIDI propio (para analizarlo, evaluarlo, variarlo o corregirlo)."""
    from musica import pieza as PZ, analisis as A
    f = request.files.get("archivo")
    if not f or Path(f.filename or "").suffix.lower() not in (".mid", ".midi"):
        return jsonify(error="Sube un archivo MIDI."), 400
    ruta = MUSICA / "analisis" / "importado.mid"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    f.save(ruta)
    pz = PZ.cargar_midi(ruta, Path(f.filename).stem)
    ton = A.analizar_tonalidad(pz)
    pz.anotaciones["tonalidad"] = {"tonica": ton["tonica"], "modo": ton["modo"]}
    pz.anotaciones["acordes"] = [a[:4] for a in A.acordes(pz)]
    info = {"peticion": {"escala": ton["escala"], "bpm": round(pz.tempo, 2), "genero": "", "compases": pz.n_compases()},
            "importado": f.filename}
    sid = mus("sesiones").nueva(pz, info, "importado")
    return jsonify(_sesion_json(sid))


# --- biblioteca de ejemplos y entrenamiento
@app.get("/api/musica/dataset")
def api_mus_dataset():
    d = mus("dataset")
    estado = request.args.get("estado", "ok")
    lst = d.lista(estado if estado != "todos" else "", genero=request.args.get("genero") or None)
    return jsonify(estadisticas=d.estadisticas(), estado=d.estado, items=lst[:300], total=len(lst))


@app.post("/api/musica/dataset/importar")
def api_mus_dataset_importar():
    fs = request.files.getlist("archivos")
    if not fs:
        return jsonify(error="Elige archivos MIDI o de audio."), 400
    carpeta = MUSICA / "subidas" / time.strftime("%Y%m%d-%H%M%S")
    carpeta.mkdir(parents=True, exist_ok=True)
    for f in fs:
        nombre = re.sub(r"[^\w.\- ]", "_", Path(f.filename or "archivo").name)
        f.save(carpeta / nombre)
    genero = request.form.get("genero", "")
    modo = request.form.get("transcribir", "instrumento")

    def tarea(progreso):
        with cola if modo == "cancion" else threading.Lock():
            res = mus("dataset").importar_archivos([carpeta], genero=genero, copiar=True, transcribir=modo)
        return {"resultados": [{k: r.get(k) for k in ("nombre", "estado", "motivo", "tipo", "tonalidad", "tempo", "confianza")}
                               for r in res]}
    return jsonify(trabajo=_trabajo_musica(tarea))


@app.post("/api/musica/dataset/<iid>")
def api_mus_dataset_item(iid):
    p = request.get_json(silent=True) or {}
    d = mus("dataset")
    if iid not in d.items:
        abort(404)
    if p.get("borrar"):
        d.quitar(iid)
    else:
        d.etiquetar(iid, p.get("genero"), p.get("etiquetas"))
    return jsonify(ok=True)


@app.post("/api/musica/entrenar")
def api_mus_entrenar():
    """Entrenamiento REAL: prepara las secuencias de tu biblioteca y entrena (ajuste fino del compositor
    instalado por defecto). Se puede parar y reanudar."""
    p = request.get_json(silent=True) or {}
    e = mus("entrenador")
    if e.estado.get("en_curso"):
        return jsonify(error="Ya hay un entrenamiento en marcha."), 409
    pasos = int(min(max(int(p.get("pasos", 1500)), 50), 100000))

    def tarea(progreso):
        from musica import entrenamiento as E
        if p.get("reiniciar"):
            for f in ("ultimo.pt", "mejor.pt", "estado.json"):
                (e.trabajo / f).unlink(missing_ok=True)
            e.estado = e._leer_estado()
        if p.get("preparar", True) or not (e.trabajo / "entreno.npz").exists():
            info = E.preparar(mus("dataset"), e.trabajo, progreso=lambda f, m: progreso(0.1 * f, m))
            if "entreno" not in info:
                raise ValueError("La biblioteca no tiene ejemplos en 4/4 suficientes para entrenar.")
        e.parar.clear()
        desde = E.RUTA_MODELO if (p.get("desde", "app") == "app" and E.RUTA_MODELO.exists()) else None
        e.entrenar(pasos, lote=int(p.get("lote", 16)), lr=float(p.get("lr", 1e-4 if desde else 3e-4)), desde=desde,
                   progreso=lambda f, m: progreso(0.1 + 0.85 * f, m))
        return {"estado": e.estado, "prueba": e.informe_prueba()}
    return jsonify(trabajo=_trabajo_musica(tarea))


@app.get("/api/musica/entrenar/estado")
def api_mus_entrenar_estado():
    e = mus("entrenador")
    e.estado = e._leer_estado() if not e.estado.get("en_curso") else e.estado
    reg = []
    f = e.trabajo / "registro.jsonl"
    if f.exists():
        reg = [json.loads(l) for l in f.read_text().splitlines()[-30:]]
    return jsonify(estado=e.estado, registro=reg)


@app.post("/api/musica/entrenar/parar")
def api_mus_entrenar_parar():
    mus("entrenador").parar.set()
    return jsonify(ok=True)


@app.post("/api/musica/entrenar/instalar")
def api_mus_entrenar_instalar():
    from musica import generador as G
    r = mus("entrenador").instalar(forzar=bool((request.get_json(silent=True) or {}).get("forzar")))
    if r.get("instalado"):
        G.recargar_compositor()
    return jsonify(r)


@app.route("/api/musica/instrumentos", methods=["GET", "POST", "DELETE"])
def api_mus_instrumentos():
    c = mus("instrumentos")
    p = request.get_json(silent=True) or {}
    if request.method == "POST":
        c.guardar(str(p.get("nombre", "Instrumento"))[:60], p.get("rol", "melodia"), str(p.get("preset", ""))[:80],
                  str(p.get("vital", ""))[:300], p.get("programa"), p.get("rango"), p.get("velocity"), str(p.get("notas", ""))[:300])
    elif request.method == "DELETE":
        c.borrar(str(p.get("nombre", "")))
    return jsonify(configuraciones=c.lista())


# ----------------------------------------------------------------------------- Centro de aprendizaje
_APR = None


def aprend():
    global _APR
    if _APR is None:
        import aprendizaje
        import modelo_notas
        from synth import inteligencia
        _APR = aprendizaje.Aprendizaje(PROYECTOS / "_aprendizaje")
        inteligencia.usar_modelo_usuario(_APR.raiz / "sonidos_usuario.joblib")
        modelo_notas.RUTA_PERSONAL = _APR.raiz / "notas_usuario.joblib"
    return _APR


@app.get("/api/aprendizaje")
def api_aprendizaje():
    from synth import inteligencia
    return jsonify(**aprend().estado(), clases=[{"id": c, "nombre": inteligencia.NOMBRES.get(c, c)} for c in inteligencia.CLASES])


@app.post("/api/aprendizaje/ajustes")
def api_aprendizaje_ajustes():
    p = request.get_json(silent=True) or {}
    k = {x: bool(p[x]) for x in ("auto", "aprender_ediciones") if x in p}
    return jsonify(ajustes=aprend().poner_ajustes(**k))


@app.post("/api/aprendizaje/entrenar")
def api_aprendizaje_entrenar():
    que = (request.get_json(silent=True) or {}).get("que", "sonidos")
    if que not in ("sonidos", "notas"):
        abort(400)
    if not aprend().entrenar_en_fondo(que):
        return jsonify(error="Ya está entrenando, espera a que termine."), 409
    return jsonify(ok=True)


@app.post("/api/aprendizaje/restaurar")
def api_aprendizaje_restaurar():
    que = (request.get_json(silent=True) or {}).get("que", "sonidos")
    if que not in ("sonidos", "notas"):
        abort(400)
    aprend().restaurar(que)
    return jsonify(ok=True)


@app.post("/api/aprendizaje/flp/<id_>")
def api_aprendizaje_flp(id_):
    """Enseña a la IA con el proyecto de FL Studio (.flp) de una canción ya convertida: sus notas reales."""
    import flp_lector
    carpeta = PROYECTOS / id_
    meta = leer_meta(carpeta) if carpeta.is_dir() else None
    sal = carpeta / "salida"
    if not meta or not (sal / "correccion.json").exists():
        abort(404)
    f = request.files.get("archivo")
    if not f or not (f.filename or "").lower().endswith(".flp"):
        return jsonify(error="Elige el archivo .flp de esta canción."), 400
    destino = sal / "proyecto_fl.flp"
    f.save(destino)
    try:
        v = flp_lector.verdad(destino)
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"No pude leer el proyecto: {e}"), 400
    ref = [n for x in v["melodicas"].values() for n in x]
    if not ref:
        return jsonify(error="El proyecto no tiene notas melódicas en el Playlist."), 400
    # ¿es la misma canción? ataques que coinciden (±50 ms, misma nota sin contar la octava)
    est = [n for p in json.loads((sal / "correccion.json").read_text())["pistas"] if not p["bateria"] for n in p["notas"]]
    import numpy as np
    porh = {}
    for n in ref:
        porh.setdefault(int(n[2]) % 12, []).append(n[0])
    porh = {k: np.array(sorted(x)) for k, x in porh.items()}
    coinciden = sum(1 for n in est if int(n[2]) % 12 in porh and np.min(np.abs(porh[int(n[2]) % 12] - n[0])) <= 0.05)
    parecido = coinciden / max(1, len(est))
    if parecido < 0.15:
        return jsonify(error=f"Este proyecto no parece la misma canción o el audio no se exportó desde el inicio "
                             f"(solo coincide el {parecido:.0%} de las notas). Exporta la canción completa desde el "
                             "compás 1 y conviértela de nuevo."), 400
    with cola:
        r = aprend().añadir_verdad(id_, sal, ref)
    return jsonify(ok=True, version_fl=v["version"], tempo=v["tempo"], notas_proyecto=v["notas"],
                   canales=list(v["melodicas"]), coinciden=round(parecido, 3), audio_en_playlist=v["audio_en_playlist"],
                   aprendizaje=r, estado=aprend().estado())


@app.post("/api/aprendizaje/sonido")
def api_aprendizaje_sonido():
    """Enséñale: un audio (subido, de la biblioteca o de una pista) + su categoría correcta."""
    import soundfile as sf
    from synth import servicio
    form = request.form if request.files or request.form else (request.get_json(silent=True) or {})
    clase = form.get("clase", "")
    origen, ruta = "", None
    if request.files.get("audio"):
        f = request.files["audio"]
        (aprend().raiz / "enseñados").mkdir(exist_ok=True)
        ruta = aprend().raiz / "enseñados" / f"{time.strftime('%Y%m%d-%H%M%S')}-{re.sub(r'[^\w.\- ]', '', Path(f.filename or 'audio.wav').name)[-60:] or 'audio.wav'}"
        f.save(ruta)
        origen = str(ruta)
    elif form.get("id"):
        b = biblioteca()
        ruta = b.audio_de(str(form["id"]))
        origen = f"bib:{form['id']}"
        if ruta is not None and clase:
            b.corregir_categoria(str(form["id"]), clase)
    elif form.get("proyecto") and form.get("pista") not in (None, ""):
        ruta = servicio.mejor_sample(PROYECTOS / form["proyecto"] / "salida", int(form["pista"]))
        origen = f"pista:{form['proyecto']}:{form['pista']}"
    if ruta is None or not Path(ruta).exists():
        return jsonify(error="No encuentro el audio de ese sonido."), 400
    try:
        import librosa
        y, sr = librosa.load(str(ruta), sr=None, mono=False, duration=15.0)
        n = aprend().añadir_sonido(y, sr, clase, origen)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(ok=True, ventanas=n, estado=aprend().estado())


@app.post("/api/biblioteca/favorito")
def api_bib_favorito():
    p = request.get_json(silent=True) or {}
    return jsonify(favoritos=biblioteca().marcar_favorito(str(p.get("id")), bool(p.get("si", True))))


@app.get("/api/biblioteca/favoritos")
def api_bib_favoritos():
    b = biblioteca()
    fav = b.favoritos()
    return jsonify(resultados=[{**b.item(i), "favorito": True} for i in fav if b.item(i)])


@app.post("/api/biblioteca/al-synth")
def api_bib_al_synth():
    """Abre un sonido de la biblioteca en el AI Synth Designer para reconstruirlo."""
    from synth import servicio
    it = biblioteca().item(str((request.get_json(silent=True) or {}).get("id")))
    if not it or it["tipo"] == "vital":
        return jsonify(error="Elige un sample de audio (los presets de Vital ya son presets)."), 400
    SYNTH.mkdir(exist_ok=True)
    with cola:
        sid = servicio.nueva(SYNTH, Path(it["ruta"]), it["nombre"][:60], {"tipo": "biblioteca", "id": it["id"]})
    return jsonify(_sesion_json(sid))


@app.get("/api/biblioteca/freesound")
def api_bib_freesound():
    from synth import busqueda
    clave = biblioteca().cfg.get("freesound_clave")
    if not clave:
        return jsonify(error="Añade tu clave de la API de Freesound en los ajustes de la biblioteca."), 400
    try:
        return jsonify(resultados=busqueda.freesound(str(request.args.get("q", ""))[:120], clave))
    except Exception as e:  # noqa: BLE001
        return jsonify(error=f"Freesound no respondió: {e}"), 502


@app.get("/api/synth/<sid>/exportar/<formato>")
def api_synth_exportar(sid, formato):
    from synth import servicio
    if formato == "wav":
        modo = request.args.get("modo", "nota")
        r = SYNTH / sid / f"render_{modo}.wav"
        if not r.exists():
            abort(404)
        return send_file(r, as_attachment=True, download_name=f"{servicio.estado(SYNTH, sid).get('nombre', 'synth')} ({modo}).wav")
    ruta, _ = servicio.exportar(SYNTH, sid, formato if formato in ("vital", "vital_original") else "json")
    return send_file(ruta, as_attachment=True, download_name=ruta.name)


@app.post("/api/synth/pista/<id_>/<int:pista>")
def api_synth_pista(id_, pista):
    """Preset reconstruido para una pista del proyecto (se guarda en salida/synth/ junto a su MIDI)."""
    from synth import servicio
    sal = PROYECTOS / id_ / "salida"
    if not (sal / "resumen.json").exists():
        abort(404)
    arch = "edicion.json" if (sal / "edicion.json").exists() else ("correccion.json" if (sal / "correccion.json").exists() else "resumen.json")
    pistas = json.loads((sal / arch).read_text())["pistas"]
    if not 0 <= pista < len(pistas):
        abort(404)
    SYNTH.mkdir(exist_ok=True)
    try:
        with cola:
            d = servicio.preset_de_pista(sal, SYNTH, pista, pistas[pista]["nombre"])
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(_sesion_json(d["id"]))


# --------------------------------------------------------------------------- rendimiento y mantenimiento
@app.post("/api/cancelar/<id_>")
def api_cancelar(id_):
    """Cancela una conversión en cola o en curso (se detiene al terminar el paso actual)."""
    t = trabajos.get(id_)
    if not t or t.get("estado") in ("listo", "error", "cancelado"):
        return jsonify(ok=False, error="Esa conversión ya terminó."), 400
    t["cancelar"] = True
    t["mensaje"] = "Cancelando… (se detiene al terminar el paso actual)"
    return jsonify(ok=True)


@app.get("/api/sistema")
def api_sistema():
    import sistema
    return jsonify(dispositivo=sistema.dispositivo(), uso=sistema.uso(PROYECTOS),
                   cola=[{"id": k, "estado": v.get("estado"), "mensaje": v.get("mensaje")} for k, v in trabajos.items()
                         if v.get("estado") in ("en_cola", "procesando")])


@app.post("/api/sistema/gpu")
def api_sistema_gpu():
    import sistema
    r = sistema.pedir_cuda()
    return jsonify(r), (200 if r["ok"] else 400)


@app.post("/api/sistema/limpiar")
def api_sistema_limpiar():
    import sistema
    return jsonify(sistema.limpiar(PROYECTOS, edad_export=0, edad_prop=0), uso=sistema.uso(PROYECTOS))


def limpieza_periodica():
    import sistema
    while True:
        try:
            r = sistema.limpiar(PROYECTOS)
            if r["borrados"]:
                print(f"Limpieza: {r['borrados']} temporales, {r['liberado_mb']} MB liberados", flush=True)
        except Exception as e:
            print("Limpieza:", e)
        time.sleep(3600)


@app.get("/api/version")
def api_version():
    return jsonify(version=version_actual(), actualizacion=estado_act)


@app.post("/api/actualizar")
def api_actualizar():
    """Instala un paquete de actualización (.zip con actualizacion.json) sin desinstalar nada."""
    import hashlib
    import zipfile
    if any(t.get("estado") in ("en_cola", "procesando") for t in trabajos.values()):
        return jsonify(error="Hay una conversión en marcha. Espera a que termine para actualizar."), 409
    if estado_act["estado"] in ("instalando", "reiniciando"):
        return jsonify(error="Ya se está instalando una actualización."), 409
    f = request.files.get("paquete")
    if not f or not f.filename.lower().endswith(".zip"):
        return jsonify(error="Elige el archivo .zip de actualización de Desmezcla."), 400
    tmp = BASE / ".actualizacion.zip"
    f.save(tmp)
    try:
        z = zipfile.ZipFile(tmp)
        man = json.loads(z.read("actualizacion.json"))
    except Exception:
        tmp.unlink(missing_ok=True)
        return jsonify(error="Ese archivo no es una actualización de Desmezcla (falta actualizacion.json)."), 400
    if man.get("producto") != "Desmezcla":
        tmp.unlink(missing_ok=True)
        return jsonify(error="Ese paquete no es de Desmezcla."), 400
    nueva, actual = str(man.get("version", "")), version_actual()
    if comparar_versiones(nueva, actual) <= 0 and request.form.get("forzar") != "1":
        tmp.unlink(missing_ok=True)
        return jsonify(error=f"Ya tienes la versión {actual}; el paquete es la {nueva or '?'}."), 409
    # comprobación de seguridad de cada archivo
    permitidos = set(man.get("archivos", []))
    for nombre in z.namelist():
        if nombre.endswith("/") or nombre == "actualizacion.json":
            continue
        partes = Path(nombre).parts
        if (nombre.startswith(("/", "\\")) or ".." in partes or ":" in nombre or nombre not in permitidos
                or Path(nombre).suffix.lower() not in EXT_ACTUALIZABLES or partes[0] in NO_TOCAR):
            tmp.unlink(missing_ok=True)
            return jsonify(error=f"El paquete contiene un archivo no permitido: {nombre}"), 400
        info = z.getinfo(nombre)
        if hashlib.sha256(z.read(nombre)).hexdigest() != man.get("sha256", {}).get(nombre):
            tmp.unlink(missing_ok=True)
            return jsonify(error=f"El paquete está dañado ({nombre} no coincide). Descárgalo otra vez."), 400
        if info.file_size > 200 * 1024 * 1024:
            tmp.unlink(missing_ok=True)
            return jsonify(error=f"Archivo demasiado grande en el paquete: {nombre}"), 400

    def instalar():
        try:
            estado_act.update(estado="instalando", mensaje="Guardando una copia de seguridad…")
            respaldo = BASE / ".respaldo" / actual
            req_antes = (BASE / "requirements.txt").read_bytes() if (BASE / "requirements.txt").exists() else b""
            for nombre in permitidos:
                if nombre.startswith("windows/"):
                    continue
                destino = BASE / nombre
                if destino.exists():
                    (respaldo / nombre).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(destino, respaldo / nombre)
            estado_act["mensaje"] = "Copiando la versión nueva…"
            for nombre in permitidos:
                datos = z.read(nombre)
                if nombre.startswith("windows/"):
                    # en Windows, el lanzador y el instalador viven en %LOCALAPPDATA%\Desmezcla
                    if os.name == "nt":
                        dest = BASE.parent / Path(nombre).name
                        try:
                            dest.write_bytes(datos)
                        except OSError:
                            pass
                    continue
                destino = BASE / nombre
                destino.parent.mkdir(parents=True, exist_ok=True)
                destino.write_bytes(datos)
                if nombre.endswith(".command"):
                    destino.chmod(0o755)
            z.close()
            tmp.unlink(missing_ok=True)
            if (BASE / "requirements.txt").read_bytes() != req_antes:
                # se instalan al reiniciar, antes de cargar numpy (asegurar_librerias)
                estado_act["mensaje"] = "Al reiniciar se instalarán librerías nuevas (puede tardar 1-2 minutos)…"
            estado_act.update(estado="reiniciando", mensaje=f"Versión {nueva} instalada. Reiniciando…")
            threading.Timer(1.0, reiniciar).start()
        except Exception as e:
            traceback.print_exc()
            estado_act.update(estado="error", mensaje=f"La actualización falló: {e}. Se guardó una copia en .respaldo/{actual}.")

    threading.Thread(target=instalar, daemon=True).start()
    return jsonify(ok=True, version=nueva)


def reiniciar():
    """Arranca una copia nueva del servidor (que espera a que este libere el puerto) y sale."""
    import subprocess
    args = [sys.executable, str(BASE / "app.py"), "--sin-navegador", "--esperar-puerto"]
    if "--sin-consola" in sys.argv:
        args.append("--sin-consola")
    banderas = 0x08000000 if os.name == "nt" else 0  # CREATE_NO_WINDOW
    subprocess.Popen(args, cwd=str(BASE), creationflags=banderas, start_new_session=os.name != "nt")
    os._exit(0)


def asegurar_librerias():
    """Antes de cargar numpy/librosa (en Windows no se pueden reemplazar mientras están en uso): versiones
    fijadas en requirements.txt y librerías que no cargan se reparan (sistema.reparar_si_hace_falta), siempre con
    las versiones fijadas como restricción para que pip no suba ninguna dependencia (p. ej. NumPy)."""
    try:
        import sistema
        sistema.reparar_si_hace_falta()
    except Exception:
        traceback.print_exc()


def esperar_puerto_libre(segundos=20):
    import socket
    fin = time.time() + segundos
    while time.time() < fin:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", PUERTO)) != 0:
                return
        time.sleep(0.3)


if __name__ == "__main__":
    if "--esperar-puerto" in sys.argv:
        esperar_puerto_libre()
    try:   # aceleración NVIDIA pedida desde la app: se instala antes de cargar PyTorch
        import sistema
        sistema.instalar_cuda_si_pedido()
    except Exception as e:
        print("No se pudo preparar la aceleración NVIDIA:", e)
    asegurar_librerias()   # librerías a medias o con otra versión (p. ej. NumPy 2.5 con numba): se reparan solas
    crear_ejemplo_si_vacio()
    preparar_app_mac()
    registrar_desinstalador_windows()
    try:
        aprend()   # usa los modelos que aprendieron de ti (si los hay)
    except Exception:
        traceback.print_exc()
    threading.Thread(target=limpieza_periodica, daemon=True).start()
    url = f"http://127.0.0.1:{PUERTO}"
    print(f"\n  AI MIDI Studio (Desmezcla) está abierta en {url}")
    print(f"  Tus proyectos se guardan en: {PROYECTOS}")
    print("  Para cerrar la app, cierra esta ventana o pulsa Ctrl+C.\n")
    if "--sin-consola" in sys.argv or sys.executable.lower().endswith("pythonw.exe"):
        threading.Thread(target=vigilar_inactividad, daemon=True).start()
    if "--sin-navegador" not in sys.argv:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    app.run(host="127.0.0.1", port=PUERTO, debug=False, threaded=True)
