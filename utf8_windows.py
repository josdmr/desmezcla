"""
utf8_windows.py - En Windows, Python escribe y lee texto con la codificación del sistema (cp1252) salvo que se
indique otra. Eso rompe con símbolos como ♯ o ♭ ("UnicodeEncodeError: 'charmap' codec can't encode...") y
estropea acentos entre equipos. Al importar este módulo (lo primero que hace app.py):
  - Path.write_text / open(..., "w") sin codificación -> UTF-8
  - Path.read_text / open(..., "r") sin codificación -> UTF-8, y si el archivo es antiguo y no es UTF-8, se lee
    con la codificación del sistema (los proyectos guardados por versiones anteriores siguen abriéndose)
  - la consola no se cae por un carácter que no puede mostrar (lo sustituye)
En Mac y Linux no hace nada (allí ya es UTF-8).
"""
from __future__ import annotations

import builtins
import io
import locale
import os
import pathlib
import sys

ACTIVO = False


def _abrir_lectura(abrir, file, mode, buffering, errors, newline, closefd, opener):
    """Lee como UTF-8; si los bytes no lo son, vuelve a abrir con la codificación del sistema."""
    f = abrir(file, mode, buffering, "utf-8", errors, newline, closefd, opener)
    if isinstance(file, int) or "+" in mode:
        return f
    try:
        pos = f.buffer.tell()
        f.buffer.read().decode("utf-8")
        f.buffer.seek(pos)
        return f
    except UnicodeDecodeError:
        f.close()
        return abrir(file, mode, buffering, locale.getpreferredencoding(False), errors, newline, closefd, opener)
    except (OSError, ValueError, AttributeError):   # no se puede rebobinar (tubería, etc.): se queda en UTF-8
        try:
            f.buffer.seek(0)
        except Exception:  # noqa: BLE001
            pass
        return f


def _autocomprobar():
    import importlib.metadata
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = pathlib.Path(d) / "prueba.txt"
        p.write_text("Do♯ Si♭ ñ")
        assert p.read_text() == "Do♯ Si♭ ñ"
        assert p.read_text(encoding="utf-8") == "Do♯ Si♭ ñ"
        p.write_text("x", encoding="utf-8", errors="strict")
        with open(p, "w") as f:
            f.write("Fa♯")
        with open(p) as f:
            assert f.read() == "Fa♯"
        with p.open("w") as f:
            f.write("Mi♭")
    for dist in importlib.metadata.distributions():      # lo que hace werkzeug al arrancar
        dist.version
        break


def activar(forzar: bool = False):
    global ACTIVO
    if ACTIVO or (os.name != "nt" and not forzar) or sys.flags.utf8_mode:
        return
    abrir = io.open

    def open_utf8(file, mode="r", buffering=-1, encoding=None, errors=None, newline=None, closefd=True, opener=None):
        if encoding == "locale":          # Path.open() lo pasa así cuando no se indicó ninguna
            encoding = None
        if "b" in mode or encoding is not None:
            return abrir(file, mode, buffering, encoding, errors, newline, closefd, opener)
        if any(c in mode for c in "wax"):
            return abrir(file, mode, buffering, "utf-8", errors, newline, closefd, opener)
        return _abrir_lectura(abrir, file, mode, buffering, errors, newline, closefd, opener)

    builtins.open = open_utf8
    io.open = open_utf8

    escribir, leer = pathlib.Path.write_text, pathlib.Path.read_text

    # Las firmas cambian entre versiones (read_text admite newline solo desde Python 3.13): se reenvían por nombre
    # y solo lo que se pasó, para valer en 3.10-3.14.
    def write_text(self, data, encoding=None, **k):
        return escribir(self, data, encoding=encoding or "utf-8", **k)

    def read_text(self, encoding=None, **k):
        if encoding is not None:
            return leer(self, encoding=encoding, **k)
        datos = self.read_bytes()
        try:
            texto = datos.decode("utf-8")
        except UnicodeDecodeError:
            texto = datos.decode(locale.getpreferredencoding(False), k.get("errors") or "replace")
        if k.get("newline") is None:
            texto = texto.replace("\r\n", "\n").replace("\r", "\n")
        return texto

    originales = (builtins.open, io.open, pathlib.Path.write_text, pathlib.Path.read_text)
    pathlib.Path.write_text = write_text
    pathlib.Path.read_text = read_text
    # red de seguridad: si algo de lo anterior no encaja con esta versión de Python, se deshace (la app arranca
    # como antes en lugar de no arrancar)
    try:
        _autocomprobar()
    except Exception as e:  # noqa: BLE001
        builtins.open, io.open, pathlib.Path.write_text, pathlib.Path.read_text = originales
        print(f"utf8_windows: desactivado ({type(e).__name__}: {e})", file=sys.stderr)
        return
    for flujo in (sys.stdout, sys.stderr):
        try:
            flujo.reconfigure(errors="replace")
        except Exception:  # noqa: BLE001 - sin consola o flujo ya sustituido
            pass
    ACTIVO = True


activar()
