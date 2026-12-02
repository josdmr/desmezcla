"""Desinstaladores: el de Mac se ejecuta en un HOME de prueba; el de Windows solo se revisa (aquí no hay PowerShell)."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
MAC = RAIZ / "desinstalar_mac.command"
WIN = RAIZ / "windows" / "desinstalar.ps1"


def _instalacion(tmp_path, git=False):
    home = tmp_path / "home"
    prog = home / "Descargas" / "Desmezcla 3.15.3"
    for d in (home / "Music" / "Desmezcla" / "cancion", home / "Desktop", prog / ".venv", prog / "AI MIDI Studio.app",
              prog / "proyectos" / "p"):
        d.mkdir(parents=True)
    for f in (prog / "app.py", prog / "mac_app.py", home / "Music" / "relevancia_autocorreccion.json"):
        f.write_text("x")
    if git:
        (prog / ".git").mkdir()
    shutil.copy(MAC, prog / MAC.name)
    return home, prog


def _correr(home, prog, entrada):
    env = {**os.environ, "HOME": str(home), "DESMEZCLA_PUERTO": "5999"}
    return subprocess.run(["bash", str(prog / MAC.name)], input=entrada, text=True, capture_output=True, env=env, timeout=60)


@pytest.mark.skipif(shutil.which("bash") is None, reason="sin bash")
def test_mac_cancelar_no_borra_nada(tmp_path):
    home, prog = _instalacion(tmp_path)
    r = _correr(home, prog, "n\n")
    assert r.returncode == 0 and prog.is_dir() and (prog / ".venv").is_dir()


@pytest.mark.skipif(shutil.which("bash") is None, reason="sin bash")
def test_mac_conserva_canciones_por_defecto(tmp_path):
    home, prog = _instalacion(tmp_path)
    r = _correr(home, prog, "s\n\n")
    assert r.returncode == 0, r.stdout + r.stderr
    assert not prog.exists()
    assert (home / "Music" / "Desmezcla" / "cancion").is_dir()
    assert (home / "Music" / "relevancia_autocorreccion.json").is_file()
    assert (home / "Desktop" / "Desmezcla - canciones" / "p").is_dir()   # rescatadas de dentro del programa


@pytest.mark.skipif(shutil.which("bash") is None, reason="sin bash")
def test_mac_borra_canciones_solo_si_se_escribe_borrar(tmp_path):
    home, prog = _instalacion(tmp_path)
    r = _correr(home, prog, "s\nBORRAR\n")
    assert r.returncode == 0
    assert not prog.exists() and not (home / "Music" / "Desmezcla").exists()
    assert not (home / "Music" / "relevancia_autocorreccion.json").exists()
    assert (home / "Music").is_dir() and (home / "Descargas").is_dir()   # nada fuera de lo suyo


@pytest.mark.skipif(shutil.which("bash") is None, reason="sin bash")
def test_mac_no_borra_un_repositorio(tmp_path):
    home, prog = _instalacion(tmp_path, git=True)
    r = _correr(home, prog, "\n")
    assert r.returncode == 1 and (prog / "app.py").is_file()


def test_windows_desinstalador_revision_estatica():
    assert WIN.read_bytes().startswith(b"\xef\xbb\xbf")   # Windows PowerShell 5.1 necesita BOM para leer las tildes
    s = WIN.read_text(encoding="utf-8-sig")
    assert s.count("{") == s.count("}") and s.count("(") == s.count(")")
    # se relanza desde TEMP (vive dentro de la carpeta que borra), cierra la app y solo toca lo suyo
    assert "-DesdeTemp" in s and "/api/salir" in s
    assert 'Join-Path $env:LOCALAPPDATA "Desmezcla"' in s
    assert "HKCU:\\Software\\Microsoft\\Windows\\CurrentVersion\\Uninstall\\Desmezcla" in s
    assert "$PyDir" in s and "QuietUninstallString" in s   # Python solo si está registrado dentro de la carpeta
    assert "if ($BorrarCanciones)" in s                    # canciones solo si se pidió
    assert "HKLM" not in s and "winget" not in s.split("param(")[1]   # no toca nada del sistema


def test_instalador_registra_el_desinstalador():
    s = (RAIZ / "windows" / "instalar.ps1").read_text(encoding="utf-8-sig")
    assert "Desinstalar Desmezcla.lnk" in s and "UninstallString" in s and "desinstalar.ps1" in s


def test_api_desinstalar_sin_desinstalador(tmp_path, monkeypatch):
    monkeypatch.setenv("DESMEZCLA_PROYECTOS", str(tmp_path))
    import importlib
    import app as A
    importlib.reload(A)
    monkeypatch.setattr(A, "desinstalador", lambda: None)
    r = A.app.test_client().post("/api/desinstalar")
    assert r.status_code == 404 and "desinstalador" in r.get_json()["error"]


def test_paquetes_incluyen_desinstaladores():
    import sys
    sys.path.insert(0, str(RAIZ / "herramientas"))
    import crear_actualizacion
    import crear_instalador_mac
    assert "windows/desinstalar.ps1" in crear_actualizacion.PATRONES
    assert "desinstalar_mac.command" in crear_instalador_mac.NECESARIOS
