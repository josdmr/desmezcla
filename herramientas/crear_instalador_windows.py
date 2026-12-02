#!/usr/bin/env python3
"""
Crea el instalador de Windows: Desmezcla_Windows_<versión>.zip

  python herramientas/crear_instalador_windows.py [carpeta_destino]

Mismos archivos que la actualización (crear_actualizacion.PATRONES) dentro de una carpeta «Desmezcla <versión>», con
Desmezcla.exe en la raíz. Desmezcla.exe busca a su lado app.py, VERSION.txt y windows\\instalar.ps1, y el instalador
copia todo lo que hay junto a él (menos windows, .venv y __pycache__) a %LOCALAPPDATA%\\Desmezcla\\app.
Python, PyTorch y el modelo de separación los descarga el instalador la primera vez.
"""
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crear_actualizacion import BASE, PATRONES  # noqa: E402

NECESARIOS = ["Desmezcla.exe", "app.py", "VERSION.txt", "windows/instalar.ps1", "windows/desinstalar.ps1", "requirements.txt"]


def main():
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE
    version = (BASE / "VERSION.txt").read_text().strip()
    archivos = sorted({p.relative_to(BASE).as_posix() for pat in PATRONES for p in BASE.glob(pat) if p.is_file()})
    faltan = [a for a in NECESARIOS if a not in archivos]
    if faltan:
        sys.exit(f"Faltan archivos imprescindibles: {faltan}")
    raiz = f"Desmezcla {version}"
    salida = destino / f"Desmezcla_Windows_{version}.zip"
    with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
        for a in archivos:
            z.write(BASE / a, f"{raiz}/{a}")
    print(f"{salida}  ({len(archivos)} archivos, {salida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
