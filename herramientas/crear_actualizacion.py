#!/usr/bin/env python3
"""
Crea el paquete de actualización de Desmezcla (sirve para Mac y Windows).

  python herramientas/crear_actualizacion.py [carpeta_destino]

Incluye solo el programa y los modelos (no Python ni librerías): ~10 MB.
La app lo instala desde "Actualizar" sin desinstalar nada ni tocar tus canciones.
"""
import hashlib
import json
import sys
import zipfile
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
PATRONES = ["*.py", "synth/*.py", "musica/*.py", "pruebas/*.py", "tests/*.py", "herramientas/*.py", "static/*", "modelos/*.joblib", "modelos/*.json", "requirements.txt",
            "VERSION.txt", "README.md", "LEEME - Windows.txt", "*.command",
            "plantillas/*", "Desmezcla.exe", "windows/instalar.ps1", "windows/desinstalar.ps1", "windows/desmezcla.ico",
            "windows/desmezcla.png"]


def main():
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE
    version = (BASE / "VERSION.txt").read_text().strip()
    archivos = sorted({p.relative_to(BASE).as_posix() for pat in PATRONES for p in BASE.glob(pat) if p.is_file()})
    sha = {a: hashlib.sha256((BASE / a).read_bytes()).hexdigest() for a in archivos}
    manifiesto = {"producto": "Desmezcla", "version": version, "archivos": archivos, "sha256": sha}
    salida = destino / f"Desmezcla_actualizacion_{version}.zip"
    with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("actualizacion.json", json.dumps(manifiesto, indent=1))
        for a in archivos:
            z.write(BASE / a, a)
    print(f"{salida}  ({len(archivos)} archivos, {salida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
