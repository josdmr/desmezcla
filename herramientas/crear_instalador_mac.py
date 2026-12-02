#!/usr/bin/env python3
"""
Crea el paquete de Mac: Desmezcla_Mac_<versión>.zip

  python herramientas/crear_instalador_mac.py [carpeta_destino]

Mismos archivos que la actualización (crear_actualizacion.PATRONES), sin lo de Windows, dentro de una carpeta
«Desmezcla <versión>». Los .command van con permiso de ejecución (el Archivador de macOS lo respeta al descomprimir).
Instalación: clic derecho en instalar_mac.command > Abrir; crea .venv, instala las librerías y «AI MIDI Studio.app».
"""
import stat
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crear_actualizacion import BASE, PATRONES  # noqa: E402

NECESARIOS = ["instalar_mac.command", "desinstalar_mac.command", "Abrir Desmezcla.command", "mac_app.py", "app.py", "VERSION.txt", "requirements.txt"]
SOLO_WINDOWS = ("Desmezcla.exe", "LEEME - Windows.txt", "windows/")


def main():
    destino = Path(sys.argv[1]) if len(sys.argv) > 1 else BASE
    version = (BASE / "VERSION.txt").read_text().strip()
    archivos = sorted({p.relative_to(BASE).as_posix() for pat in PATRONES for p in BASE.glob(pat) if p.is_file()})
    archivos = [a for a in archivos if not a.startswith(SOLO_WINDOWS)]
    faltan = [a for a in NECESARIOS if a not in archivos]
    if faltan:
        sys.exit(f"Faltan archivos imprescindibles: {faltan}")
    raiz = f"Desmezcla {version}"
    salida = destino / f"Desmezcla_Mac_{version}.zip"
    with zipfile.ZipFile(salida, "w", zipfile.ZIP_DEFLATED) as z:
        for a in archivos:
            info = zipfile.ZipInfo.from_file(BASE / a, f"{raiz}/{a}")
            modo = 0o755 if a.endswith(".command") else 0o644
            info.external_attr = (stat.S_IFREG | modo) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, (BASE / a).read_bytes())
    print(f"{salida}  ({len(archivos)} archivos, {salida.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
