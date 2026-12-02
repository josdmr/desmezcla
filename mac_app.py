"""
mac_app.py - Crea "AI MIDI Studio.app" (Mac): abre la app sin ventana de Terminal.

Se genera desde aquí (y no se copia) para que llegue también con el actualizador de la app.
"""
from pathlib import Path

INFO_PLIST = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">\n<plist version="1.0">\n<dict>\n  <key>CFBundleName</key><string>AI MIDI Studio</string>\n  <key>CFBundleDisplayName</key><string>AI MIDI Studio</string>\n  <key>CFBundleIdentifier</key><string>local.aimidistudio.desmezcla</string>\n  <key>CFBundleExecutable</key><string>AI MIDI Studio</string>\n  <key>CFBundlePackageType</key><string>APPL</string>\n  <key>CFBundleShortVersionString</key><string>{version}</string>\n  <key>LSMinimumSystemVersion</key><string>11.0</string>\n  <key>LSUIElement</key><true/>\n  <key>NSHighResolutionCapable</key><true/>\n</dict>\n</plist>\n'

LANZADOR = '#!/bin/bash\n# AI MIDI Studio para Mac: abre la app en el navegador, sin ventana de Terminal.\n# Se cierra sola cuando nadie la usa (20 min sin la página abierta y sin conversiones).\nDIR="$(cd "$(dirname "$0")/../../.." && pwd)"\ncd "$DIR" || exit 1\nif [ ! -d .venv ]; then\n  osascript -e \'display alert "AI MIDI Studio no está instalada" message "Primero haz clic derecho en instalar_mac.command y elige Abrir."\'\n  exit 1\nfi\nif curl -s -o /dev/null --max-time 2 http://127.0.0.1:5173/api/version; then\n  open http://127.0.0.1:5173\n  exit 0\nfi\nsource .venv/bin/activate\nexport PYTORCH_ENABLE_MPS_FALLBACK=1\n# caffeinate: el Mac no se duerme mientras convierte (se libera al cerrar la app)\nexec caffeinate -i python app.py --sin-consola >> desmezcla.log 2>&1\n'


def escribir(carpeta: Path) -> Path:
    """Escribe <carpeta>/AI MIDI Studio.app (la app debe quedar junto a app.py)."""
    app = Path(carpeta) / "AI MIDI Studio.app" / "Contents"
    (app / "MacOS").mkdir(parents=True, exist_ok=True)
    vt = Path(__file__).resolve().parent / "VERSION.txt"
    version = vt.read_text().strip() if vt.exists() else "0"
    (app / "Info.plist").write_text(INFO_PLIST.replace("{version}", version))
    ejecutable = app / "MacOS" / "AI MIDI Studio"
    ejecutable.write_text(LANZADOR)
    ejecutable.chmod(0o755)
    return app.parent
