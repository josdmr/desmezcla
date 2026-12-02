#!/bin/bash
# AI MIDI Studio (Desmezcla) para Mac: instalación (solo la primera vez, unos 10 minutos).
# Clic derecho en este archivo > Abrir. Crea un entorno de Python propio (.venv) en esta carpeta, instala las
# librerías y crea "AI MIDI Studio.app". No toca tu sistema salvo, si no tienes Python, instalar el de python.org.
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR" || exit 1
exec > >(tee -a instalacion.log) 2>&1
echo "== AI MIDI Studio: instalación $(cat VERSION.txt 2>/dev/null) ($(date)) =="

# 1. cuarentena de macOS (la carpeta viene de internet)
xattr -dr com.apple.quarantine "$DIR" 2>/dev/null

fallo() {
  echo ""; echo "ERROR: $1"; echo "Detalles en instalacion.log (en esta carpeta)."
  osascript -e "display alert \"No se pudo instalar AI MIDI Studio\" message \"$1\"" >/dev/null 2>&1
  read -r -p "Pulsa Intro para cerrar..." _; exit 1
}

# 2. Python 3.10-3.13, nativo (en Apple Silicon tiene que ser arm64 para usar la GPU de Apple)
ARM=0; [ "$(sysctl -n hw.optional.arm64 2>/dev/null)" = "1" ] && ARM=1
PY=""
for v in 3.12 3.11 3.13 3.10; do
  for c in "/Library/Frameworks/Python.framework/Versions/$v/bin/python$v" "/opt/homebrew/bin/python$v" "/usr/local/bin/python$v" "$(command -v python$v)"; do
    [ -n "$c" ] && [ -x "$c" ] || continue
    m="$("$c" -c 'import platform; print(platform.machine())' 2>/dev/null)"
    if [ "$ARM" = "1" ] && [ "$m" != "arm64" ]; then continue; fi
    PY="$c"; break 2
  done
done
if [ -z "$PY" ]; then
  echo "No hay un Python 3.10-3.13 nativo. Se instala Python 3.12 de python.org (pedirá tu contraseña del Mac)."
  PKG="/tmp/python-3.12.10-macos11.pkg"
  curl -L --fail -o "$PKG" "https://www.python.org/ftp/python/3.12.10/python-3.12.10-macos11.pkg" || fallo "No se pudo descargar Python. Comprueba la conexión."
  sudo installer -pkg "$PKG" -target / || fallo "No se pudo instalar Python."
  PY="/Library/Frameworks/Python.framework/Versions/3.12/bin/python3.12"
  [ -x "$PY" ] || fallo "Python no quedó instalado."
fi
echo "Python: $PY ($("$PY" --version 2>&1), $("$PY" -c 'import platform; print(platform.machine())'))"

# 3. entorno propio y librerías
if [ -d .venv ] && ! .venv/bin/python -c 'import sys' 2>/dev/null; then rm -rf .venv; fi
[ -d .venv ] || "$PY" -m venv .venv || fallo "No se pudo crear el entorno de Python."
VPY="$DIR/.venv/bin/python"
"$VPY" -m pip install --upgrade pip || fallo "No se pudo actualizar pip."
"$VPY" -m pip install torch torchaudio || fallo "No se pudo instalar PyTorch."
"$VPY" -m pip install -r requirements.txt || fallo "No se pudieron instalar las librerías."
"$VPY" -m pip install --no-deps basic-pitch || fallo "No se pudo instalar Basic Pitch."
"$VPY" -c 'import torch, librosa, flask, pretty_midi, basic_pitch' || fallo "Las librerías se instalaron pero no cargan."
if [ "$ARM" = "1" ]; then
  "$VPY" -c 'import torch; print("GPU de Apple (MPS):", torch.backends.mps.is_available())'
fi

# 4. app sin Terminal y lanzadores
"$VPY" -c 'import mac_app; mac_app.escribir(".")' || fallo "No se pudo crear AI MIDI Studio.app."
chmod +x ./*.command 2>/dev/null
xattr -dr com.apple.quarantine "$DIR/AI MIDI Studio.app" 2>/dev/null

echo ""; echo "Listo. Abre «AI MIDI Studio.app» (puedes arrastrarla al Dock)."
open "$DIR/AI MIDI Studio.app"
