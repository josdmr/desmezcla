#!/bin/bash
# AI MIDI Studio con ventana de Terminal (para ver los mensajes si algo falla). Para cerrarla: Ctrl+C o «Salir».
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR" || exit 1
if [ ! -d .venv ]; then
  echo "AI MIDI Studio no está instalada: primero clic derecho en instalar_mac.command > Abrir."
  read -r -p "Pulsa Intro para cerrar..." _; exit 1
fi
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
caffeinate -i python app.py
