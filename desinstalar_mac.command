#!/bin/bash
# Desinstalador de Desmezcla (AI MIDI Studio) para Mac.
# Ábrelo con doble clic (o desde la app: Versión > Desinstalar). Quita la carpeta del programa en la que está este
# archivo: el código, su entorno de Python (.venv), «AI MIDI Studio.app» y los registros.
# Tus canciones (Música/Desmezcla) se conservan salvo que digas que sí a borrarlas.
# No toca el Python de python.org (otras apps pueden usarlo), ffmpeg, Vital ni sus presets.
# Todo va entre llaves: bash lee el script entero antes de empezar, así puede borrarse a sí mismo sin romperse.
{
set -u
DIR="$(cd "$(dirname "$0")" && pwd -P)"
MUSICA="$HOME/Music/Desmezcla"
PUERTO="${DESMEZCLA_PUERTO:-5173}"

echo ""
echo "  Desinstalar Desmezcla (AI MIDI Studio)"
echo "  --------------------------------------"
echo "  Se borrará la carpeta del programa:"
echo "    $DIR"
echo ""

# Seguridad: solo se borra una carpeta que de verdad es Desmezcla y no es tu carpeta personal ni un repositorio.
if [ ! -f "$DIR/app.py" ] || [ ! -f "$DIR/mac_app.py" ] || [ "$DIR" = "$HOME" ] || [ "$DIR" = "/" ] || [ -d "$DIR/.git" ]; then
    echo "  Esta carpeta no parece una instalación de Desmezcla; no se borra nada."
    echo "  (Pulsa Intro para cerrar.)"; read -r _
    exit 1
fi

printf "  ¿Desinstalar? Escribe s y pulsa Intro (cualquier otra cosa cancela): "
read -r resp
case "$resp" in s|S|si|sí|Si|Sí|SI|SÍ) ;; *) echo "  Cancelado. No se ha borrado nada."; exit 0 ;; esac

BORRAR_MUSICA=0
if [ -d "$MUSICA" ]; then
    echo ""
    echo "  Tus canciones convertidas están en: $MUSICA"
    printf "  ¿Borrarlas también? (no se puede deshacer) Escribe BORRAR para borrarlas, o Intro para conservarlas: "
    read -r resp2
    [ "$resp2" = "BORRAR" ] && BORRAR_MUSICA=1
fi

echo ""
echo "  Cerrando Desmezcla…"
curl -s -m 3 -X POST "http://127.0.0.1:$PUERTO/api/salir" >/dev/null 2>&1
sleep 1
pkill -f "$DIR/app.py" 2>/dev/null
pkill -f "$DIR/AI MIDI Studio.app" 2>/dev/null
sleep 1

# Canciones guardadas dentro del programa (solo si no había carpeta Música): se rescatan al Escritorio.
if [ -d "$DIR/proyectos" ] && [ "$BORRAR_MUSICA" = "0" ] && [ -n "$(ls -A "$DIR/proyectos" 2>/dev/null)" ]; then
    destino="$HOME/Desktop/Desmezcla - canciones"
    mv "$DIR/proyectos" "$destino" 2>/dev/null && echo "  Tus canciones guardadas en el programa se movieron a: $destino"
fi

echo "  Borrando el programa…"
rm -rf "$DIR"
if [ -e "$DIR" ]; then
    echo "  No se pudo borrar todo. Arrastra a la Papelera la carpeta: $DIR"
else
    echo "  Programa borrado."
fi

if [ "$BORRAR_MUSICA" = "1" ]; then
    rm -rf "$MUSICA"
    rm -f "$HOME/Music/relevancia_autocorreccion.json"
    echo "  Canciones borradas."
elif [ -d "$MUSICA" ]; then
    echo "  Tus canciones siguen en: $MUSICA"
fi

echo ""
echo "  Listo. Si arrastraste «AI MIDI Studio» al Dock, quítalo del Dock (clic derecho > Opciones > Eliminar del Dock)."
echo "  El Python de python.org se deja instalado porque otras apps pueden usarlo."
echo "  Ya puedes cerrar esta ventana."
exit 0
}
