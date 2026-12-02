# ia_a_midi — Música (generada por IA) → MIDI multipista

1. **Separa stems** con Demucs `htdemucs_6s`: batería, bajo, guitarra, piano, voz, otros.
2. **Transcribe notas** de cada stem con Basic Pitch (tiempos exactos, sin cuantizar, con pitch bends).
3. **Reconstruye el reparto** (IA): Demucs se equivoca mucho con los sintetizadores de la música
   hecha por IA (un bajo acaba repartido entre "bajo", "otros" y "piano"). Un modelo aprendido mira
   cada nota en TODOS los stems (energía, timbre, registro, acordes, contexto de la línea) y la lleva
   a su instrumento. Las pistas salen ordenadas por papel: Voz · Melodía · Acordes · Guitarra /
   Arpegio · Piano · Bajo, y cada una recorta su sonido del stem de donde sale.
4. **Batería** → bombo, caja, hi-hat cerrado/abierto, platos, toms (canal 10 General MIDI).
5. Guarda: `cancion.mid` (todo), `por_stem/*.mid`, `stems/*.wav` y `resumen.json`.

## Mac (la forma fácil)

1. Descomprime la carpeta (por ejemplo, en Documentos).
2. Clic derecho en **`instalar_mac.command`** → **Abrir** (solo la primera vez, unos 10 min). Quita la
   "cuarentena" de macOS a la carpeta y, en Apple Silicon, se asegura de instalar la versión nativa (GPU de Apple).
3. Abre **`AI MIDI Studio.app`** (puedes arrastrarla al Dock): abre la app en el navegador sin ventana de Terminal,
   evita que el Mac se duerma mientras convierte y se cierra sola cuando no la usas. Con Terminal (para ver
   mensajes si algo falla): **`Abrir Desmezcla.command`**.
4. Arrastra una canción, pulsa **Convertir a MIDI** y espera.
   Verás las notas de cada instrumento en colores, podrás escucharlas encima de la
   canción original (o de un stem) y descargar el `.mid`.

Tus canciones se guardan en `~/Music/Desmezcla`. Nada se sube a internet; solo la primera
conversión descarga el modelo de separación (unos 200 MB).

Atajos: **espacio** reproduce/pausa, **Inicio** vuelve al principio, **Cmd + rueda** hace zoom,
clic en una nota la hace sonar, clic en una pista la resalta, **M** silencia, **S** la deja sola,
doble clic en una pista descarga el MIDI de ese stem.

## Windows 10 / 11 (un clic)

Descomprime `Desmezcla_Windows.zip` y haz doble clic en **`Desmezcla.exe`**. La primera vez
abre un instalador con barra de progreso (Python propio, PyTorch —con aceleración si hay
NVIDIA—, modelo de separación y accesos directos). Después se abre con el icono del escritorio.
Detalles en `LEEME - Windows.txt`. El código del lanzador está en `windows/lanzador.c`.

## Desinstalar

- **Windows:** Configuración → Aplicaciones → Aplicaciones instaladas → **Desmezcla** → Desinstalar; o el acceso
  **Desinstalar Desmezcla** del menú Inicio; o, dentro de la app, **Versión → Desinstalar Desmezcla…**.
- **Mac:** doble clic en **`desinstalar_mac.command`** (en la carpeta del programa) o, dentro de la app,
  **Versión → Desinstalar Desmezcla…**. Si arrastraste la app al Dock, quítala del Dock.

Se quitan el programa, su Python propio (en Windows, solo si lo instaló Desmezcla dentro de su carpeta), las
librerías, los registros y los accesos directos. **Tus canciones se conservan** salvo que lo pidas expresamente
(en Windows, casilla «Borrar también mis canciones»; en Mac, escribir `BORRAR`). No se tocan ffmpeg, Vital ni sus
presets, ni el Python de python.org en Mac (otras apps pueden usarlo).

## Lo nuevo

### 3.15.3 · Desinstalador

- **Windows** (`windows/desinstalar.ps1`): ventana de confirmación; cierra Desmezcla, quita `%LOCALAPPDATA%\Desmezcla`,
  el Python 3.12 propio (solo si Windows lo tiene registrado dentro de esa carpeta), los accesos directos que apuntan a
  Desmezcla y la entrada de «Aplicaciones instaladas». Se copia a `%TEMP%` para poder borrar la carpeta en la que vive.
  El instalador crea ahora la entrada de «Aplicaciones instaladas» y el acceso «Desinstalar Desmezcla»; quien
  actualice desde la app la recibe al abrirla (solo para su usuario, sin permisos de administrador).
- **Mac** (`desinstalar_mac.command`): pide confirmación en Terminal y borra la carpeta del programa (con `.venv` y
  `AI MIDI Studio.app`). Se niega si la carpeta no parece una instalación de Desmezcla o es un repositorio git.
- En la app: **Versión → Desinstalar Desmezcla…** (`POST /api/desinstalar`) abre el desinstalador y cierra la app.
- Si las canciones estaban guardadas dentro del programa (sin carpeta Música), se mueven al Escritorio
  («Desmezcla - canciones») en vez de borrarse.
- Probado: el de Mac, en un HOME simulado en Linux (cancelar, conservar, borrar, carpeta que no es Desmezcla);
  el de Windows **solo con revisión estática**: aquí no hay PowerShell ni Windows, así que no se ha ejecutado.

### 3.15.2 · Piano roll por canal, vista previa en el Channel Rack y barra de ayuda
- **Piano roll por canal:** al elegir una pista en el Channel Rack, el piano roll se ajusta a su rango de notas: notas
  más grandes, con nombre, y las demás pistas de fondo. La ventana muestra su título («Piano roll · Bajo»). Otro clic
  en la pista vuelve a mostrar todas.
- **Vista previa en el Channel Rack:** cada canal muestra sus notas en miniatura a lo largo de la canción.
- **Barra de ayuda:** una pantalla LCD en la barra superior explica el control que está bajo el ratón.
- **Regla:** marcas de cada tiempo y el bucle resaltado.

### 3.15.1 · Interfaz con aspecto de estudio (DAW)
Toda la app pasa a un tema oscuro de estudio, inspirado en FL Studio pero sin usar sus gráficos. El tema claro sigue
disponible con el botón **Tema**.
- **Barra superior fija:** transporte (inicio, reproducir, parar) y pantallas LCD de posición, tempo y versión, junto a
  las secciones de la app.
- **Explorador a la izquierda:** nueva canción y tus canciones.
- **Channel Rack:** cada pista con un LED que muestra si suena, su color, Mute y Solo.
- **Piano roll como ventana principal:** notas con borde y nombre, y carril de velocity siempre visible. Solo se
  edita en modo «Editar notas».
- **Playlist:** las partes como clips de pattern con su franja de título y las notas en miniatura.
- **Sin cambios de comportamiento:** solo cambian el aspecto y la disposición; las funciones y los atajos son los
  mismos.

### 3.15 (beta) · Motor de expresión: versión «Expresiva» con glide y vibrato medidos
**Qué cambia:** glide y vibrato salen de la Corregida y van a una versión aparte, **Expresiva** (`expresion.py`,
`salida/expresion.json` + `salida/expresion/<nombre> (expresiva).mid`). La Corregida queda limpia (el paso
«articulaciones» del corrector viene desactivado) y la Expresiva nunca la modifica. Se crea sola al convertir y se puede
rehacer con el botón **Expresiva** del editor (`POST /api/expresion/<id>`).

**Cómo:** la detección es la de la 3.14 (`articulacion.analizar`, solo líneas de una voz, sin piano ni batería). Lo
nuevo es la curva: en vez de una forma de modelo (coseno para el glide, senoide para el vibrato), el pitch bend sigue la
**altura medida en el stem** (YIN con ventana adaptativa, 200 bends/s):
- **glide:** conserva el sobrepaso (hasta 150 cents fuera del intervalo) y dura hasta que la altura se asienta (±10 cents
  durante 30 ms);
- **vibrato:** su entrada real; se cierra en cruces por cero (sin saltos) o, si no los hay, con un coseno de 20 ms;
- **una curva por canal:** el glide gana, y el vibrato que choca con él se corta con envolvente;
- **afinación:** el desvío fijo de la grabación se resta (no es expresión).

**Rango de pitch bend:** ±2 sin RPN cuando basta. Si no, el MIDI declara ±12 o ±24 con el RPN 0 estándar antes de la
primera nota y la pista lleva `compatibilidad_bend` = «NO garantizada». **No se ha comprobado con una importación real
en FL Studio.**

**Medición** (`herramientas/medir_expresion.py`, 80 frases sintetizadas con verdad exacta). El MIDI exportado se lee con
un lector independiente (`pruebas/midi_lector.py`) y se compara la altura que sonaría con la tocada; la detección y las
notas son las mismas en las tres columnas.
- **Desarrollo:** 20 frases de sierra.
- **Prueba:** 60 frases de FM, supersaw y pulso con ruido, que no se usaron para elegir ninguna constante.

| Fracción de cuadros bien (mediana del error) | Sin bend | Modelo 3.14 | **Medida 3.15** |
|---|---|---|---|
| Prueba · dentro de los glides, a ≤ 50 cents | 0,613 (24,0) | 0,964 (11,3) | **0,994 (3,8)** |
| Prueba · dentro de los vibratos, a ≤ 25 cents | 0,562 (26,1) | 0,950 (4,1) | **0,997 (2,4)** |
| Prueba · toda la frase, a ≤ 25 cents | 0,792 | 0,947 | **0,993** |
| Desarrollo · glides / vibratos | 0,569 / 0,665 | 0,949 / 0,961 | **0,993 / 1,000** |

**Límites:**
- Son frases limpias de una voz sintetizadas aquí. El glide sintético tiene forma de coseno, la misma del modelo 3.14,
  así que en glides la ventaja medida viene sobre todo del sobrepaso y del final.
- El banco de articulaciones de la 3.14 (80 frases, otros timbres) se perdió con el reinicio del entorno, así que estas
  cifras no son comparables con las de la tabla de la 3.14.
- No hay medición en canciones reales.
- El reproductor del navegador no toca el pitch bend: la diferencia se oye en el MIDI exportado.

### 3.14 (beta) · La velocity ya no quita notas, glide y vibrato, y modelo de notas reentrenado
**Problema medido en la 3.13:** la velocity nueva entraba en las decisiones sobre qué notas existen: modelo de notas
(usa `v/127` y la diferencia con las notas de debajo como datos de entrada), reglas con umbrales fijos (`v < 45`,
`v < 90`, `v < 100`), tonalidad, acordes, duraciones, estilo y el ajuste inicial de la escucha. Esos modelos se
entrenaron con la velocity antigua: con la nueva recibían datos de otra distribución y cambiaban decisiones.
Ejemplo: en tus canciones la regla «sin sonido» pasó de destruir 19 notas correctas a 61; uyyn nota+final 0,230 → 0,191.

**Solución:** dos velocities separadas. La de **decisión** (la medida acústica con la que se entrenó todo) la usan el
corrector y la escucha; la **musical** (motor de velocity) se escribe al final en el MIDI y en las versiones, y la
de decisión queda guardada aparte (`v_decision`) para que volver a corregir decida igual.
`DESMEZCLA_VEL_DECISION=musical` vuelve al comportamiento de la 3.13.

**Medido** («destruida» = estaba en la partitura y ya no queda ninguna nota igual; desarrollo: tus 8 canciones, b2test;
prueba final: banco, no mirado durante el desarrollo):

| | 3.12 | 3.13 | 3.14 |
|---|---|---|---|
| Tus 8 canciones · F1 / nota+final | 0,363 / 0,284 | 0,361 / 0,279 | **0,363 / 0,284** |
| Banco, mezclas · F1 / recall | 0,687 / **0,669** | **0,691** / 0,660 | 0,687 / **0,669** |
| Banco, mezclas · correctas destruidas por «modelo» | **192** | 244 | **192** |
| Banco, mezclas · velocity (correlación) | 0,28 | 0,55 | 0,54 |
| Banco, stems limpios · F1 / nota+final | 0,954 / 0,529 | **0,962 / 0,855** | 0,954 / 0,847 |
| Banco, stems limpios · velocity | 0,57 | 0,86 | 0,86 |

Las notas son exactamente las de la 3.12 y la velocity es la de la 3.13. El precio: en los bancos sintéticos la 3.13
tenía +0,004 a +0,008 de F1 porque la velocity nueva también ayudaba a descartar notas falsas (con más notas correctas
destruidas).

**Modelo de notas reentrenado con la velocity musical como dato propio** (dos columnas más: su valor y su nivel
relativo a la mediana de su stem; la de decisión sigue igual). Misma receta que el modelo anterior (entreno + b2train +
tus 8 canciones, 94.016 notas, validación cruzada por canción, mismos hiperparámetros). En la validación cruzada casi no
cambiaba (F1 simulado 0,6845 → 0,6854), así que antes de aceptarlo se midió con el programa completo:

| | Modelo anterior | Modelo + velocity | (3.13) |
|---|---|---|---|
| Desarrollo · b2test · F1 / correctas destruidas por el modelo | 0,512 / 679 | **0,518 / 590** | 0,519 / — |
| Desarrollo · limpios b2test · F1 / destruidas | 0,914 / 149 | **0,916 / 97** | 0,913 / 193 |
| **Prueba · banco mezclas** · F1 / nota+final / recall | 0,687 / 0,420 / 0,669 | **0,689 / 0,425 / 0,671** | 0,691 / 0,428 / 0,660 |
| **Prueba · banco mezclas** · correctas destruidas | 192 | **179** | 244 |
| **Prueba · banco limpios** · F1 / nota+final / recall | 0,954 / 0,847 / 0,952 | **0,960 / 0,854 / 0,963** | 0,962 / 0,855 / 0,953 |
| **Prueba · banco limpios** · correctas destruidas | 75 | **35** | 77 |
| Tus 8 canciones (estilo electrónica: decide el corrector de estilo) | 0,363 | 0,363 (igual) | 0,361 |

Recupera casi toda la ventaja de la 3.13 destruyendo **menos** notas correctas que cualquier versión anterior.
Coste: calcular la velocity dentro del corrector añade unos 5–15 s por canción. El modelo personal del Centro de
aprendizaje sigue con las medidas de siempre (es compatible con lo que ya aprendió) y ahora usa la velocity de decisión.

**Probado y descartado: la velocity musical en el corrector del estilo «Electrónica»** (el que decide en tus canciones).
Misma validación que lo creó (cada canción fuera, umbrales elegidos sin mirarla): F1 0,3321 → 0,3299 y notas correctas
destruidas 296 → 331. Tiene sentido musical: en tus proyectos de FL casi todas las notas tienen la misma velocity, así
que lo que cambia de volumen en el audio (sidechain, automatizaciones de filtro y volumen) no es fuerza de la nota y no
ayuda a distinguir una nota real de un re-ataque. El corrector de estilo se queda como estaba.

**Matemática acústica probada y descartada:** la regla «fugas» destruye 219 notas reales en tus canciones (borra bien
2.220). Hipótesis: una fuga de la separación es una copia atenuada del mismo sonido (mismas proporciones entre los
parciales k·f0, k = 1..6, y misma envolvente) y un segundo instrumento tiene otro timbre. Se cumple en la mediana
(desviación de la forma armónica 5,9 frente a 4,7 dB; nivel propio −16 frente a −21 dB), pero las clases se solapan:
ninguna protección mejora el balance (la mejor recupera 16 notas a cambio de 87 falsas). No se añadió.

**Articulaciones** (`articulacion.py`, paso «articulaciones» del corrector; en la 3.14 activo por defecto en líneas de una voz, desde la 3.15 desactivado: glide y vibrato van a la versión Expresiva).
Tus proyectos de FL no tienen ninguna nota «slide» ni afinación fina (3.688 notas), así que se construyó un banco con
verdad exacta: 80 frases de bajo y lead sintetizadas por fase continua (φ = 2π∫f0 dt), con glide/portamento, legato,
staccato, vibrato y scoop. Desarrollo: sierra, cuadrada, triangular; **prueba**: FM, supersaw, sierra con reverb y pulso
con ruido (timbres que no se usaron para ajustar nada). Problema medido en la app: solo el **29 %** de las notas a las
que se llega con glide salía bien (el glide se troceaba en notas y el inicio se ponía al llegar).
Matemática acústica: f0 con YIN (ventana de ~2,2 periodos de la nota más grave) en cents; tramos estables a ±30 cents
de un semitono (media de ~100 ms, absorbe el vibrato); entre dos tramos, **glide** si el sonido es continuo, la altura
se mueve de forma monótona, no hay hueco de energía y no hay ataque nuevo (SuperFlux, Böck y Widmer 2013: un parcial
que se desplaza no cuenta como ataque; umbral elegido en desarrollo). La nota de destino empieza donde empieza el
deslizamiento (como el portamento de FL) y los trozos se quitan. **Vibrato**: senoide de 3-9 Hz por mínimos cuadrados.

| Banco de articulaciones | Antes | Con articulaciones |
|---|---|---|
| Desarrollo · F1 de notas | 0,777 | **0,873** |
| **Prueba** (otros timbres) · F1 | 0,691 | **0,753** (20 mejor, 2 peor) |
| Prueba · notas a las que se llega con glide | 0,20 | **0,45** |
| Prueba · glide detectado: precisión / recall / error de duración | — | 0,79 / 0,33 / 49 ms |
| Prueba · vibrato detectado: precisión / recall / error | — | 0,83 / 0,43 / 0,06 Hz y 11 cents |
| Música real sin glides (banco limpios, banco mezclas, tus 8 canciones) | | **idéntico** |

Por timbre en la prueba: supersaw 0,680 → 0,784, pulso con ruido 0,757 → 0,844, FM 0,804 → 0,854; **sierra con reverb
larga 0,523 → 0,529** (la cola se mezcla con la nota siguiente y no hay una sola voz que seguir: límite conocido).
No se entregan todavía (precisión insuficiente en desarrollo): scoop (17 %), legato (51 %) y staccato (recall 23 %).
Un primer intento cortaba el final de una nota de guitarra al «legato» siguiente (la cuerda sigue sonando): se corrigió
antes de activarlo; el piano se excluye (no puede deslizar).

**Glide y vibrato en el MIDI (pitch bend).** La nota de destino de un glide empieza con el bend en la altura de origen y
vuelve a 0 con la misma forma (coseno); el vibrato es la senoide medida, con su frecuencia, profundidad y **fase** (queda
en sincronía con el audio) y 150 ms de entrada. Si la pista necesita más de ±2 semitonos, el MIDI declara ±12 con el
RPN 0 estándar antes de cualquier nota, y el preset de Vital de esa pista lleva `pitch_bend_range` = 12. Va en todos los
MIDI (descarga de cada versión, paquete de FL, Export Center); la voz conserva sus propios bends; una articulación cuya
nota se editó o se quitó no se escribe. Validación: se escribe el MIDI, se LEE como un DAW (notas + bend + rango) y se
reconstruye la altura que sonaría cuadro a cuadro (11,6 ms) frente a la tocada:

| Altura que suena según el MIDI | Desarrollo: antes → con bend | **Prueba**: antes → con bend |
|---|---|---|
| Cuadros a ≤ 25 cents (toda la frase) | 80,7 % → **86,3 %** | 76,2 % → **79,2 %** |
| Dentro de los glides, a ≤ 50 cents | 50,2 % → **75,0 %** | 41,2 % → **55,0 %** |
| Dentro de los vibratos, a ≤ 25 cents | 48,2 % → **82,2 %** | 50,3 % → **73,5 %** |
| Error mediano en los vibratos | 26 → **9 cents** | 25 → **11 cents** |

(Reparar las notas sin bend empeora un poco la altura dentro de los glides, 41 % → 37 % en prueba: la nota de destino
empieza a su hora pero sonaría ya en su altura final. Por eso la reparación y el bend van siempre juntos.)
Sin probar en FL Studio real: FL podría no aplicar el RPN al importar; las instrucciones del paquete explican cómo poner
el rango a 12 en el canal si el glide suena corto (Vital ya viene en 12).

### 3.13 · AI Optimization Engine: más rápido, finales de nota reales y velocity de verdad
Todo medido contra la 3.12.0 publicada (cada versión con su propio código, una detrás de otra en la misma máquina) y
en canciones **que no se usaron para desarrollar nada de la 3.13** (`banco`, 12 canciones: 28 instrumentos con stem
limpio y las 12 mezclas completas). La transcripción corregida de tus proyectos no se toca (`correccion.json` queda
idéntico) y no se quitó ninguna función.

**1. Motor de autocorrección más rápido, mismo resultado.** Cachés de lo que no cambia entre pruebas (cada nota
sintetizada una sola vez y luego solo colocada; espectros y medidas del original calculados una vez; pérdida de cada
ventana memorizada), STFT en la GPU si hay CUDA (`DESMEZCLA_GPU=0` la apaga) y **cada instrumento en paralelo** en su
propio proceso (`DESMEZCLA_PARALELO=0` lo apaga). Comprobado: notas, registro e historial idénticos a la 3.12.
Tiempos por etapa y por instrumento en el informe de cada autocorrección (y en la app, pasando el ratón por el tiempo).

| Tu canción (5 pistas), «Sonido idéntico» | Total | Voz | Melodía | Acordes | Arpegio | Bajo |
|---|---|---|---|---|---|---|
| 3.12.0 | **866 s** | 160 s | 210 s | 152 s | 236 s | 104 s |
| 3.13.0 un instrumento detrás de otro | 413 s | 87 s | 102 s | 51 s | 112 s | 62 s |
| 3.13.0 (en paralelo, por defecto) | **168 s** (5,2× más rápido) | 86 s | 108 s | 55 s | 112 s | 64 s |

Notas idénticas en las tres. Por instrumento, solo las cachés: bajo 1,8×, piano 3,3×, guitarra 3,6×. Lo que más
tarda ahora es la medida global de cada vuelta (~40 % del tiempo de cada pista). En paralelo el total lo marca el
instrumento más lento; con 4 núcleos o menos la ganancia es menor.
«Notas exactas» en la misma canción: 290 s → **86 s** (3,4×), mismas decisiones.

**2. Finales de nota: cuándo se soltó la tecla, no cuándo dejó de sonar** (`piano.py`). Estudiado con 2.178 notas de
piano de partitura: con la tecla pulsada la nota cae ~9 dB/s (decaimiento natural de la cuerda); al soltarla el
apagador la corta a ~120 dB/s. La transcripción ponía el final cuando ya se había apagado el sonido (+63 ms de media,
+99 ms en notas cortas). El detector busca esa caída brusca y adelanta el final allí; **nunca alarga** una nota y si no
hay corte claro (pedal, resonancia, nota tapada) deja el final como estaba. Parámetros elegidos con 24 pianos de
entrenamiento; bajo y guitarra con b2test; evaluado en el banco independiente. Se aplica en el perfil **limpio** (stems
subidos o un instrumento): en mezclas separadas con Demucs empeoraba (b2test 0,312 → 0,278; b2train 0,411 → 0,377),
así que ahí está apagado. El pedal de sustain no se pudo validar: ningún banco tiene pedal (CC64).
En «Sonido idéntico» probé no alargar nunca el piano: nota+final 0,566 → 0,581 pero el parecido sonoro empeora en 7 de 7
(STFT 1,96 → 2,02); como ese objetivo es el sonido, se queda como en la 3.12. «Notas exactas» nunca alarga el piano.

**3. Motor de velocity** (`velocidad.py`). Una nota más fuerte no es solo más alta: también es más brillante, cambia la
relación entre armónicos y el ataque es más brusco; y el nivel del stem depende de la mezcla, así que se mide relativo a
la pista. 13 medidas por nota (amplitud, timbre, ataque, contexto) + tipo de instrumento, gradient boosting entrenado
con notas de partitura y su stem: 26 canciones de entrenamiento, 10 de validación (para elegir el modelo) y prueba en
b2test y en el banco. Solo amplitud: error 8,7; amplitud + contexto sin timbre: 4,1; **con timbre: 3,7** (validación).
Además la escucha ya no sobrescribe la velocity con la «ganancia que necesita el sample para sonar igual de alto»: eso
es sonido, no nota. La velocity musical va en la transcripción; la ganancia, solo con objetivo «Sonido idéntico».

**Resultados 3.12.0 → 3.13.0 — banco independiente, stems limpios (28 instrumentos)**

| | Bajo (12) | Guitarra (9) | Piano (7) | Todos |
|---|---|---|---|---|
| F1 de notas | 0,980 → 0,992 | 0,923 → 0,925 | 0,948 → 0,956 | 0,954 → **0,962** |
| F1 de inicios | 0,987 → 0,999 | 0,957 → 0,957 | 0,963 → 0,970 | 0,971 → 0,978 |
| **Nota + final** | 0,638 → **0,953** | 0,405 → **0,704** | 0,503 → **0,879** | 0,529 → **0,855** (27 mejor, 0 peor) |
| Error de inicio (mediana) | 12,4 → 12,4 ms | 10,6 → 10,5 ms | 6,0 → 6,1 ms | 10,2 → 10,2 ms |
| Error de final (mediana) | 71 → 32 ms | 101 → 58 ms | 90 → 26 ms | 85 → **39 ms** |
| Velocity: error medio | 12,6 → 2,1 | 26,7 → 4,5 | 27,7 → 3,1 | 20,9 → **3,1** |
| Velocity: correlación | 0,89 → 0,98 | 0,41 → 0,70 | 0,25 → 0,86 | 0,57 → **0,86** |
| Tiempo de conversión | 105 → 104 s | 81 → 81 s | 62 → 62 s | 248 → 248 s |

**Mezclas completas del banco (12 canciones, mismos stems de Demucs):** velocity correlación 0,28 → **0,55** y error
26,2 → **8,6** (mejor en 12 de 12); F1 0,687 → 0,691 y nota+final 0,420 → 0,428 (cambios pequeños en ambos sentidos
por canción: la escucha decide con otras velocities); tiempo 17,3 → 15,7 s por canción.

**Tus 8 canciones de FL** (estilo electrónica; no son independientes porque se usaron para el estilo): F1 0,363 → 0,361 y
nota+final 0,284 → 0,279; uyyn es la que más baja (0,230 → 0,191). La causa es que la nueva velocity entra en las
decisiones del corrector y de la escucha. En los datos independientes esas mismas decisiones mejoran (stems limpios
F1 +0,008, mezclas +0,004) y por eso se mantiene. En tus canciones la velocity no se puede medir: tus proyectos tienen
casi todas las notas a la misma velocity. Tiempo de conversión 42,0 → 42,1 s por canción.

**Lo que NO mejora (y por qué):** el parecido espectral de la versión *corregida* tocada con sus samples empeora
(STFT 2,00 → 2,45 en los stems limpios). No es que las notas estén peor: la **partitura real** da 2,12, peor que la
transcripción de la 3.12 (1,85), porque el sample se corta al acabar la nota y el stem real conserva su cola. La 3.13
(2,12) queda prácticamente donde la partitura. Para sonar igual está la versión «Sonido idéntico», que ajusta el
release del reproductor: corregida = notas, sonido idéntico = sonido.

**Aprendizaje adaptativo (sin tocar modelos):** cada autocorrección suma, por instrumento y parámetro, cuántos cambios se
propusieron, cuántos se aceptaron y cuánto mejoraron (`relevancia_autocorreccion.json`, junto a la carpeta de proyectos,
separado para «Notas exactas» y «Sonido idéntico»). Es información: no poda nada ni reentrena nada hasta que una
validación con partituras lo avale (`PODA_VALIDADA` vacío).

### 3.12 · AI Autocorrection Engine 2.0, versiones y una interfaz más sencilla
**Versiones** (barra «Versión» del proyecto): Original · Corregida · **Notas exactas** · **Sonido idéntico** · Tu edición.
La transcripción corregida es la referencia inmutable: la autocorrección siempre parte de ella y escribe su propia
versión (`autocorregido.json` / `sonido.json`, cada una con su MIDI y exportable a FL). Comprobado: la corregida
queda idéntica byte a byte.

**Motor 2.0** (`autocorreccion.Motor2`, sobre el 1.0 que se conserva):
1. **Ajusta el reproductor a cada instrumento** (ataque y release) antes de tocar notas. En el 1.0 el release era fijo
   (0,18 s); con presets de cola larga el motor «compensaba» alargando notas. Tus sintes salen con 0,8 s, tu bajo 0,03 s.
2. **Optimizador por nota** con búsqueda controlada (inicio, final, velocity) y **protección de vecinas**: un cambio se
   rechaza si empeora alguna nota que suena en la zona que cambia.
3. **Perfiles por instrumento** (piano, guitarra, bajo, sintes, percusión): releases candidatos y márgenes distintos.
4. **Registro de cada decisión** (botón «registro de decisiones»): valor original y propuesto, diferencia, pérdida
   antes y después, confianza y motivo de aceptación o rechazo. Preparado para que decida un modelo aprendido.
5. **Dos objetivos**: «Notas exactas» no cambia alturas ni inicios y **no aplica ningún cambio** porque ninguno ha
   demostrado mejorar la precisión de notas (con finales permitidos: nota+final 0,485 → 0,476 en 24 casos); analiza y
   explica. «Sonido idéntico» corrige inicio, final y velocity.

**Validación** (24 instrumentos con partitura, stems limpios; «Sonido idéntico»):

| | Motor 1.0 | Motor 2.0 |
|---|---|---|
| Diferencia con el stem (STFT) | 2,384 → 1,857 | 2,154 → **1,836** |
| F1 de notas | 0,891 → 0,874 | 0,891 → **0,890** |
| Nota + final | 0,485 → 0,494 | 0,485 → **0,537** |
| Error de inicio / final | 7,9 → 9,7 ms / 120 → 79 ms | 7,9 → **8,5 ms** / 120 → 79 ms |
| Precisión de altura (cuadro a cuadro) | — | 0,693 → 0,714 |
| Tiempo medio por instrumento | ~45 s | 124 s (máx. 409 s) |

Por instrumento (2.0): bajo nota+final 0,582 → 0,625 (mejor 9 de 12), guitarra 0,127 → 0,284 (5 de 5), piano
0,573 → 0,566 (3 y 3). Tus 3 canciones («Sonido idéntico»): diferencia 5,96 → 5,21 · 6,03 → 5,70 · 5,29 → 4,69,
pero las notas se alejan de tu piano roll (F1 0,304 → 0,247 · 0,452 → 0,386 · 0,309 → 0,290) porque para sonar igual
alarga notas que en FL son cortas: por eso es una versión aparte y no sustituye a la corregida. «Notas exactas» en
tus canciones: 0 cambios de 2.347 analizados, en 2,5–5 min. Velocity: tus proyectos no la usan (no hay referencia).
Límite: «Sonido idéntico» tarda 7–25 min en una canción completa en CPU.

**Interfaz más sencilla**: el piano roll sube justo debajo del reproductor; versiones y autocorrección en una barra;
los detalles técnicos (métricas, escucha, transcriptor) plegados; «Por partes» y el asistente en «Más herramientas»;
en la barra lateral solo Estilo y Objetivo (detección y transcriptor en «Más opciones»). Ninguna función se quitó.

### 3.11 · AI Self-Correction Engine (autocorrección del sonido)
Nuevo módulo `autocorreccion.py` y botón **«Autocorregir el sonido (IA)»** (junto a la escucha):

    audio original (referencia inalterable: el stem de cada instrumento)
      → notas de la transcripción
      → reproducción con las muestras recortadas de ESE MISMO stem (el mismo sonido, no un piano genérico)
      → comparación local alrededor de cada nota (STFT multirresolución: timing, espectro e intensidad)
      → corrección de inicio, final y fuerza de cada nota (se queda lo que reduce el error)
      → repite mientras mejore y guarda las medidas de cada vuelta

**Dos objetivos distintos** (como en el selector «Objetivo»): fidelidad SONORA y fidelidad de NOTAS. Medido:

| | Fidelidad sonora (diferencia STFT, menos = mejor) | Fidelidad de notas (nota + final) |
|---|---|---|
| 24 instrumentos con partitura (stems limpios) | 2,384 → **1,857** (mejor en 24 de 24) | guitarra +0,19 · bajo −0,004 · piano −0,094 |
| Tus canciones (uyyn · syw · new) | 7,15 → 5,70 · 6,66 → 6,01 · 6,37 → 4,99 | 0,243 → 0,091 · 0,410 → 0,100 · 0,155 → 0,071 |

Para sonar igual alarga las notas hasta cubrir el release y la reverb del preset, y en el piano roll de FL tus
notas son cortas: **el mismo MIDI no puede maximizar las dos cosas**. Por eso el motor es para «Sonido idéntico» y
su resultado se guarda como **«Tu edición»** (la versión corregida no se toca; puedes compararlas o descartarla).
No añade ni quita notas: medido, decidir qué notas existen comparando audio empeora la fidelidad de notas.

### 3.10 · Por instrumento: modos de un instrumento, bucle medido y espectrograma en el editor
Medido con los **stems limpios** de 12 canciones de prueba (cada instrumento contra su propia partitura):

| Instrumento solo | F1 antes | F1 ahora |
|---|---|---|
| Bajo | 0,932 | **0,977** (notas repetidas fundidas: se separan) |
| Piano | 0,917 | 0,920 |
| Guitarra | 0,757 | 0,758 (el 74 % de lo que falta son notas de acorde tapadas) |

- **Modo «Stems o un instrumento»** (antes «Stems separados»): sube un instrumento solo o los stems de FL
  («Split mixer tracks») y elige qué es cada uno; no se separa nada. En ese perfil se activa el paso de notas
  repetidas (en mezclas empeora un poco, 0,521 → 0,520, y en electrónica no cambia; por eso solo aquí).
- **Bucle de transcripción inversa por instrumento** (tocar el MIDI con el sonido del stem, comparar y corregir):
  probado en los stems limpios, **empeora** — borrando y añadiendo: piano 0,917 → 0,821, guitarra 0,757 → 0,714;
  solo añadiendo, nunca recupera notas perdidas (recall igual) y añade falsas. Las notas que faltan no dejan
  «sonido sin explicar»: son repeticiones fundidas (la nota larga ya cubre esa altura) o notas de acorde tapadas.
  Por eso no se activa; lo que sí arregla esas notas es el paso de repetidas de arriba.
- **Espectrograma en el editor** (botón «Espectrograma»): CQT de la mezcla o del stem elegido en «Referencia», una
  fila por semitono, dibujado debajo de las notas: se ve lo que suena sin nota y las notas sin sonido.
- **«Oír original»** (o la tecla O) con notas seleccionadas: suena ese trozo del stem de su pista (o de la mezcla).

### 3.9 · Precisión: métricas completas, finales de nota y validación audio vs MIDI
Primera etapa del plan «Ultra Precision» (todo medido con partituras reales; nada se da por bueno sin número).

**Métricas completas** (`pruebas/metricas.py`): además de Note F1, ahora precisión y recall de notas, error de
inicio y de final en ms (mediana, sobre las notas acertadas) y error de velocity (correlación y error tras igualar
escala). Punto de partida en tus 8 canciones: inicio a 8 ms (muy bien), **final a 195 ms** (mal), precisión 0,39,
recall 0,32. La velocity no se puede medir con tus proyectos: casi no la usas (2 valores distintos).

**Finales de nota** (`duraciones.ajustar_estilo`, estilo electrónica): en FL la nota escrita es más corta que lo que
suena (release y reverb del preset) y el sidechain corta las largas. Modelo entrenado con tus 8 canciones, medido
dejando cada una fuera: **error de final 195 → 63 ms, Note+Offset F1 0,082 → 0,175** (mejora 6 de 8). Sin
cuantizar a la rejilla (cambiaría la interpretación; con rejilla daría 0,189).

**Validación audio vs MIDI** (`comparar.py`): Mel y STFT multirresolución (sensibles al timbre), croma y saliencia
de alturas (sensibles a las notas), ataques y dinámica. Se guarda en cada escucha y se muestra en la app.
- Prueba controlada (tus notas reales tocadas con un sonido vs otro instrumento vs el MIDI con errores): distingue
  «falla la nota» de «suena distinto el instrumento» por ventanas de 4 s en el **81 %** de los casos (al azar 33 %).
  Los ataques dependen del timbre y no cuentan como medida de notas.
- **En mezclas reales NO sirve para localizar errores de notas**: la correlación por ventana con la exactitud real
  es −0,08 (voces, samples y efectos que no están en el MIDI dominan la diferencia). Por eso el diagnóstico por
  ventanas se guarda como dato experimental y no se muestra como guía. Lo mismo explica por qué corregir notas
  buscando que el audio reconstruido se parezca más a la mezcla bajaba la exactitud: un bucle «MIDI → audio →
  comparar → corregir» solo será fiable comparando cada instrumento por separado (stems por instrumento).

### 3.8 · Corrector propio del estilo electrónica (más pruebas con tus 8 canciones)
Se probaron más ideas, cada una medida dejando cada canción fuera (el modelo nunca vio la canción con la que se mide):

| Idea | Exactitud de notas en tus 8 canciones |
|---|---|
| Estilo «Electrónica» (3.7.1) | 0,292 |
| Transcriptor propio de la app / combinado | 0,172 / 0,239 (peor: «auto» ya usa Basic Pitch) |
| Sensibilidad 0,8 / 1,25 / 1,4 / 1,6 | 0,268 / 0,297 / 0,270 / 0,219 (1,0–1,25 es lo mejor; la diferencia es ruido) |
| Unir notas iguales seguidas | 0,244–0,289 (peor: muchas repeticiones son reales) |
| Corrector entrenado con tus canciones, medidas de siempre | 0,292 (no encuentra nada útil) |
| **Corrector entrenado con tus canciones + medidas de ritmo** | **0,332 (+14 %, mejora en las 8)** |

Por qué: un tercio de las notas que sobraban eran **re-ataques** de una nota sostenida (el sidechain hace «bombear»
pads y sintes en cada pulso) y otro cuarto, terceras y quintas de las **capas de los presets**. Las medidas nuevas
(`modelo_notas.medidas_ritmo`): hueco y duración de la nota igual anterior, cuántas veces se atacó en los últimos
2 s y fase dentro del pulso. El modelo (`modelos/notas_electronica.joblib`) solo borra con ≥ 90 % de seguridad
(umbral elegido igual en las 8 validaciones) y solo actúa con el estilo «Electrónica hecha en FL». Usa el tempo
exacto medido del audio, así funciona también en canciones convertidas con versiones anteriores.

Octavas: el bajo sale a menudo una octava por debajo de como lo escribiste porque tus presets suenan una octava
más grave que la nota; la app transcribe lo que suena. No se cambia a ciegas (en 3 de 8 canciones está bien).

### 3.7.1 · Estilo «Electrónica hecha en FL»
Midiendo paso a paso el corrector con las 8 canciones reales (apagando cada paso por separado, con un modelo que
no las había visto) se vio que en esta música **dos pasos estorban**: el modelo aprendido y el borrado de
«armónicos fantasma». Los presets (FLEX, Nexus, Vital) suenan con capas de octavas y el corrector las tomaba por
armónicos falsos, borrando notas que sí están en el proyecto. El resto de pasos no cambia nada (±0,004).

| Exactitud de notas en tus 8 canciones (sin haberlas visto) | F1 |
|---|---|
| Corrector completo, modelo de 3.6 | 0,244 |
| Corrector completo, modelo reentrenado en 3.7 (dejando cada canción fuera) | 0,275 |
| **Estilo «Electrónica hecha en FL»** (sin modelo ni armónicos) | **0,292** |

En el banco de pop sintético pasa lo contrario (0,521 → 0,484), por eso es una **opción**: nuevo selector
«Estilo» al convertir (se recuerda) y en el panel de corrección para cambiarlo en canciones ya convertidas (se
guarda con la canción). Se probó también no sacar notas de los stems de voz, guitarra y bajo (en tus canciones
son sobre todo samples de audio): +0,009 pero perdiendo esas pistas enteras y empeorando 2 de 8; no se incluyó.

### 3.7 · Aprendido con 8 canciones reales hechas en FL Studio
Por primera vez la IA se midió y entrenó con canciones **reales** del usuario: audio exportado + su proyecto `.flp`
(FL 20.7, 25.1 y 26.1; 95–150 BPM; 55 s – 2 min 27 s). Las notas reales salen del propio proyecto (nuevo lector
`flp_lector.py`: patterns + Playlist, ignora los clips «aparcados» y separa los Sampler de batería).

**Lo que se descubrió** (y no se veía con las canciones de prueba):
- La exactitud de notas en música real es mucho más baja: **F1 0,244** (en el banco sintético 0,52–0,67).
  El 65 % de las notas detectadas no están en el MIDI (capas de los presets, clips de audio, reverb) y muchas
  salen en la octava equivocada (eee: 0,243 → 0,704 si se ignora la octava).
- **El tempo salía desviado un 1–2,5 %** (143,55 en vez de 140; 117,45 en vez de 115) o en otra métrica
  (100 en vez de 150), y la rejilla de compases no caía en los compases de FL en 8 de 8 canciones.

**Mejoras (todas medidas en canciones que el modelo no vio):**
| | Antes | Ahora |
|---|---|---|
| Tempo exacto (±0,2 %), tus 8 canciones | 0 de 8 | **8 de 8** |
| Tempo exacto, banco (84 canciones) | 0–14 % | **92–100 %** |
| Compases en su sitio (±20 ms), tus 8 canciones | 0 de 8 | **7 de 8** (error mediano 5 ms) |
| Exactitud de notas en tus canciones (dejando cada una fuera) | 0,244 | **0,275** (+13 %; mejora 6 de 8) |
| Exactitud de notas en el banco de prueba | 0,524 | 0,521 (igual) |
| «Por partes»: encontrar los patterns repetidos (dejando cada canción fuera) | F1 0,539 | **0,653** |

- `tempo.py`: pliega los ataques de toda la canción sobre cada tempo candidato (pasos de 0,005 BPM); entre 70/140
  o 100/150 elige el de 85–180 cuya mitad y doble también marcan el pulso; redondea a entero si está a < 0,15.
- Rejilla de compases (`estructura.compases`): fase del pulso con los graves (resolución ~6 ms, corrección de
  −19 ms calibrada) y el tiempo 1 donde más cambia la armonía (antes se elegía con los bombos transcritos, que en
  tus canciones son samples de audio).
- Corrector de notas reentrenado con el banco + tus 8 canciones.
- «Por partes»: umbral de repetición recalibrado con tus patterns reales (0,47 → 0,60).

**Enséñale con tus proyectos** (Centro de aprendizaje → «Enséñale con tu proyecto de FL Studio»): convierte una
canción tuya, sube su `.flp` y la IA aprende de TODA la canción (cada nota: correcta, sobra u octava mal). Si el
proyecto no es de esa canción lo rechaza. Se reentrena sola y solo se queda el modelo nuevo si mejora.
Para que sirva: exporta el audio desde el compás 1 y sin cambiar nada del proyecto.

Corregido también: si faltaba el audio de un stem, el corrector fallaba (una columna de más en las medidas).

### 3.6 · Por partes: trocear, retocar y volver a montar en el Playlist
Nuevo panel **Por partes** en cada proyecto (debajo del mapa de la canción):

1. **Trocear en partes**: la canción se corta en frases de 2, 4 u 8 compases dentro de cada sección y se marcan
   las que se repiten con letras, como un productor: `Drop: A B B′ · Build-up: C D · Outro: B′ B′ E`
   (misma letra = la misma frase; ′ = parecida, con cambios). Las repeticiones se buscan en las notas **y en el
   audio** de la mezcla (el MIDI transcrito de una misma frase sale distinto cada vez; el sonido no).
2. **Una acción por frase** (nada cambia hasta que montas, y lo que no tocas queda exactamente igual):
   - Notas: *las suyas* · *copiar de otra frase* · *lo que comparten sus repeticiones* · *silencio*
   - Retoque: *pulir con el Compositor IA* (escala, acordes en tiempo fuerte, choques, finales) · *variar con IA*
     (mismo ritmo y contorno, algunas notas vecinas en la escala)
   - En todas las pistas o solo en una; **Igualar sus repeticiones** / **Igualar todas las repeticiones**
     copian la frase en las pistas que de verdad se parecen (≥ 30 %, el panel muestra el % de cada pista)
   - **Escuchar en bucle** y **Abrir en el Compositor IA** (la frase entra como sesión del Compositor)
3. **Vista previa** (se escucha y se ve en el Playlist sin guardar) y **Montar en el Playlist**: se guarda como
   «Tu edición», ordenada por secciones y frases, con la letra de cada pattern en el Playlist de la app.
4. **En FL Studio**: el `.flp` y el paquete usan ese orden. Cada frase va en su compás y **las frases repetidas
   usan el mismo pattern** («Drop · B · Bajo» colocado 4 veces). El tempo es el de la rejilla de compases, para
   que coincidan los compases de la app y de FL. El paquete trae además `1 - MIDI/Por partes/` (un MIDI por
   frase distinta) y el botón **MIDI por partes (.zip)** los da sueltos con `Orden en el Playlist.txt`.

**Compositor IA entrenado más** (de 5000 a 8000 pasos sobre POP909 + Groove + music21; instalado solo porque
mejora en la partición de prueba, que no se usa para entrenar):
| | Antes (5000 pasos) | Ahora (8000) |
|---|---|---|
| Pérdida en prueba · perplejidad | 1,2419 · 3,46 | **1,2024 · 3,33** |
| Puntuación de lo que genera (24 piezas, 0–100) | 83,6 | **84,2** |

Y ya está **dentro del proceso**: «Pulir con el Compositor IA», «Variar con IA» y «Abrir en el Compositor IA»
trabajan sobre las frases de tu canción convertida.

**Medido antes de meterlo en el proceso** (72 canciones con partitura conocida, `pruebas/metricas.py`):
| Idea | Exactitud de notas (F1) |
|---|---|
| Conversión normal (b2test, 12 canciones) | **0,669** |
| Consenso automático entre repeticiones | 0,621 |
| Pulir todas las frases con el Compositor IA | 0,615 |
| Rellenar notas que faltan según las repeticiones | 0,677 en b2test, pero −0,002 en otras 60 |

Ninguna mejora de forma automática (las repeticiones reales casi nunca son idénticas: el consenso borra
variaciones buenas), así que **no se aplican solas**: son herramientas que eliges parte por parte, con vista previa.
Para encontrar repeticiones (3146 pares de frases): solo notas F1 0,782 · solo audio 0,758 · **notas + audio 0,816**.

### 3.5 · Suena igual en la app y en FL, y objetivo «Sonido idéntico»
Probado con 6 canciones reales del usuario (3 de ~92 s, una de 75 s, una de 185 s y una de 20 s) y 12 con partitura.

**La app y FL Studio suenan igual.** Había tres «reproductores» distintos (el del navegador, el de la escucha y el
SoundFont que carga FL) con reglas diferentes: volumen por velocity 0,12+0,88·(v/127)^1,6 en el navegador,
(v/127)^1 en la escucha y (v/127)² en el SF2; caída al soltar de 0,06 s frente a 0,18 s; y el estándar SF2 aplica
por defecto un filtro que oscurece las notas suaves. Ahora los tres siguen la misma especificación, la del SoundFont
(volumen (v/127)², release de 0,18 s, sin filtro por velocity, desactivado dentro del propio .sf2 para que cualquier
reproductor suene igual). Medido tocando el SoundFont con FluidSynth frente a la app (orion):
| Pista | Antes: parecido · diferencia de volumen nota a nota | Ahora |
|---|---|---|
| Melodía | 0,972 · ±2,4 dB | 0,980 · ±0,6 dB |
| Arpegio | 0,964 · ±5,9 dB | 0,989 · ±0,6 dB |
| Bajo | 0,974 · ±4,7 dB | 0,994 · ±0,7 dB |

**Objetivo de la conversión** (nuevo selector «Objetivo» y también en «Volver a escuchar y ajustar»):
- **Notas exactas** (por defecto, como antes): el MIDI más fiel a lo que se tocó.
- **Sonido idéntico**: detección más permisiva y la escucha también añade y quita notas para que, tocado con sus
  sonidos, se parezca más a la canción.

| Medido | Notas exactas | Sonido idéntico |
|---|---|---|
| Exactitud de notas (F1, 12 canciones con partitura) | **0,516** | 0,420 |
| Parecido de la reconstrucción, media de tus 6 canciones (global) | 0,850 | **0,874** |
| Ejemplos | xcwse bajo 0,824 · twtw voz 0,53 · untitled_jes global 0,781 | 0,876 · 0,856 · 0,895 |

Lo que se probó y NO funcionó (se descartó): ignorar o fusionar las pistas débiles que deja el separador
(empeora un poco), separar cada pista en dos sonidos (sin cambio), detección más estricta (peor), y seguir la
envolvente de volumen del stem (techo medido de solo +0,01 a +0,03).

Límite honesto: un MIDI tocado con muestras recortadas de la canción no puede sonar EXACTAMENTE como la producción
original (efectos, automatizaciones, sidechain, capas de sintes que cambian con el tiempo). Para el sonido exacto,
el paquete de FL incluye los stems de audio, alineados con el MIDI.

### 3.3.1 – 3.3.3 · Correcciones para Windows (incluidas en 3.4)
- **Instalador**: si el instalador oficial de Python no deja `python.exe` (pasa cuando Windows cree que esa versión
  ya está instalada), usa el paquete zip oficial de Python o un Python 3.10-3.13 que ya tengas; todo queda anotado
  en `%LOCALAPPDATA%\Desmezcla\instalacion.log`.
- **Librerías dañadas o con otra versión** (p. ej. `No module named 'sklearn.utils'` o `Numba needs NumPy 2.3 or
  less`): el instalador y la app al arrancar comprueban las versiones fijadas e importan cada librería en un proceso
  aparte; lo que falla se reinstala con las versiones fijadas como restricción (`pip -c`), así pip nunca sube una
  dependencia. Si una conversión falla por eso, basta con cerrar y volver a abrir la app.
- 3.4.1: si a una librería le falta su registro de instalación (`no RECORD file was found`), pip no puede
  reinstalarla de forma normal; la reparación la reescribe encima (`--ignore-installed --no-deps`).
- 3.4.2: en Windows todo el texto se guarda en UTF-8 (`utf8_windows.py`): con la codificación por defecto de Windows
  fallaba al guardar nombres de notas con ♯/♭ (`UnicodeEncodeError: 'charmap'`). Los archivos de versiones
  anteriores se siguen leyendo.
- 3.4.3: corrige el arranque en Windows con Python 3.12 (la 3.4.2 usaba una opción de `read_text` que solo existe
  desde Python 3.13). Probado con 3.11, 3.12 y 3.13; si en el futuro algo no encaja, se desactiva solo y la app arranca.

### 3.4 · Compositor IA: comprensión y generación musical (`musica/`)
Un módulo nuevo y separado (`musica/`) que entiende la música (notas, escalas, tonalidad, acordes, progresiones,
ritmo, duraciones, silencios, síncopas, velocity, articulación) a partir de MIDI y de audio, aprende de ejemplos
reales y genera MIDI con sentido musical. No sustituye nada de lo anterior.

| Módulo | Qué hace |
|---|---|
| `teoria.py` | Notas, 12 escalas/modos, tonalidad (Krumhansl), 11 tipos de acorde, grados romanos |
| `pieza.py` | Representación común (notas en segundos + rejilla de pulsos con tempo variable), lectura/escritura MIDI |
| `analisis.py` | Tonalidad, escala, acordes por pulso, progresión por compás, duraciones, silencios, síncopa, patrones rítmicos, velocity, legato/staccato, rango, polifonía |
| `transcripcion.py` | Audio sin MIDI → notas con **confianza por nota** (Basic Pitch) o la cadena completa para mezclas |
| `dataset.py` | Biblioteca de ejemplos: importar MIDI/WAV/MP3/FLAC, pares MIDI+audio, género/instrumento/BPM/tonalidad, duplicados (también transpuestos), limpieza con motivo, particiones entreno/validación/prueba |
| `sincronia.py` | Alinear MIDI con su audio y medir cada nota en el audio; modelo de velocity aprendido |
| `armonia.py` | Progresiones aprendidas (Markov con orden y suavizado elegidos en validación) |
| `tokens.py`, `modelo.py`, `entrenamiento.py` | Eventos tipo REMI en tonalidad de Do, transformer en PyTorch, entrenamiento con checkpoints y reanudación |
| `generador.py` | Generación por papel con restricciones musicales, arreglista de reglas, variaciones |
| `evaluador.py` | 11 criterios medibles + correcciones automáticas que no destruyen la idea |
| `revision.py`, `instrumentos.py` | Bucle generar → renderizar → escuchar → corregir; presets por papel, Vital, comparación de presets |
| `sesiones.py` | Composiciones con todas sus versiones |

**Cómo generar MIDI** (vista **Compositor IA**): elige género, BPM, tónica y escala, compases, emoción, intensidad,
complejidad, notas fuera de escala e instrumentos (melodía, lead, pluck, riff, contramelodía, acordes, pad,
arpegio, bajo, sub, 808, batería). Opcional: estilo, una progresión propia («Am F C G») y una semilla para repetir.
Cada acción crea una versión nueva: **Corregir**, **Variar** una pista (mismo ritmo y contorno), **Regenerar pista**,
**Cambiar tempo**, **Revisar con audio** o editar en el piano roll (clic para añadir, arrastrar, borde para
duración, doble clic para borrar, barras de velocity abajo, acordes arriba) y **Guardar como versión**.
**Comparar con** superpone otra versión (notas punteadas) y marca qué criterios suben o bajan. **Descargar MIDI**
comprueba antes que el archivo tenga exactamente las notas de la composición. También: **Abrir un MIDI propio** (para
evaluarlo, corregirlo o variarlo) y **Analizar MIDI o audio** (informe completo; el audio se transcribe con su confianza).

Cómo se genera:
1. Progresión con el modelo aprendido, solo con acordes de la escala (salvo cromatismo alto), frases de 4 compases,
   freno a repetir el mismo acorde (si no, la tónica, el acorde más frecuente, se queda quieta) y cadencia final.
2. Melodía, contramelodía, acordes, bajo y batería: el **compositor** (transformer) escribe eventos con
   restricciones: gramática siempre válida, el acorde de cada compás impuesto, rango del instrumento, notas fuera
   de escala penalizadas, empujón a las notas del acorde en los tiempos fuertes (y a la fundamental en el bajo),
   límites de notas por posición y por compás, y repetición de frases (A A′) donde la armonía se repite.
3. Pad, arpegio, sub, 808 y baterías de estilos sin datos (trap, house, techno, reggaetón, DnB, dubstep, lo-fi):
   el **arreglista** de reglas (conducción de voces mínima, patrones del género). La app dice qué motor hizo cada pista.
4. Evaluación y corrección (opcional, activada por defecto).

**Evaluación** (0-100, media ponderada): tonalidad (duración en la escala), armonía (notas del acorde en tiempo
fuerte), bajo y acordes, choques de 2.ª menor entre pistas, melodía (grados conjuntos, saltos, saltos recuperados,
ámbito), ritmo (variedad de patrones y síncopa según la complejidad pedida), continuidad (silencios largos, solapes),
fraseo y cadencia, repetición (ni monotonía ni falta de identidad), dinámica y rango. Las correcciones se descartan
solas si no suben la puntuación. Referencia: una canción de POP909 saca 76 (los criterios premian la corrección, no
la originalidad; tómalo como un control de errores, no como una nota artística).

**Revisión con audio**: renderiza (sintetizador interno o Vital), comprueba en el audio la tonalidad y el tempo que
se oyen, la claridad de cada pista (se transcribe el audio y se compara con su MIDI), saturación y graves
empastados; corrige y vuelve a evaluar, máximo 3 vueltas, parando si una vuelta no mejora.

**Vital y otros VST**: rango y patrones propios de cada papel; preset por papel exportable a `.vital`; **Comparar
presets** toca la misma pista con varios y mide claridad de notas, brillo y nivel (nunca se dice que un preset es
«idéntico»: se informa lo medido); las configuraciones de instrumento se guardan y se usan al escuchar.

**Cómo entrenar / añadir archivos** (vista **Entrenamiento**):
1. **Añadir ejemplos**: archivos o una carpeta (MIDI, WAV, MP3, FLAC). Mismo nombre en la misma carpeta = par
   MIDI+audio. El género sale de lo que escribas o del nombre de la carpeta (`.../trap/tema.mid` → trap). Se
   descartan con motivo los rotos, vacíos, demasiado cortos, con tempo imposible o repetidos (también transpuestos).
   Añadir **no** entrena.
2. **Entrenar / reanudar**: prepara las secuencias de la biblioteca y entrena. Por defecto es un **ajuste fino** del
   compositor instalado (aprende tu estilo sin olvidar lo general); «Desde cero» entrena uno nuevo. Guarda
   checkpoints cada 100 pasos (escritura atómica) y el mejor según la validación; **Parar** y volver a pulsar continúa
   exactamente donde iba (pesos, optimizador, paso). La curva muestra la pérdida de entrenamiento y de validación.
3. **Instalar si mejora**: mide el mejor checkpoint y el instalado en la partición de **prueba** (que nunca se usa
   para entrenar) y solo lo instala si no es peor.
Por línea de comandos: `python -m musica.entrenamiento preparar <biblioteca> <trabajo>` y
`python -m musica.entrenamiento entrenar <trabajo> <pasos>`.

**Datos con los que se entrenó el compositor incluido** (licencias que permiten este uso):
POP909 (909 canciones pop con melodía, segunda voz, piano y acordes anotados; MIT, Wang et al., ISMIR 2020),
Groove MIDI Dataset (batería humana; CC BY 4.0, Gillick et al., Magenta) y el corpus de music21 (folk de Essen,
Ryan's Mammoth, O'Neill, corales de Bach; dominio público). 7.346 ejemplos válidos, 192.815 compases;
solo se usan los de 4/4 (13,4 M de eventos de entrenamiento).

**Medido** (siempre con datos que no se usaron para entrenar):
| Prueba | Resultado |
|---|---|
| Tonalidad frente a anotaciones humanas (POP909, 60 canciones) | 75 % exacta (+7 % su relativa) |
| Acordes frente a anotaciones (POP909) | raíz 89,6 % · mayor/menor 86 % |
| Alinear un MIDI desplazado y con otro tempo con su mezcla (12 canciones) | 87,5 % de las notas a < 50 ms; los fallos salen con confianza baja |
| Velocity desde el audio (108 canciones, validación por canción) | error medio 6,0 (fórmula anterior 36,9); correlación dentro de una pista 0,29 (antes 0,12) |
| Progresiones (perplejidad en prueba, menor es mejor) | 13,2 (1.er orden 14,0; azar ≈ 118) |
| Compositor: pérdida por evento en prueba (5.000 pasos, ≈1,5 pasadas por los datos) | 1,24 (perplejidad 3,46; al azar 5,62 / 277). Validación: 2,38 → 1,47 sin sobreajuste |
| Restricciones de muestreo (mismas peticiones, checkpoint temprano) | 2 s por generación (antes hasta 200 s) · puntuación 70-85 (antes 54-64) |
| Generación con el compositor entrenado (24 peticiones: 8 estilos × 3 semillas, 5 pistas) | 83,6 de media (76-91) frente a 78,4 del arreglista; choques 0,92 (0,40), fraseo 0,76 (0,32); 2,4 s |
| Referencia: fragmentos reales de 8 compases de POP909 (prueba) | 72,5 |
| Ajuste fino con 30 ejemplos propios (60 pasos) | pérdida en su prueba 0,79 → 0,61 |

Ojo con la tabla: lo generado puntúa MÁS que la música real porque el evaluador mide corrección (escala, acorde,
choques, cadencias) y la música real rompe esas reglas a propósito. Sirve para encontrar errores, no como nota de
calidad artística. Puntos débiles medidos del compositor: continuidad (0,66: deja compases vacíos en la
contramelodía), repetición (0,58) y dinámica (0,67).

**Requisitos de hardware**: generar, evaluar y analizar funciona en cualquier PC o Mac (CPU, 8 GB de RAM; unos
segundos por composición). Entrenar: en CPU unas 2-3 h para 5.000 pasos del modelo incluido (≈3,4 M de
parámetros); con GPU NVIDIA (CUDA) o Apple Silicon (MPS) se usa sola y tarda minutos. El ajuste fino con tus
ejemplos (1.500 pasos) tarda ~45 min en CPU.

**Límites actuales (dicho claro)**:
- El compositor es pequeño y está entrenado sobre todo con pop asiático (POP909), folk y Bach: su «estilo» se nota.
  Para trap, house, reggaetón, etc. no hay datos libres de melodías: esos estilos usan las restricciones y el
  arreglista; mejoran si añades tus MIDI y haces un ajuste fino.
- Solo genera en 4/4. El análisis sí lee otros compases.
- El modelo de velocity se entrenó con mis bancos sintéticos (canciones generadas y renderizadas con SoundFonts):
  mejora mucho a la fórmula anterior, pero en canciones reales la mejora puede ser menor.
- La alineación MIDI-audio puede confundirse en música hecha de bucles idénticos (se informa la confianza).
- La «claridad» no se mide en sub y 808 (fundamentales por debajo de lo que el transcriptor reconoce bien).
- Essentia no se añadió: con librosa y lo ya instalado no hacía falta (sin dependencias nuevas).


### 3.3 · Vital con el sonido original, IA que aprende de ti y nueva interfaz
**Navegación nueva** arriba: MIDI Studio · Vital · Sound Search · Synth Designer · Aprendizaje. En cada canción,
una barra de **4 pasos** (Convertir → Revisar notas → Sonidos y Vital → Exportar a FL) marca lo hecho y lleva a cada
paso con un clic; las acciones menos usadas pasan al menú **Más**.

**Vital con el sonido original** (`synth/vital.py: exportar_sample`). Cada instrumento se exporta como preset de
Vital que lleva DENTRO la grabación real de la canción en el oscilador **Sample** de Vital (formato tomado del
código de Vital, `sample_source.cpp`: PCM de 16 bits en base64, estéreo si lo es), afinado a su nota
(`kMidiTrackCenter = 60`: transposición = 60 − nota raíz, más los cents medidos). De todas las muestras recortadas
se elige la limpia más cercana a la zona donde toca el instrumento. Suena como el original y se sigue editando
en Vital (filtro, envolventes, efectos). Dónde está:
- En el **paquete de FL Studio**, carpeta `7 - Instrumentos completos/<instrumento>/`, junto a su MIDI:
  `<instrumento> (Vital, sonido original).vital`.
- En la vista **Vital**: escuchar la muestra, descargar el .vital de cada instrumento, o **«Poner todos los
  presets en Vital»**: los copia a la carpeta de datos de Vital (`Documentos/Vital` en Windows, `~/Music/Vital`
  en Mac, o la que hayas elegido en Vital) en `AI MIDI Studio/Presets/<canción>/`. Vital busca presets en esa
  estructura (`LoadSave::getDirectories`), así que **en FL Studio aparecen en el navegador de presets de Vital**
  sin importar nada.
- En **Synth Designer**: «Vital con el sonido original» para cualquier audio.

Límites honestos: FL Studio no permite dejar un preset ya cargado dentro de Vital desde fuera (el formato
del estado del plugin dentro del .flp no está documentado), así que se elige el preset en Vital una vez por
instrumento. Un sample por preset: lejos de su nota el timbre cambia (para todo el rango, el .sf2 multimuestra
es más fiel). Validado contra el código fuente de Vital y con pruebas; **no se ha abierto en un Vital real
aquí** (no se puede instalar en este entorno): pruébalo en tu PC.

**Centro de aprendizaje** (`aprendizaje.py`, vista **Aprendizaje**). La IA aprende de verdad (reentrena modelos):
- **Notas**: cada vez que guardas una edición en MIDI Studio compara lo que propuso la IA con lo que dejaste.
  En las zonas que tocaste (±3 s): nota que dejaste = correcta, que borraste = falsa, que moviste una octava =
  octava equivocada. Con 150 notas nuevas reentrena un modelo personal que combina las medidas de cada nota con
  la opinión del modelo de fábrica (solo decide sobre las notas que el de fábrica deja pasar). Si se acepta, el
  corrector lo usa en las siguientes canciones. Se mide como lo usa el corrector: notas que arregla − notas que
  estropea, con sus mismos umbrales prudentes.
- **Sonidos**: corrige la categoría de cualquier resultado en Sound Search («¿Categoría mal? Enséñale…») o sube
  audios en «Enséñale un sonido». Con 6 ejemplos nuevos reentrena el reconocedor (conjunto base incluido,
  `modelos/sonidos_base.joblib`, + tus ejemplos con más peso).
- **Regla de seguridad**: el modelo nuevo solo sustituye al actual si, medido con datos que no vio (SoundFonts
  apartados y una parte de tus ejemplos / canciones que no se usaron para entrenar), no es peor. Si no, queda en
  el historial como «descartado». Siempre se puede **volver al de fábrica**. Tus datos están en
  `<carpeta de proyectos>/_aprendizaje` (las actualizaciones no los tocan).

Medido aquí (datos que el modelo no vio):
| Prueba | Antes | Después de aprender |
|---|---|---|
| Sonidos: enseñar 110 fragmentos de SoundFonts nunca oídos, medir en otros 330 de esos SoundFonts | 65,2 % | 77,9 % |
| Notas: «usuario» que corrige como la partitura real en 31 canciones de prueba (9.572 notas), medido por canciones no usadas | 77,0 % | 77,3 %: arregla 54 notas y estropea 23 → **rechazado** por la regla (pide +1 % neto) |

Lo de las notas, dicho claro: lo que queda después del corrector son los errores difíciles, y corregir «como la
partitura» no tiene un patrón que el modelo pueda aprender bien (ni bajando umbrales sale un neto claro). Donde
sí debería ayudar es en **tus criterios constantes** (p. ej. siempre quitas los adornos de la voz o las notas
fantasma de un sinte): eso no se pudo medir aquí sin un usuario real. Por eso la regla es prudente: si no mejora
de forma medible, no se usa. Los sonidos sí mejoran claramente al enseñarle.

**Mac**: nueva **`AI MIDI Studio.app`** (sin Terminal, `caffeinate` para que no se duerma convirtiendo, se cierra
sola sin uso); el instalador quita la cuarentena, reutiliza el entorno si ya existe y fuerza la versión nativa
en Apple Silicon (si la Terminal corría con Rosetta, PyTorch no veía la GPU de Apple); se libera la memoria de
la GPU de Apple tras separar; **Rendimiento** muestra el chip y la memoria y avisa con 8 GB; los presets de
Vital se instalan en `~/Music/Vital`.

### AI Sound Intelligence y AI Sound Search (3.2 · Fase 3)
**Reconocedor de sonidos** (`synth/inteligencia.py`, `modelos/sonidos.joblib`): 20 categorías (Lead, Pluck, Pad,
Supersaw, Future Bass, Riddim, Dubstep, Growl, Wobble, Reese, Sub Bass, Arpeggio, Piano, Guitar, Strings, Bells,
FX, Riser, Impact, Percussion) con puntuación de confianza. 175 rasgos acústicos (espectro, envolvente,
ataques, modulación de volumen y brillo, altura, polifonía, graves, estéreo). Entrenado con 5.000 ejemplos
generados aquí (sintetizador propio + SoundFonts General MIDI de entrenamiento, con variaciones tipo mezcla).

Medido (nunca con datos del entrenamiento):
| | Acierto |
|---|---|
| Mismo motor, ejemplos no vistos | 84 % |
| SoundFonts nunca oídos (MuseScore, TimGM) | 63 %: campanas 98 %, percusión 88 %, guitarra 70 %, cuerdas 63 %, pad 58 %, piano 57 %, FX 34 %, lead 32 % |
Riddim, dubstep, growl, wobble, reese, supersaw, future bass, riser e impacto solo están validados con el
sintetizador propio (no hay datos públicos etiquetados de esos estilos): tómalo como orientación.

**AI Sound Search** (botón en la cabecera): biblioteca local con los sonidos recortados de tus canciones,
tus carpetas de samples y tus presets de Vital (por nombre, autor y carpeta; y por sonido si Vital está
disponible, renderizándolos). Busca por **audio** (subido, o una pista de la canción abierta), por **texto**
(«dark reese bass», «campanas»; cada palabra pesa más cuanto más rara es), por **categoría** y por **tipo**.
Cada resultado: escuchar, **A/B con tu sonido**, ★ favorito, descargar el .vital o **reconstruirlo en el
AI Synth Designer**. Opcional: búsqueda en **Freesound** con tu clave de API (muestra la licencia de cada
sonido) — **sin probar** (esa web está bloqueada en este entorno).

### Plataforma 3.1 · Fase 2 (infraestructura y Vital real)
- **RTX serie 50 (Blackwell, p. ej. RTX 5070)**: solo funcionan con PyTorch CUDA 12.8 o más. El instalador ya
  no les pone CUDA 12.4. La app comprueba que la GPU **de verdad calcula** (no solo que exista); si no, ofrece
  «Activar aceleración NVIDIA» con la versión correcta.
- **Vital real desde la app** (`synth/vital_render.py`, con pedalboard): en el AI Synth Designer, panel
  **Vital (tu instalación)**: *Probar Vital*, *Tocar el preset en Vital* (y medir su parecido con el original).
  El estado del plugin de Vital es el JSON del preset (`synth_plugin.cpp`); el envoltorio VST3 del host no está
  documentado, así que se localiza el JSON en el estado real de tu Vital, se sustituye y se COMPRUEBA que lo
  aceptó. Si no, se usan los parámetros automatizables (sin wavetables ni modulaciones) y se indica.
  Necesita Vital en **VST3** (no VST2). **Sin probar con Vital real** (aquí no se puede instalar).
- **Pruebas automáticas** (`tests/`, pytest): 25 pruebas de formatos MIDI, presets de Vital (contra su código
  fuente), sustitución del preset en el estado, GPU/CUDA (incluida una RTX 5070 simulada), sintetizador,
  análisis y la API (abrir, exportar, guardar edición, asistente, paquete FL). `python -m pytest tests`
- **Corregido** (lo encontró una prueba): el analizador medía mal el ataque (0,02 s en vez de 0,3 s). Ahora usa
  el tiempo del 10 al 90 % del pico: error del ataque reconstruido ×2,6 → ×1,5; release ×1,5 → ×1,25.
- Un solo escritor de MIDI en toda la app (antes había dos); copia de seguridad del código con git local.

### Rendimiento (3.0 · Fase 5)
- **GPU automática**: la separación (la parte más pesada) usa la GPU NVIDIA (CUDA) o la de un Mac con chip M
  (Metal) si la hay; si no, la CPU. Si la GPU se queda sin memoria, sigue en la CPU sola. En la pantalla de
  progreso y en el menú de versión (**Rendimiento**) se ve con qué se procesa.
- **NVIDIA no aprovechada**: si hay una NVIDIA pero el PyTorch instalado es solo para CPU (por ejemplo, la tarjeta
  se puso después de instalar), el botón **Activar aceleración NVIDIA** instala al volver a abrir la app la
  versión de CUDA que admite tu driver (unos 2,5 GB). Con un driver demasiado antiguo, te dice que lo actualices.
  El instalador de Windows ya elige esa versión según el driver (cu128, cu126, cu124 o cu118).
- **Varias canciones a la vez**: suelta o elige varias y se convierten una detrás de otra (en cola).
- **Cancelar**: botón en la pantalla de progreso, también mientras espera en la cola. Durante la separación
  se detiene en 1 s; no deja canciones a medias.
- **Progreso real de la separación** (0-100 %), en lugar de un mensaje fijo.
- **Limpieza automática** de temporales (zips de exportación, propuestas del asistente, sesiones viejas del
  Synth Designer) al abrir la app y cada hora; botón **Liberar espacio** en Rendimiento.
- Los modelos (Demucs, Basic Pitch) se cargan una vez por sesión.

No probado en hardware real con GPU (este entorno solo tiene CPU): la detección y la elección de la versión
de CUDA están probadas simulando NVIDIA con distintos drivers. AMD e Intel en Windows usan la CPU.

### AI Music Assistant (2.9 · Fase 4)
Panel **AI Music Assistant** en cada canción: escribe lo que quieres cambiar, en español o inglés. El
asistente lo convierte en operaciones concretas sobre las notas y te enseña **una propuesta** en el piano
roll (se puede escuchar). Nada cambia hasta que pulsas **Aplicar**. Cada paso aplicado se guarda en un
historial y se puede **deshacer**. El MIDI original y el corregido nunca se modifican.

| Ejemplo | Qué hace |
|---|---|
| «Corrige las notas incorrectas» | lleva a la tonalidad las notas que se salen y quita duplicados |
| «Haz que el bajo siga los acordes» | cada nota del bajo pasa a una nota del acorde (la fundamental en los tiempos fuertes) |
| «Crea una segunda melodía» | pista nueva en terceras dentro de la tonalidad (también sextas, quintas, octavas, arriba o abajo) |
| «Simplifica la melodía principal» | quita adornos y notas de relleno; una nota a la vez |
| «Ajusta las notas a F minor» / «pon la melodía en La menor» | lleva las notas a esa escala (mayor, menor, dórica, pentatónica, blues…) |
| «Mejora el patrón de batería» | golpes a la rejilla (75 %), golpes dobles unidos, acentos en los tiempos |
| «Elimina notas duplicadas» | la misma tecla solapada o repetida en dos pistas |
| «Crea una progresión Am F C G» / «crea una progresión armónica» | pista de acordes con los que digas (uno por compás) o con los detectados |
| «Pon la melodía en staccato / legato / swing», «cuantiza a corcheas» | cambia el ritmo |
| «Sube el bajo una octava», «más dinámica en la voz» | transponer y fuerza |

Se puede limitar a una parte: «… en el coro 1», «… en el drop». Funciona **sin internet**, con un
intérprete propio. Si no entiende algo, lo dice y propone ejemplos, en lugar de inventar.
Pruebas: `python pruebas/asistente_pruebas.py <salida>` comprueba el resultado musical de cada orden
(14 de 14 en Neon Static: todas las notas en la escala pedida, 100 % del bajo en su acorde, terceras
3/4 semitonos, sin solapes, batería 4 veces más cerca de la rejilla…).
Las pistas nuevas (segunda voz, progresión) se tocan en la app con el sintetizador interno, van en todos
los MIDI exportados y en la carpeta de instrumentos de FL, pero no en el .flp experimental (que solo crea
canales con los sonidos recortados de la canción).

### MIDI Studio (2.8 · Fase 3)
Con **Editar notas** (tecla E) el piano roll se convierte en un editor completo:
- **Selección múltiple**: Mayús + clic añade o quita notas; Mayús + arrastrar (o la herramienta
  **Seleccionar**, tecla S) dibuja una caja; Ctrl/Cmd+A selecciona todo; Esc quita la selección.
- **Mover y alargar en grupo**: arrastra cualquier nota seleccionada (o su borde derecho) y se mueven
  todas a la vez, respetando el imán.
- **Carril de fuerza (velocity)** bajo el piano roll: arrastra una barra hacia arriba o abajo. Si la nota
  está seleccionada, cambian todas las seleccionadas por igual. El deslizador **Fuerza** fija un valor.
- **Transponer**: ↑/↓ un semitono, Mayús+↑/↓ una octava, o los botones −8va/−1/+1/+8va.
  ←/→ mueve la selección un paso de rejilla.
- **Cuantizar lo seleccionado** (tecla Q): rejilla 1/4, 1/8, 1/16, 1/32 o tresillos, fuerza 100/75/50 %,
  y opcionalmente también los finales. La rejilla empieza en el primer compás detectado de la canción.
- **Humanizar**: variación natural de fuerza (±8) y tiempo (±8 ms).
- **Copiar, pegar en el cabezal y duplicar** (Ctrl/Cmd + C, V, D).
- **Zoom vertical** (deslizador «Alto») y Mayús + rueda para subir o bajar.
- **Un instrumento cada vez**: con una pista elegida (clic en su nombre) solo se seleccionan y editan sus
  notas; sin pista elegida, todas.
Todo se puede deshacer (Ctrl/Cmd+Z) y se guarda como tu versión editada, que usan el Export Center y FL.

### Export Center (2.7 · Fase 2)
Botón **Export Center** en cada canción:
- **MIDI Format 1 multipista**: pista 0 con tempo, compás, tonalidad y un marcador por parte; una pista por
  instrumento con su nombre, programa y canal (batería en el canal 10). 960 ticks por negra.
- **MIDI Format 0**: todo en una pista, con los instrumentos separados por canal.
- **Un MIDI por instrumento**: cada uno con el mismo tempo, compás y marcadores.
- **MusicXML** (music21): partitura cuantizada a semicorcheas y tresillos.
- **Stems WAV** y **audio de referencia**.
- **Paquete FL Studio**: ahora con compás y tonalidad, y con una carpeta **«7 - Instrumentos completos»**
  por instrumento con su MIDI, sus sonidos (SF2, SFZ y samples) y su preset .vital. Opción para crear
  automáticamente el preset de cada instrumento (unos 6 s por instrumento).
- **Alinear al compás 1**: si la canción empieza a mitad de compás, se añade silencio para que cada parte
  caiga en el tiempo 1 del DAW (MIDI y stems por igual).

Verificado releyendo los archivos (Neon Static): las 3.581 notas en Format 0 y 1, error de tiempo
≤ 0,3 ms en el inicio y ≤ 0,8 ms en el final, 13 marcadores, tonalidad Fm, compás 4/4 y nombres de pista.
Dos notas iguales que se solapan (algo que MIDI no admite en un mismo canal) se cortan justo antes de la
siguiente, para que todos los DAW lo lean igual.

**Detección de compás**: mide qué ciclo de acentos (cada 2, 3 o 4 pulsos) explica dónde caen los golpes
fuertes. Clips de prueba: 4/4 acertó 4 de 4, 3/4 4 de 4 y 6/8 solo 1 de 4 (se confunde con 3/4); canciones 4/4 del banco
23/24. Si dice «poca seguridad» o no es lo que esperas, elige el compás a mano en el Export Center
(se recuerda para ese proyecto).

### AI Synth Designer (2.6)
Botón **AI Synth Designer** en la cabecera. Analiza un sonido (audio subido o la pista de un proyecto),
lo reconstruye con un sintetizador de referencia y exporta el preset.

- **Audio Analyzer**: fundamental, armónicos, brillo, ruido, envolvente ADSR, transitorios, vibrato,
  trémolo, barrido de filtro, estéreo y detune, todo medido con unidades.
- **Synth Recognition**: Lead, Pluck, Pad, Bass, Sub Bass, Supersaw, Arpeggio, Synth Chord, Atmosphere,
  FX, Riddim Bass y Future Bass Lead, con puntuación. Son reglas sobre las medidas: es una estimación.
- **Sintetizador de referencia** (`synth/motor.py`): forma de onda continua, unísono con detune, sub, ruido,
  filtro LP/BP/HP con envolvente, ADSR, LFO, distorsión, delay, reverb y ancho estéreo.
- **Sound Matcher** (`synth/emparejar.py`): toca candidatos, los compara con el original (espectro log-mel
  en dos resoluciones, envolvente y estéreo) y optimiza con CMA-ES. Nunca entrega algo que se parezca
  menos que el punto de partida.
- **Preset Generator** por texto, en inglés o español («Create a deep riddim bass», «pad oscuro y ancho»).
- **Render** de nota, acorde, loop o la secuencia MIDI de la pista, a 44.1, 48 o 96 kHz y 16, 24 o 32 bits.
- **Exportación a Vital (.vital)** con el formato oficial, tomado del código fuente de Vital (GPLv3):
  nombres y escalas de `synth_parameters.cpp`, estructura de `load_save.cpp` y formas de onda como
  «líneas» (`line_generator.cpp`). Todos los parámetros escritos existen en Vital y están en su rango
  (prueba automática). Requiere Vital 1.5 o posterior. **No se ha probado abriéndolo en Vital.**
  El ruido no se exporta.
- **Por pista**: el preset, su .vital, el audio original y el reconstruido y la confianza (parecido medido)
  se guardan en `salida/synth/` junto al MIDI, y van en el paquete de FL Studio
  («6 - Presets de sintetizador»).

Medido (`pruebas/synth_pruebas.py`, 10 sonidos con preset desconocido): parecido 0.919 con el preset por
defecto, 0.951 solo con el análisis y **0.988 reconstruido**, en unos 8 s por sonido. Los parámetros se
acercan pero no son exactos: el cutoff se desvía 1.2 octavas (mediana) y el tipo de filtro acierta el 60 %,
porque presets distintos pueden sonar casi igual. Por eso se presentan como aproximación.
En Neon Static: Melodía 0.946 → 0.989, Bajo 0.956 → 0.979.

### Precisión y revisión (2.5 · Fase 1 de AI MIDI Studio)
- **Dónde termina cada nota** (`duraciones.py`): un modelo aprendido mira cómo se apaga cada tecla en su
  stem y corrige el final de la nota. Medido en canciones que no vio al entrenar: notas que terminan bien
  40 % → 55 % (banco nuevo) y 45 % → 53 % (banco antiguo); Note+Offset F1 0.214 → 0.295 y 0.323 → 0.383.
  En el bajo nunca acorta mientras sigue sonando fuerte (evita cortar bajos sintéticos sostenidos).
- **Confidence Score por nota**: la probabilidad de que la nota sea correcta. Calibrada en el banco: con
  confianza > 85 % acierta el 97 % de las notas; con < 30 %, solo 1 de cada 4.
- **Revisar notas dudosas** (botón «Dudosas» encima del piano roll): marca en ámbar las notas con poca
  confianza, salta de una a otra (‹ › o tecla N) y decide: «Es correcta», «Quitar» o «Quitar todas».
  Nada se cambia solo; todo se puede deshacer y se guarda como tu versión editada.
- **Combinado** (experimental): Basic Pitch + IA propia, nota a nota. En 48 canciones de prueba F1 0.510
  → 0.604, pero en una canción real perdió la mitad de la voz y del bajo, así que va como opción.
- **Métricas completas** (`pruebas/metricas.py`): Note F1, Note+Offset F1, Onset F1, Pitch accuracy,
  Offset accuracy, BPM accuracy, tonalidad y Chord accuracy.

  | Clásico (banco nuevo / antiguo) | |
  |---|---|
  | Note F1 | 0.524 / 0.703 |
  | Note+Offset F1 | 0.295 / 0.383 |
  | Onset F1 | 0.601 / 0.784 |
  | Pitch accuracy | 0.430 / 0.561 |
  | BPM accuracy | 1.00 / 0.92 (1.00 admitiendo doble/mitad) |
  | Tonalidad | 0.75 / 0.83 |
  | Chord accuracy | 0.88 / 0.91 |

### Transcriptor propio entrenado (2.4)
Desmezcla ya no depende solo de Basic Pitch: incluye **una red neuronal propia** (`transcriptor.py`,
`modelos/transcriptor.onnx`) entrenada con 120 canciones cuya partitura se conoce, **sobre los stems ya
separados por Demucs** y con mezcla tipo IA. Así aprende lo que pasa de verdad: fugas entre stems,
armónicos, ataques borrosos. Mira la energía de cada tecla, sus armónicos (octava, quinta) y el contexto
en el tiempo, y decide dónde empieza y termina cada nota.

Medido en canciones que no vio al entrenar (F1 de notas, la cadena completa con corrector):

| | Banco nuevo (sonido nunca visto) | Banco antiguo |
|---|---|---|
| Clásico (2.3) | 0.524 | 0.703 |
| IA propia en bajo, voz y sintes + clásico en piano y guitarra | **0.635** | **0.729** |

**Va como opción experimental** («Transcriptor» al convertir, o «Transcribir con la IA propia» en una
canción ya convertida): en la única canción real probada (Neon Static) detectó muy poca voz y bajo,
porque aprendió con canciones sintéticas. Compara con el botón A/B y quédate con la que suene mejor.
Funciona con onnxruntime: no hace falta instalar nada nuevo.

Probado y descartado (no mejoró): igualar el volumen de cada parte antes de transcribir (0.642 → 0.641;
las intros fallan por su contenido, no por volumen) y el separador BS-RoFormer (unas 5 h por canción sin
tarjeta gráfica).

- **A/B** junto a «Debajo suena» (o tecla **B**): cambia al instante entre la canción original y la
  reconstrucción con sus sonidos, en el mismo punto.

### Escucha: tocar, comparar y ajustar (2.3)
Después de corregir, Desmezcla **toca la reconstrucción con los sonidos recortados de cada stem** y la
compara con la canción, **parte por parte** (intro, coro, drop...):
- **Sonidos por parte:** si en una parte el instrumento suena distinto (otro filtro, otro preset), recorta
  sonidos de esa misma parte y se queda con ellos solo si, al tocarla, se parece más al stem. En el `.flp`
  esas partes usan sus propios canales (por ejemplo «Bajo (Drop 1) · F1»).
- **Volumen de cada nota igualado al stem:** las velocidades salen de cuánto suena cada nota de verdad.
- **Parecido por parte:** cada parte del mapa muestra su «% parecido»; las que bajan del 70% se marcan.
- **Escuchar reconstrucción:** en «Debajo suena» aparece la reconstrucción tocada con sus sonidos para
  compararla con la original.

Medido en el banco de pruebas: quitar o añadir notas solo porque «el espectro se parece más» **empeora** la
exactitud (el parecido premia meter notas de más), así que la escucha no cambia qué notas hay; eso lo decide
el corrector entrenado. (`escucha.CAMBIAR_NOTAS = True` lo activa para experimentar.)

### Reconstrucción por instrumento (2.2)
Antes, "separar por sonido" partía cada stem en pistas según la altura: una misma melodía
saltaba de "Voz 1" a "Voz 2" decenas de veces. Ahora cada nota va a la pista de su papel
musical. En canciones ya convertidas, pulsa **Reconstruir instrumentos** en el panel de IA
(no vuelve a separar los stems).

### Subir stems (lo más exacto)
Si tu plataforma (Suno, Udio…) te deja descargar los stems, elige **Stems separados** y
arrástralos todos. Desmezcla adivina el instrumento por el nombre del archivo (puedes cambiarlo)
y usa el perfil de corrección para stems limpios. En las pruebas: **bajo 99 %, piano 98 %,
guitarra 93 %, batería 97 %** (frente a ~70 % separando una mezcla).

### El MIDI suena como el stem
Al terminar, Desmezcla recorta de cada stem las notas más limpias (repartidas por todo el
registro, con su afinación fina y un bucle si el sonido es sostenido) y el golpe más limpio de
cada pieza de batería. En la app, **Sonido del MIDI: Del stem** toca cada nota con esos sonidos.
El botón ↻ los vuelve a recortar (por ejemplo, después de editar o corregir).

### Editor
**Editar notas** (o tecla E): arrastra una nota para moverla en tiempo y tono, tira de su borde
derecho para alargarla, haz clic en un hueco para añadir una nota en la pista elegida, Supr para
borrar, Cmd/Ctrl+Z para deshacer. *Imán 1/16* ajusta a semicorcheas. **Guardar edición** crea la
versión *Editado* (se descarga y se exporta como las demás).

### Partes de la canción
Desmezcla detecta la estructura (Intro, Verso, Pre-coro, Coro, Drop, Build-up, Break, Puente,
Outro) mirando qué instrumentos suenan en cada compás, la energía y qué partes se repiten. En
el **Mapa de la canción** puedes renombrarlas, cambiar su tipo, arrastrar sus bordes, dividir,
unir y escuchar cada una en bucle. Los cambios se guardan solos.

### Vista Playlist
Junto al piano roll, la pestaña **Playlist** muestra la canción como en FL Studio: una fila por
instrumento, la regla de compases, las partes en color y un clip por parte e instrumento con sus
notas en miniatura. Clic: ir a esa parte. Doble clic: abrir ese instrumento en el piano roll.
Clic en el nombre de una fila: silenciarla.

### Proyecto .flp (experimental)
**Abrir en FL Studio** crea un `.flp` con un canal Sampler por cada sonido sacado de la canción
(batería: uno por pieza; instrumentos: uno por zona de notas), un pattern por parte e instrumento
y el Playlist ordenado con marcadores, y lo abre en FL. El formato de FL no es público: el archivo
se genera a partir de los bloques de un proyecto real de FL 20.8 (ver `plantillas/LEEME.txt`) y se
comprueba releyéndolo, pero no se ha podido probar en FL. Si no abre, usa el paquete de importación.

### Actualizar sin desinstalar
Botón **v2.x** (arriba a la derecha) → arrastra `Desmezcla_actualizacion_X.zip` → se instala y
se reinicia sola. Comprueba que el paquete es de Desmezcla, que cada archivo coincide con su huella
SHA-256 y guarda una copia de los archivos reemplazados en `.respaldo/`. Para crear un paquete:
`python herramientas/crear_actualizacion.py`.

### Exportar para FL Studio
El botón **Exportar para FL Studio** descarga un .zip con:
- `1 - MIDI`: MIDI completo con marcadores de cada parte, una versión para el SoundFont completo,
  un MIDI por pista y `Secciones/`: **un MIDI por parte** (empieza en el compás 1, para usarlo
  como pattern) y dentro, uno por instrumento
- Alineación: si la canción tiene anacrusa se añade un silencio al principio para que cada
  parte caiga justo en un compás de FL; el LEEME trae la tabla de en qué compás va cada pattern
- `2 - Instrumentos SoundFont`: un `.sf2` por instrumento con **sus propios sonidos**
  (FL Studio: Fruity Soundfont Player) y `Cancion completa.sf2`
- `3 - SFZ y samples`: los mismos sonidos en `.wav` + `.sfz`
- `4 - Bateria one-shots`: cada golpe en `.wav` para FPC o Channel Sampler
- `5 - Stems de audio`
- `LEEME - Como abrir en FL Studio.txt` con los pasos

FL Studio no permite crear su archivo de proyecto (.flp) desde fuera: el paquete está pensado
para importarlo en un par de minutos siguiendo el LEEME.

## Corrección con IA

Al terminar cada conversión, `corrector.py` revisa todas las notas con dos modelos
aprendidos y con reglas basadas en el audio de cada stem:

- **Batería** (`bateria_ia.py`, `modelos/bateria.joblib`): detecta cada golpe y un clasificador
  decide qué piezas suenan (bombo, caja, hi-hat cerrado/abierto, platos, toms). Entrenado con
  patrones de 7 kits distintos y con baterías separadas por Demucs.
- **Notas** (`modelo_notas.py`, `modelos/notas.joblib`): para cada nota mide ~40 rasgos del
  audio y del contexto y decide mantener, borrar o mover de octava.
- **Reglas**: notas repetidas fusionadas, misma nota en dos stems, armónicos, semitonos,
  octavas, alineación de ataques, ajuste opcional a la rejilla.
- **Análisis**: tonalidad, acordes por tiempo y choques entre instrumentos.

**Intensidad**: *Prudente* (por defecto) solo borra lo que el modelo da por muy seguro y no toca
voz ni bajo. *Agresiva* deja que el modelo decida todo: puntúa más en el banco de pruebas, pero
en música real puede quitar notas buenas. Compara las dos con el botón Original / Corregido.

### Exactitud medida (`pruebas/`)

**Banco v2** (`pruebas/generar2.py`): canciones de 1,5–2 min con estructura (intro, verso, coro,
drop…), mezcla tipo IA (reverb, compresión, saturación, EQ, limitador, mp3). Se entrena con
FluidR3 y TimGM6mb (72 canciones) y se mide con **12 canciones de MuseScore General**, un sonido
que la IA nunca vio. F1 de notas (inicio ±50 ms, misma altura):

| | v2.0 | v2.1 | v2.3 |
|---|---|---|---|
| Notas, total (Prudente / Agresiva) | 0.50 / 0.55 | 0.52 / 0.58 | 0.52 / 0.58 |
| Bajo (en su pista) | 0.23 | 0.34 | **0.81** (reconstrucción 2.2) |
| Batería | 0.91 | **0.96** |
| Partes: límites (±1 compás) | 0.54 | **0.65** (Equilibrada) · **0.81** (IA completa) |
| Partes: tipo correcto | 0.38 | **0.45** (Equilibrada) · **0.71** (IA completa) |

Con stems limpios (perfil "stems"): bajo 0.99, piano 0.98, guitarra 0.93, batería 0.97.

En "Neon Static" (canción real, sin partitura) la detección "IA completa" no encontró ningún
coro, por eso la opción por defecto es "Equilibrada" (límites aprendidos + nombres por reglas).

Repetir las pruebas:
```bash
python pruebas/generar2.py prueba --n 12 --inicio 300 --soundfonts MuseScore_General.sf3
python pruebas/evaluar.py prueba --sin-correccion
python pruebas/medir.py prueba '{"intensidad":"prudente"}' '{"intensidad":"agresiva"}'
python pruebas/evaluar_partes.py prueba --detalle
```
Reentrenar: `python modelo_notas.py entrenar bancos...`, `python bateria_ia.py entrenar bancos...`,
`python estructura.py entrenar bancos...`.

## Instalación manual (Python 3.10–3.13)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install --no-deps basic-pitch
```
(`--no-deps` evita que Basic Pitch intente instalar TensorFlow; usa el modelo ONNX.)

## Uso

```bash
python app.py                      # interfaz en el navegador
python ia_a_midi.py cancion.mp3    # o por línea de comandos
python ia_a_midi.py cancion.mp3 -o salida --max-timbres 4 --sensibilidad 0.9
python ia_a_midi.py x.wav --stems-existentes carpeta_con_stems   # salta Demucs
```

| Opción | Qué hace |
|---|---|
| `--modelo` | `htdemucs_6s` (6 stems) o `htdemucs_ft` (4 stems, más limpio) |
| `--max-timbres N` | máximo de sub-instrumentos por stem (1 = no dividir) |
| `--sensibilidad` | <1 detecta más notas, >1 menos (menos notas fantasma) |
| `--dispositivo` | `cuda` / `mps` / `cpu` (auto) |

Con GPU tarda ~1 min por canción; en CPU, 5–15 min.
