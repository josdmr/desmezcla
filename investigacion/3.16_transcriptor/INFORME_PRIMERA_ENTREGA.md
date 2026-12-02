# 3.16 · Primera entrega: transcriptor propio (sin entrenar todavía)

- **Rama:** `investigacion-3.16` en `josdmr/desmezcla`. `main` es el proyecto 3.14.0 subido por el usuario.
- **Producción sin cambios:** ni código de la app, ni modelos, ni exportaciones. El transcriptor propio sigue desactivado.
- **Herramientas, todas en este directorio:**
  - `piloto_vital.py`, `piloto_fluidsynth.py`, `procesar_piloto.py`, `verificar_etiquetas.py`;
  - `linea_base.py`, `experimentos_AG.py`;
  - el parche de Vital.

## 0. Aviso sobre el entorno

El contenedor anterior se reinició por falta de disco y **se perdió todo lo local**: el repositorio con los commits
posteriores a la 3.14.0, los bancos, tus canciones de FL y Neon Static. Todo se ha rehecho en una máquina nueva.

**Las cifras de esta entrega no son comparables una a una con las de fases anteriores.** Los bancos sintéticos se han
regenerado con las mismas semillas (mismas partituras, comprobado), pero con otros soundfonts: GeneralUser GS y
TimGM6mb. FluidR3_GM y MuseScore General no se pueden descargar desde esta red.

**Pendiente de que el usuario vuelva a subirlos:**
- las 8 canciones de FL (`.flp` y `.wav`);
- Neon Static.

Sin ellos, los puntos 2 y 4 están incompletos.

## 1. Auditoría del transcriptor actual

Detalle en `AUDITORIA_TRANSCRIPTOR.md`.

- **Qué es:** una CNN de 47 k parámetros que **refina la salida de Basic Pitch**, no un transcriptor desde el audio.
- **Etiquetas:** binarias (ataque y nota). No distinguen armónico de capa.
- **Datos:** 96 partituras únicas (no 120), todas GM.
- **Campo receptivo:** ±0,39 s y ±37 teclas.

No puede aprender capas de octava porque sus etiquetas no las representan. Añadir más datos GM no lo arregla.

## 2. Línea base (Basic Pitch de producción frente al transcriptor propio, mismos stems de Demucs)

Detalle por canción en `linea_base_resultados.json`.

| Banco (12 canciones cada uno) | | F1 | P | R | Falsas | Faltantes | Inicio (mediana) | Duración (mediana) |
|---|---|---|---|---|---|---|---|---|
| Sintético 300–311 | Basic Pitch | 0,445 | 0,33 | 0,69 | 12 627 | 2 652 | 9 ms | 75 ms |
| | Propio | **0,644** | 0,64 | 0,66 | 3 411 | 2 863 | 5 ms | 48 ms |
| GM 1000–1011 | Basic Pitch | 0,575 | 0,46 | 0,79 | 3 098 | 761 | 10 ms | 79 ms |
| | Propio | **0,713** | 0,69 | 0,76 | 1 116 | 860 | 7 ms | 81 ms |

Como referencia, la Corregida de la app en esos mismos bancos da F1 0,569 y 0,637.

**Comparación por canción:** el propio mejora el F1 en **24 de 24** canciones. Pero **lo hace sobre todo por precisión**
(menos notas falsas) y **pierde recall en lo que importa**:

| | Notas que destruye (Basic Pitch las acierta, el propio no) | Notas que recupera |
|---|---|---|
| Sintético | 1 196 | 985 |
| GM | 388 | 289 |

| Recall por instrumento | Basic Pitch → propio |
|---|---|
| Bajo | 0,96 → 0,88–0,90 |
| Guitarra | 0,64 → 0,51 (sintético) y 0,73 → 0,68 (GM) |
| Voz | 0,54 → 0,48 (sintético) |
| Otros | 0,52 → 0,70 (mejora) |

Esto **reproduce en datos con verdad el síntoma de Neon Static: pierde voz y bajo.**

## 3. Experimentos controlados A–G

FluidSynth con GeneralUser GS y 40 ensayos por condición. Detalle en `experimentos_AG_resultados.json`.

| Condición | Basic Pitch (recall de la nota objetivo) | Propio |
|---|---|---|
| A · 8.ª / 12.ª / 15.ª | 0,93 / 0,53 / 1,00 | 0,75 / **0,83** / 0,93 |
| B · capa de octava: sierra / pad / piano | 0,23 / 0,00 / 0,68 | **0,05** / 0,00 / 0,38 |
| C · acordes de 4 / 5 / 6 notas (recall total) | 0,80 / 0,75 / 0,77 | **0,61 / 0,50 / 0,52** |
| D · nota 60 de velocity más suave | 1,00 | 0,93 |
| E · ataque sobre acorde sostenido | 1,00 | 1,00, pero 4,3 falsas por ensayo |
| F · grave + aguda a 3 octavas | 1,00 | **0,78** |
| G · cuerdas / metales / órgano (recall · falsas por ensayo) | 0,39 · 8,0 / 0,39 · 4,5 / 0,78 · 20 | **0,60 · 1,7 / 0,70 · 0,8 / 0,70 · 2,1** |
| G · pad | 0,01 | 0,02 (los dos fallan: ataque lento) |

**Conclusión:** el modelo actual es **peor que Basic Pitch** justo en acordes densos, capas de octava e intervalos
amplios. Es mejor en timbres sostenidos (cuerdas, metales, órgano) y mete muchas menos notas falsas. **Hay una
oportunidad medible de mejora**, porque Basic Pitch recupera mucho más en acordes densos (0,77 frente a 0,52), pero el
modelo actual no la aprovecha.

## 4. Neon Static

**No se puede diagnosticar ahora.** El audio se perdió con el reinicio. Lo que sí se ha medido en datos con verdad
(punto 2) es **el mismo síntoma**: el propio pierde recall en voz y bajo. La causa probable, por la auditoría:
- umbrales calibrados en datos sintéticos (`[0,5, 0,2]`);
- más la monofonía forzada;
- más la falta de voces y bajos de sintetizador en el entrenamiento.

Queda pendiente de comprobar con el audio.

## 5. Verificación de Vital

- **Plugin:** no hay binario de Vital en este entorno. Se compiló sin interfaz desde su código oficial (GPLv3), sin
  curl ni licencias, y se le añadió un modo `--render-events`.
- **Ese modo:**
  - carga presets `.vital` reales;
  - toca eventos (segundo, on/off, nota, velocity) con precisión de muestra (bloques de 64);
  - elige la frecuencia de muestreo y la duración;
  - escribe WAV de 24 bits.
- **Reproducible:** el mismo preset y los mismos eventos dan el mismo audio, porque el render no tiene entrada en tiempo
  real.
- **Limitaciones:**
  - no hay automatización de parámetros durante el render;
  - el binario no es el Vital comercial: es el código abierto, compatible con los presets.
- **Hallazgo de producción:** el cargador de Vital exige el bloque `settings.sample`, y los `.vital` que exporta
  `synth/vital.py` no lo traen. Hay que comprobar en el Vital comercial si los abre.

## 6. Verificación de FluidSynth

- **Versión:** 2.4.0 compilado desde su código fuente (`apt` está bloqueado). Sin libsndfile, así que un envoltorio
  convierte su PCM crudo a WAV.
- **Soundfonts:**
  - **GeneralUser GS** (licencia de uso libre, comercial incluida);
  - **TimGM6mb** (GPL-2.0, incluido en pretty_midi).
  - FluidR3_GM y MuseScore General no se pueden descargar desde esta red.

## 7. Banco piloto de Vital

- **Contenido:** 156 clips de 9,5 s (39 presets reales de vital_sounds, CC BY-SA 4.0, × 4 escenarios rotativos):
  - acordes de 2 a 6 notas;
  - nota débil en acorde;
  - intervalos amplios;
  - octava en la partitura;
  - ataques escalonados;
  - melodía;
  - densidad;
  - registros;
  - y, en los presets de una voz: saltos sucesivos y dinámica alternada.
- **Lo que hubo que corregir en el camino, porque falseaba las etiquetas:**
  1. **Polifonía del preset.** Los 11 bajos y 11 de los 15 leads tienen 1 voz, y algunos pads tienen 3 o 5. Un acorde MIDI
     en un preset de 1 voz suena como una sola nota. Ahora la partitura nunca supera las voces del preset.
  2. **Altura real.** Altura = nota MIDI + transposición del oscilador + `voice_transpose`.
- **Capas sacadas de la configuración real:**
  - capas de octava, como «Abyss» (−24/−12) o «Dream» (0/+12);
  - unison de hasta 7 voces;
  - ataques de hasta 1,4 s;
  - glide (portamento de 0,03 a 0,21 s).

## 8. Banco piloto de FluidSynth

- **Contenido:** 80 clips (20 programas GM × 4 escenarios): piano, piano eléctrico, órgano, 4 guitarras, 2 bajos,
  2 cuerdas, 3 voces, trompeta, metales, saxo, flauta, lead de sierra y pad.
- **Capas:** salen de las zonas del soundfont (tecla, velocity, `coarseTune`/`fineTune`, `scaleTuning`).
- **Límite encontrado:** la altura grabada de cada muestra no siempre coincide con su cabecera. En el órgano, un
  `coarseTune −12` compensa la cabecera. Por eso en GM **la altura principal es la nota MIDI**: los sets GM se afinan
  así. La transposición de cada zona solo se usa en relación con la principal.
- **Capas encontradas:** 519 capas de la misma altura (estéreo o unison), 21 de intervalo (una capa de «overtones» del
  piano eléctrico) y **ninguna capa de octava**. Esto confirma que los datos GM no enseñan capas de octava.

## 9. MIDI y etiquetas de referencia

- **Por clip:** `audio/*.wav`, `midi/*.mid` y `etiquetas/*.json`.
- **Cada nota de la etiqueta incluye:**
  - nota MIDI, inicio, fin y velocity;
  - altura principal y lista de capas, cada una con su clase:
    - A: principal;
    - C: capa de octava;
    - C2: capa de intervalo;
    - D: unison de la misma altura;
    - E: no tonal o con altura modulada.
  - glide posible.
- **Datos del preset:** polifonía, ataque, release y modulaciones.
- **Procedencia:** preset y licencia, y semilla.
- **Los armónicos (B)** no se etiquetan por frecuencia: son todo lo que suena y no está en la lista de capas. **Nada
  sale del espectrograma.**

## 10. Verificación de etiquetas contra el audio (`verificar_etiquetas.py`)

| Banco | Notas | La altura etiquetada suena | Silencio antes de la 1.ª nota | Es un pico | Hay ataque | Ataque a tiempo |
|---|---|---|---|---|---|---|
| Vital limpio | 2 415 | **100 %** | **100 %** | 92 % | 87 % | 84 % |
| FluidSynth limpio | 1 421 | **100 %** | **100 %** | 88 % | 88 % | 83 % |
| Reverb / compresión / MP3 | 266 cada uno | 100 % | 100 % / 100 % / 94 % | 95–96 % | 94–95 % | 86–90 % |
| Mezcla Vital + GM | 273 | 100 % | 100 % | 65 % | 63 % | 78 % |
| Tras Demucs | 273 | 99 % en algún stem | — | — | — | — |

- **Lo que queda por debajo de 100 %** son efectos acústicos, no etiquetas mal puestas:
  - vecinos armónicos dentro de un acorde;
  - ataques lentos;
  - el pre-eco del MP3;
  - ventanas de la CQT en graves. La primera versión del verificador mostraba falsos «sonido antes de la nota» por
    ellas; se corrigió midiendo el silencio en el dominio del tiempo.
- **En Vital, el 41 % de las notas suena a una altura distinta de su nota MIDI.** La altura principal está 11,7 dB por
  encima de la tecla MIDI (mediana). Una etiqueta ingenua estaría mal en 4 de cada 10 notas.
- **Demucs no siempre pone cada nota en el stem esperado** (el bajo GM acaba en «other» 18 de 28 veces). La asignación
  de notas a stems debe hacerse por energía, como ya hacía el entrenamiento anterior.

## 11. Almacenamiento

| Formato | Por hora de audio |
|---|---|
| Render original, 44,1 kHz estéreo 24 bits | 0,95 GB |
| 44,1 kHz estéreo 16 bits | 0,64 GB |
| **22,05 kHz mono 16 bits** (lo que usa el modelo) | **0,16 GB** |
| FLAC 22,05 kHz mono | ~0,09 GB |

**Piloto:**
- 541 MB de audio limpio y 239 MB procesados;
- 4 MB de etiquetas y MIDI;
- las versiones v1 descartadas se guardan aparte (522 MB) por si hay que revisarlas.

**Disco:** 44 GB libres.

## 12. Plan de entrenamiento y validación

En `PLAN_ENTRENAMIENTO.md`:
- **datos:** Vital, FluidSynth y GM antiguo, en proporciones fijas por lote;
- **particiones:** por preset, por familia (Keys reservada), por soundfont (TimGM6mb reservado) y por partitura;
- **ampliación** de la arquitectura actual;
- **ablación A–G** con 3 semillas;
- **criterios de aceptación** del encargo.

## 13. Riesgos

1. **Pocos presets:** 39, de un solo autor. Hay riesgo de aprender su «sonido». Hacen falta más presets con licencia
   clara, o presets propios construidos con las wavetables CC0 de open-vital-resources.
2. **Música real:** sin las 8 canciones de FL no hay verdad de música real. Hoy todo lo medido es sintético.
3. **Soundfonts distintos a los originales:** las cifras no son comparables con fases anteriores.
4. **Etiquetas GM de altura:** dependen de que el soundfont esté bien afinado. El órgano de GeneralUser muestra que la
   cabecera de la muestra puede no coincidir con lo que suena.
5. **El modelo actual ya pierde voz y bajo:** cualquier variante nueva debe medirse en voz y bajo antes que en F1 global.
6. **CPU:** la ablación completa son unos 2–3 días de cómputo.
7. **Basic Pitch 0.4.0 en Python 3.13** se instaló sin sus dependencias declaradas: no admite 3.13 oficialmente, aunque
   el modelo ONNX funciona.
8. **Licencias:** vital_sounds es CC BY-SA 4.0. Si algún modelo entrenado con esos datos se distribuye, hay que valorar
   la atribución.

## Recomendación

- **La generación de datos funciona y las etiquetas están verificadas.** Se puede entrenar.
- **Hay una oportunidad medible:** en acordes densos el actual recupera mucho menos que Basic Pitch (0,52 frente a
  0,77). El actual pierde voz, bajo y guitarra frente a Basic Pitch. Y los datos GM no tienen capas de octava, mientras
  que los de Vital sí.
- **Antes de autorizar el entrenamiento completo, conviene recuperar:**
  - las 8 canciones de FL;
  - Neon Static.

  Sin ellas, el criterio de aceptación de la música real no se puede comprobar.
