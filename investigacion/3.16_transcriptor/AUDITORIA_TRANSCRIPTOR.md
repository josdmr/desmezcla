# 3.16 · Auditoría del transcriptor propio actual (`transcriptor.py` + `modelos/transcriptor.joblib`)

Base: proyecto 3.14.0 restaurado en `main` (commit `4e853ac`). Análisis del código y del modelo guardado.
No se ha modificado nada.

## 1. Qué es

Es una **red de refinamiento sobre Basic Pitch**, no un transcriptor desde el audio. En cada cuadro y para cada una
de las 88 teclas recibe lo que Basic Pitch ya calculó más un poco de energía del stem, y devuelve dos probabilidades:
«empieza una nota» y «suena una nota».

| Elemento | Detalle (código) |
|---|---|
| Entrada (`entradas`) | 12 canales × T cuadros × 88 teclas (La0–Do8). Hay 3 canales del *contorno* de Basic Pitch (3 bins por semitono), su probabilidad de nota y la de ataque, la energía CQT de la tecla (1 bin/semitono, en dB normalizados al percentil 99,5 de la canción, recortada a [0, 1,2]), la subida de esa energía en 2 cuadros y 5 canales con el tipo de stem. La red añade un canal más con la posición de la tecla. |
| Resolución temporal | 22 050 Hz, salto de 256 muestras: **11,6 ms por cuadro**. |
| Red (`crear_red`) | CNN 2D (tiempo × tecla), 24 canales y **46 802 parámetros**. Tiene 8 bloques residuales; dos usan dilatación de **12 teclas** (octava), uno de **7** (quinta) y tres son dilataciones temporales (2, 4, 8). Comparte pesos entre teclas. |
| Campo receptivo (medido) | **±34 cuadros (±0,39 s)** y **±37 teclas**. |
| Salida | Logits de ataque y de nota, (T, 88). |
| Pérdida | BCE del ataque, con peso 8 en el cuadro exacto y 2 en sus vecinos (objetivo 0,5), más BCE de la nota, con peso 2 en positivos. **Una sola clase por tecla: suena o no suena.** |
| Entrenamiento | 3 000 pasos con lotes de 12 trozos de 256 cuadros (~3 s), AdamW con OneCycle a 3e-3. Aumentos: transposición ±3 semitonos y cambio de volumen solo en el canal de energía. Valida con 1 de cada 8 canciones (por nombre) y guarda la de menor pérdida de validación. |
| Decodificación | Un pico de ataque ≥ `u_on` abre la nota; se cierra tras 2 cuadros con nota < `u_fr`. Mínimo de 3 cuadros. La velocity sale de la probabilidad de ataque. |
| Umbrales guardados | `todos: [0,5, 0,2]` (`transcriptor.json`). |
| Integración | En `ia_a_midi.convertir` con `transcriptor="auto"` el orden es: combinador (si `activo`), después la IA propia (si `activo`), después Basic Pitch. **Las dos están desactivadas** (`activo: false`), así que en producción manda Basic Pitch. Si se activara, solo se usaría en `bass`, `vocals` y `other`; voz y bajo pasan además por `forzar_monofonia`. |
| Combinador | Desactivado (`activo: false`, umbral 0,45, 48 canciones). |

## 2. Datos y etiquetas

- **Canciones de entrenamiento:** 120 carpetas: `b2train` 36, `trA` 24, `b4` 24 y `entreno` 36. Las 24 de `trA`
  tienen **exactamente la misma partitura** que 24 de `b2train` (comprobado antes del reinicio), así que son
  **96 composiciones únicas**. Todas se renderizaron con **soundfonts GM** (sobre todo FluidR3_GM) y se separaron
  con Demucs.
- **Etiquetas (`repartir_verdad`):** cada nota real se asigna **a un único stem de Demucs**, aquel donde más energía
  tiene en su tecla, con +3 dB a favor del stem de su propia categoría. Después se convierte en dos mapas binarios
  (ataque y nota).
- **Medición previa** (`transcriptor.json`): sintético b2test 0,524 → 0,635 y «banco» 0,703 → 0,729. Ninguna
  partitura de entrenamiento coincide con esos bancos.

## 3. Qué puede aprender y qué no

| Aspecto | Comportamiento actual |
|---|---|
| **Notas simultáneas** | Cada tecla es independiente (salida multi-etiqueta). La polifonía cabe, pero la red solo ve ±37 teclas y ±0,39 s. |
| **Fundamentales frente a armónicos** | Solo indirectamente. La dilatación de 12 y de 7 deja comparar una tecla con su octava y su quinta. No hay espectro de alta resolución ni medida de estructura armónica: la energía es de 1 bin por semitono. La etiqueta no distingue «armónico» de «nada»: los dos son 0. |
| **Capas de octava** | **No se representan.** Si un preset dobla a la octava, la etiqueta solo tiene la nota MIDI. La capa queda como «0», igual que un armónico, o como nota real si el MIDI la tiene como nota aparte. Los datos GM casi no tienen capas, así que la red no ha visto el caso. |
| **Notas débiles** | La energía está normalizada a cada canción y recortada. La red no tiene una señal explícita de nivel relativo dentro del acorde; depende de lo que dé Basic Pitch. |
| **Ataques lentos** | La etiqueta de ataque es un punto (±1 cuadro) en el inicio MIDI. En un pad con 150 ms de ataque, el aumento de energía llega mucho después. La red puede aprender ese retraso, pero los datos GM tienen pocos ataques lentos. |
| **Altura que suena distinta de la MIDI** | No existe en GM. En Vital es habitual (el preset «Sub» de vital_sounds transpone sus osciladores −24). |
| **Incertidumbre** | No hay. Solo probabilidades sin calibrar. |
| **Velocity** | No se aprende. Se deriva de la probabilidad de ataque. |

**Conclusión:** como la red solo refina lo que da Basic Pitch y no tiene etiquetas de armónico ni de capa, **añadir más
datos GM no puede enseñarle a distinguir capas de octava de armónicos**. Hacen falta tres cosas:
1. etiquetas con esa distinción, sacadas de la configuración real del sintetizador;
2. probablemente una entrada espectral de más resolución (multirresolución, o el contorno de Basic Pitch con más peso);
3. una medición que compare con y sin estas etiquetas (ablación E/F) antes de atribuirles cualquier mejora.

## 4. Neon Static

La nota del modelo dice: «detecta muy poca voz y bajo». **No se puede diagnosticar sin el audio.** El mp3 y su proyecto
se perdieron con el reinicio del contenedor y hay que volver a subirlos. Lo que se comprobará entonces:
1. distribución de las probabilidades de ataque y de nota en los cuadros con voz o bajo (pYIN como referencia de
   cuadros con altura), frente a los umbrales 0,5 y 0,2;
2. cuántas notas da Basic Pitch frente a la red, por stem;
3. si la pérdida viene de los umbrales (calibrados en datos sintéticos), de la monofonía forzada o de entradas fuera
   de dominio (voz de IA con mucha reverb, bajo de sintetizador).

Neon Static **no tiene partitura**: solo se puede medir el síntoma (cobertura de voz y bajo), no la exactitud.
