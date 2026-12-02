# 3.16 · Plan de entrenamiento y validación (propuesta; no se entrena hasta que se autorice)

## Principios

1. El modelo nuevo es **independiente y queda desactivado**: archivos nuevos (`modelos/transcriptor_316.*`), sin tocar
   `transcriptor.joblib` ni el flujo de producción.
2. **Ninguna métrica de entrenamiento cuenta como prueba de mejora.**
3. **Calibración:** umbrales elegidos solo con la partición de validación; nunca con las pruebas.

## Datos

| Fuente | Uso | Proporción por lote |
|---|---|---|
| Vital, presets de vital_sounds (CC BY-SA 4.0) | Entrenamiento con presets reservados para prueba | 40 % |
| FluidSynth, GeneralUser GS | Entrenamiento (diversidad GM) | 40 % |
| Bancos `b2train`/`b4`/`entreno` regenerados (GM, mezcla + Demucs) | Entrenamiento: conservar lo que ya funciona | 20 % |

El muestreo es por fuente en cada lote, para que ninguna fuente domine por tener más ejemplos.

## Particiones (sin contaminación)

- **Presets de Vital reservados para prueba:**
  - por preset: 1 de cada 4 de cada familia;
  - y por familia completa: la familia Keys entera se reserva, para medir generalización a una familia no vista.
- **Soundfont reservado para prueba:** TimGM6mb. GeneralUser GS solo se usa para entrenar.
- **Todos los renders y procesados de una misma partitura** (limpio, reverb, MP3, Demucs) van a la **misma partición**,
  agrupados por semilla de la partitura.
- **Solo evaluación, nunca entrenamiento:**
  - las 8 canciones de FL del usuario;
  - Neon Static;
  - los bancos de prueba regenerados (sintético 300–311 y GM 1000–1011);
  - los experimentos A–G.
- Cada archivo lleva su procedencia en `etiquetas/*.json` (preset, licencia, semilla, procesado).

## Objetivo de entrenamiento (etiquetas)

| Mapa | Contenido |
|---|---|
| ataque, nota | Notas musicales: altura principal (A) más capas de octava de la partitura y del preset (C), que también son notas reales |
| capa (multitarea, variante E) | 1 donde la energía es una capa de octava de otra nota, para que la red aprenda a no confundirla con un armónico ni a descartarla |
| incertidumbre | Varianza entre 5 modelos (ensemble) o dropout en inferencia. Se estudia solo si las variantes básicas mejoran |

Lo que no está en la lista de capas (armónicos, unison, ruido) es «no nota». Nunca se etiqueta desde el espectrograma.

## Arquitectura

Primero se **amplía** la actual (refinamiento sobre Basic Pitch, CNN de 47 k parámetros):
1. **Entrada:** se añade una CQT de 3 bins por semitono (36 por octava) y su diferencia temporal, para resolver unison y capas.
2. **Salida:** tercera cabeza «capa de octava» (multitarea).
3. **Contexto:** campo receptivo de ±48 teclas (para cubrir grave + agudo a 3–4 octavas); hoy es de ±37.

Una arquitectura nueva solo se considera si la ampliada no mejora en la ablación.

## Ablación (cada variante con 3 semillas; se informa la media y la dispersión)

| Variante | Datos | Etiqueta de capa | Procesados (Demucs/reverb) |
|---|---|---|---|
| A | Modelo actual sin cambios | — | — |
| B | Actuales + FluidSynth | No | No |
| C | Actuales + Vital | No | No |
| D | Actuales + Vital + FluidSynth | No | No |
| E | Como D | **Sí** (cabeza de capa) | No |
| F | Como D, con las capas tratadas como notas sin cabeza propia | No | No |
| G | Como E | Sí | **Sí** |

Solo se atribuirá una mejora a las etiquetas de capa si **E supera a F** en las pruebas.

## Evaluación (por canción, nunca solo promedios)

- **Datos:**
  - sintético 300–311 y GM 1000–1011;
  - las 8 canciones de FL;
  - Neon Static (síntoma: cobertura de voz y bajo);
  - A–G;
  - presets y soundfont reservados.
- **Métricas:**
  - F1, P y R;
  - notas falsas y faltantes;
  - notas destruidas frente a recuperadas respecto a Basic Pitch y al modelo actual;
  - error de inicio y de duración.
- **Desgloses:** por instrumento, por densidad polifónica, por clase (capa de octava, nota débil, acorde denso) y por
  procesado.

## Criterios de aceptación

Son los del encargo, punto 12. Se recomienda integrar solo si:
- mejora las tres familias de bancos;
- **ninguna canción** de prueba empeora en F1;
- no aumenta las notas falsas sin justificación;
- mejora en acordes densos, notas débiles y capas de octava;
- mantiene voz y bajo;
- no reproduce el problema de Neon Static;
- generaliza a presets no vistos;
- usa umbrales fijos, no ajustados por canción.

## Recursos

- **Disco:**
  - banco de entrenamiento de unas 10 h a 22,05 kHz mono: unos 1,6 GB (0,9 GB en FLAC);
  - renders originales opcionales: unos 9,5 GB.
  - Hay 44 GB libres.
- **Tiempo de CPU (4 núcleos):**
  - generar 10 h de audio: unas 3 h, de las que 1,5 h son de Vital;
  - Demucs sobre las mezclas: unas 6–8 h;
  - entrenar cada variante: 1–3 h;
  - ablación completa (7 × 3 semillas): unos 2–3 días de CPU.
