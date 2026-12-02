# 3.16 · Evaluación oficial del híbrido H316 (Basic Pitch + transcriptor propio + validador)

Ejecución autorizada en este orden: ajuste → rasgos → entrenamiento → congelación → evaluación. **Nada se modificó
después de mirar el conjunto bloqueado.**

**Commits:**
- `695c823`: validador congelado, con su manifiesto, antes de la evaluación;
- `99980dd`: resultados.

**Producción, modelos publicados y exportaciones:** sin cambios.

## 1. Datos y particiones

| Conjunto | Contenido | Uso |
|---|---|---|
| Ajuste | 24 canciones (generar2.py, semillas 7200–7223) | 16 para entrenar (7200–7215) y 8 para validación interna (7216–7223). Umbrales elegidos solo aquí |
| Prueba bloqueada | Sintético (12, semillas 7300–7311) y GM (12, semillas 1000–1011) | Solo evaluación final |
| Piloto | 236 clips (156 Vital, 80 FluidSynth) en dos verdades: principal y principal+octavas | Evaluación por separado |

**Verificación antes de entrenar (pasos 1 y 2):** 48 de 48 canciones y 472 de 472 clips correctos, con rasgos vigentes,
finitos y correspondientes a sus entradas actuales. Hay 2 avisos: dos notas de la verdad GM empiezan a −0,5 y −2,8 ms,
por un fallo de `pruebas/generar.py` que suma un desplazamiento aleatorio sin limitarlo a 0. Se tratan como 0, igual que
hacen las métricas.

**Límite de la independencia:** las particiones están separadas por partitura (semilla o uid). Los bancos de ajuste y de
prueba usan los **mismos soundfonts** (GeneralUser GS y TimGM6mb), así que la prueba no mide generalización a timbres
nuevos. El piloto de Vital sí la mide, porque el validador no vio ningún preset de Vital.

## 2. Validador congelado

| Elemento | Valor |
|---|---|
| Umbrales | `u_alta` 0,35 y `u_baja` 0,25, elegidos en la validación interna (F1 de ajuste 0,772; no es una estimación de prueba) |
| Esquema | `h316-v4-8-2d399dfac74c` |
| Huella del modelo | MD5 `d45f38d4…`, SHA-256 `3dd52469…` |
| Notas reales del ajuste sin asignar a un stem | 2 204 de 17 017 (13,0 %): 1 488 ambiguas entre dos stems (8,7 %) y 716 posibles armónicos (4,2 %) |
| Candidatas excluidas del entrenamiento por esa ambigüedad | 1 646 de 33 016 (5,0 %) |
| Propuestas en la validación interna | Precisión 0,32 con `u_baja` 0,25; 0 referencias desplazadas en todos los umbrales |

## 3. Conjunto bloqueado

| Banco | Sistema | Micro F1 | Precisión | **Recall** | Macro F1 | Falsas | Omitidas | Errores de octava | Duplicados |
|---|---|---|---|---|---|---|---|---|---|
| Sintético | Basic Pitch | 0,443 | 0,324 | **0,696** | 0,445 | 12 627 | 2 652 | 753 | 5 026 |
| | Propio | 0,651 | 0,632 | **0,671** | 0,644 | 3 411 | 2 863 | 409 | 1 154 |
| | **Híbrido** | **0,733** | **0,851** | **0,644** | **0,724** | **987** | 3 099 | **186** | **30** |
| GM | Basic Pitch | 0,570 | 0,452 | **0,771** | 0,575 | 3 098 | 761 | 225 | 873 |
| | Propio | 0,713 | 0,688 | **0,741** | 0,713 | 1 116 | 860 | 153 | 340 |
| | **Híbrido** | **0,764** | **0,851** | **0,694** | **0,763** | **402** | 1 017 | **76** | **22** |

**Comparación de notas por referencias emparejadas:**

| Comparación | Sintético | GM |
|---|---|---|
| Notas que Basic Pitch acierta y el híbrido destruye / referencias que el híbrido recupera sobre Basic Pitch | 1 148 / 701 | 430 / 174 |
| Notas que el propio acierta y el híbrido destruye / referencias que el híbrido recupera sobre el propio | 779 / 543 | 304 / 147 |
| Canciones en las que el híbrido empeora el F1 frente a Basic Pitch / frente al propio | 0 / 0 (de 12) | 0 / **1** (de 12) |

**Propuestas** (no se incorporan; son para revisarlas):

| | Sintético | GM |
|---|---|---|
| Propuestas | 852 | 347 |
| Recuperan una referencia nueva | 339 (precisión **0,40**) | 156 (precisión **0,45**) |
| Referencias perdidas por desplazamiento | 0 | 0 |
| Recall si se aceptaran todas | 0,683 (P 0,799, F1 0,737) | 0,741 (P 0,806, F1 0,772) |

**Recall por instrumento** (Basic Pitch / propio / híbrido):

| | Sintético | GM |
|---|---|---|
| Bajo | 0,95 / 0,88 / 0,93 | 0,95 / 0,87 / 0,89 |
| Guitarra | 0,63 / 0,51 / 0,51 | 0,71 / 0,68 / 0,62 |
| Piano | 0,64 / 0,66 / **0,55** | 0,84 / 0,80 / **0,75** |
| Voz | 0,55 / 0,49 / **0,43** | 0,54 / 0,55 / **0,37** |
| Otros | 0,55 / 0,70 / 0,69 | 0,66 / 0,71 / 0,65 |

**Recall por registro** (Basic Pitch / propio / híbrido):

| | Sintético | GM |
|---|---|---|
| Grave (< Do3) | 0,93 / 0,87 / **0,94** | 0,95 / 0,92 / 0,94 |
| Medio | 0,70 / 0,65 / 0,61 | 0,75 / 0,71 / 0,63 |
| Agudo (≥ Do5) | 0,59 / 0,62 / 0,57 | 0,72 / 0,70 / 0,68 |

## 4. Piloto, por separado (236 clips; verdad «principal»)

| Sistema | Micro F1 | Precisión | Recall | Macro F1 |
|---|---|---|---|---|
| Basic Pitch | 0,426 | 0,299 | **0,739** | 0,485 |
| Propio | 0,540 | 0,505 | 0,582 | 0,585 |
| Híbrido | **0,625** | **0,631** | 0,619 | **0,650** |

- **Empeora clips:** el híbrido empeora el F1 frente al propio en **54 de 236 clips** y frente a Basic Pitch en 50.
- **Propuestas:** 613, de las que 118 recuperan una referencia (precisión **0,19**), con 0 desplazamientos.
- **Verdad «principal+octavas»:** la misma tendencia (F1 0,428 / 0,535 / 0,614).

**Por escenario** (recall Basic Pitch / propio / híbrido · F1 del híbrido):

| Escenario | Recall | F1 híbrido | Clips |
|---|---|---|---|
| Acordes de 5–6 notas | 0,66 / 0,52 / 0,61 | 0,67 | 17 (el grupo de 5 notas tiene un solo clip: no es concluyente) |
| Capas de octava (principal+octavas) | 0,49 / 0,40 / 0,42 | 0,56 | 44 |
| Unison | 0,64 / 0,55 / 0,54 | 0,62 | 44 |
| Intervalo amplio simultáneo | 0,62 / 0,35 / 0,40 | 0,50 | 44 |
| Intervalo amplio sucesivo | 0,82 / 0,62 / 0,61 | 0,57 | 22 |
| Ataques lentos medidos | 0,68 / 0,64 / 0,63 | 0,63 | 24 |
| Guitarras | 0,91 / 0,71 / 0,75 | 0,75 | 16 |
| Voces | 0,31 / 0,23 / 0,30 | 0,45 | 12 |

**Por familia** (recall Basic Pitch / propio / híbrido):

| Familia | Recall |
|---|---|
| Pad | 0,64 / 0,46 / 0,48 |
| Bass (Vital) | 0,81 / 0,64 / 0,74 |
| Lead | 0,91 / 0,82 / 0,79 |
| Voz | 0,31 / 0,23 / 0,30 |

## 5. Rendimiento

**Montaje:** 2 canciones de la prueba, 3 repeticiones por sistema con el orden barajado y un proceso nuevo en cada
medición, solo CPU.

| Canción | Sistema | Tubería (mediana) | Rango | Por minuto de audio | RAM pico |
|---|---|---|---|---|---|
| sint/cancion_300 (1,57 min, 5 stems) | Basic Pitch | 8,3 s | 7,9–8,5 | 5,3 s | 365 MB |
| | Propio (incluye Basic Pitch) | 9,9 s | 9,8–10,5 | 6,3 s | 555 MB |
| | Híbrido | 22,3 s | 22,0–22,5 | 14,2 s | 653 MB |
| gm/cancion_00 (0,81 min, 3 stems) | Basic Pitch | 2,5 s | 2,5–2,6 | 3,1 s | 343 MB |
| | Propio | 3,2 s | 2,9–3,2 | 3,9 s | 511 MB |
| | Híbrido | 6,7 s | 6,5–6,9 | 8,3 s | 557 MB |

- **El validador y la decisión son baratos:** 0,4 s en total, incluida la carga del modelo.
- **El coste del híbrido viene de que ejecuta Basic Pitch dos veces:** una en `combinador.lecturas` y otra dentro de
  `transcriptor.entradas`. Por eso tarda unas 2,2 veces lo que el propio. Reutilizar esa inferencia lo reduciría, pero no
  se ha implementado.
- **Memoria:** medida con `ru_maxrss` en Linux.
- **VRAM:** no disponible, porque este entorno no tiene GPU.
- **Sin medir:** Windows y la RTX 5070.

## 6. Conclusión respecto al objetivo

**Objetivo de la fase:** «mejorar el recall del transcriptor propio sin perder su ventaja en falsos positivos».

**No se cumple.** El híbrido es el mejor sistema en F1 y en precisión:
- reduce las notas falsas a menos de un tercio de las del propio;
- divide por 2 los errores de octava y por más de 15 los duplicados;
- no empeora a Basic Pitch en ninguna canción de la prueba.

Pero su recall en las aceptadas **baja** respecto al propio (0,671 → 0,644 y 0,741 → 0,694) y queda aún más por debajo de
Basic Pitch. Sobre todo:
- **voz:** 0,49 → 0,43 y 0,55 → 0,37;
- **piano:** 0,66 → 0,55 y 0,80 → 0,75;
- **registro medio.**

Además destruye más notas correctas de Basic Pitch de las que recupera. Las propuestas recuperan recall sin desplazar
nada, pero no basta: con todas aceptadas el recall llega a 0,683 y 0,741, todavía por debajo de Basic Pitch.

En el piloto (timbres de Vital no vistos), el híbrido sí mejora el recall del propio (0,58 → 0,62), pero empeora el F1 en
54 de 236 clips, y sus propuestas aciertan solo 1 de cada 5.

**Recomendación: no integrar el híbrido H316. Sigue siendo experimental.**

**Qué haría a continuación (no hecho, porque requiere autorización):**
1. **Elegir el umbral con un criterio de recall fijado de antemano**, por ejemplo «máximo F1 con recall ≥ el del propio en
   validación», usando solo la validación interna. Habría que congelarlo de nuevo y evaluarlo en un conjunto bloqueado
   **nuevo**: este ya se ha visto y no puede usarse para elegir umbrales.
2. **Evitar la doble inferencia de Basic Pitch** antes de medir de nuevo el rendimiento.
3. **El entrenamiento completo del transcriptor** sigue pendiente de Neon Static y de las 8 canciones de FL.
