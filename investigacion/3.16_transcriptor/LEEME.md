# 3.16 · Herramientas experimentales del transcriptor (fuera de producción)

Rama de investigación. Este directorio no lo importa la app.

## Vital sin interfaz, con render de eventos

Se compila desde el código oficial (github.com/mtytel/vital, commit `636ca0e`, GPLv3) con el parche
`vital_render_eventos.diff`, que:

- añade a `src/headless/main.cpp` el modo
  `vital --render-events preset.vital eventos.txt salida.wav <sample_rate> <segundos>`;
- añade `SynthBase::renderEventsToFile`, una copia de `renderAudioToFile` que lee una línea por evento:
  `<segundo> <1=on|0=off> <nota> <velocity 0-127>`;
- detalla el error «Preset file is corrupted» con el mensaje real de la excepción JSON.

### Compilar (Linux, solo CPU)

```bash
git clone --depth 1 https://github.com/mtytel/vital.git vital_git
cd vital_git && git apply ../vital_render_eventos.diff
cd headless/builds/linux
sed -e 's/\$(shell pkg-config --cflags libcurl)/"-DJUCE_USE_CURL=0"/; s/\$(shell pkg-config --libs libcurl)//; s/ -lcurl//; s/"-DJUCE_DSP_USE_SHARED_FFTW=1"/"-DJUCE_DSP_USE_SHARED_FFTW=0"/; s/ -flto//g; /pkg-config --print-errors libcurl/d' Makefile > Makefile.render
make -f Makefile.render CONFIG=Release -j4      # -> build/vital (~7 MB)
```

Dependencias: `g++`, `make`, `freetype2` y `x11` (cabeceras). No hacen falta curl, ALSA, GL ni FFTW.

## FluidSynth

v2.4.0 compilado desde github.com/FluidSynth/fluidsynth, sin audio en vivo y sin libsndfile.
Escribe PCM en crudo (`-T raw`).

## Hallazgos

- **Bloque `sample` obligatorio.** El cargador de Vital exige `settings.sample`
  (`length`, `sample_rate`, `samples` en base64). Los presets que exporta `synth/vital.py`
  (Synth Designer) no lo incluyen. El Vital de código abierto los rechaza con
  `type must be number, but is null`. **Hay que comprobarlo en el Vital comercial antes de corregir producción.**
- **Altura que suena distinta de la nota MIDI.** La nota que suena = nota MIDI + `osc_N_transpose` de cada
  oscilador activo. Ejemplo: el preset «Sub» de vital_sounds tiene sus dos osciladores a −24.
  Las etiquetas deben salir de la configuración del preset, nunca del espectrograma.

## Procedencia de los presets

| Fuente | Contenido | Licencia | Uso |
|---|---|---|---|
| github.com/alanjyu/vital_sounds | 39 presets: bajo, pad, lead, keys, pluck | CC BY-SA 4.0 (atribución, compartir igual) | Sí |
| github.com/atsushieno/open-vital-resources | Solo wavetables | CC0 | Sí, para presets propios |
| github.com/miserlou/vitalpresets | 2 124 presets | Sin licencia | No |
| github.com/jpriebe/qub1t-vital-presets | 195 presets, algunos de packs de terceros | Sin licencia | No |
