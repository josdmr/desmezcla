"""AI Synth Designer: análisis de sonidos, sintetizador de referencia, reconstrucción de presets y exportación.

  motor.py      sintetizador de referencia controlado por parámetros (render a WAV)
  analisis.py   análisis del audio (f0, armónicos, envolvente, modulación, estéreo) y categoría
  emparejar.py  Sound Matcher: optimiza parámetros hasta parecerse al sonido original
  texto.py      instrucciones de texto -> parámetros
  vital.py      exportación a preset de Vital (.vital), con su formato oficial
"""
