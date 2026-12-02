"""
autocorreccion.py - AI Self-Correction Engine: escucha su propio MIDI y corrige lo que no se parece.

    audio original (referencia inalterable, un stem por instrumento)
        -> transcripción (las notas de la app)
        -> reproducción: cada nota tocada con las muestras recortadas de ESE MISMO stem (el mismo sonido, no un
           piano genérico: así la comparación es justa)
        -> comparación local alrededor de cada nota: STFT multirresolución (512 y 2048 puntos, magnitud comprimida),
           que mide a la vez timing (ventana corta), contenido espectral (ventana larga) e intensidad
        -> corrección: para cada nota prueba mover el INICIO, cambiar el FINAL y ajustar la VELOCITY, y se queda
           con lo que reduce el error
        -> repite (vueltas) mientras mejore, y registra las medidas de cada vuelta.

Para qué objetivo: FIDELIDAD SONORA («Sonido idéntico»). Medido:
  - 24 instrumentos con partitura (stems limpios): diferencia espectral STFT 2,384 -> 1,857 (mejor en 24 de 24).
  - 3 canciones reales del usuario: STFT 7,15 -> 5,70, 6,66 -> 6,01, 6,37 -> 4,99.
  - Pero la FIDELIDAD DE NOTAS empeora: para sonar igual alarga las notas hasta cubrir el release y la reverb del
    preset (en el piano roll de FL son cortas) y mueve inicios: nota+final 0,243 -> 0,091 en uyyn; piano -0,094.
  Por eso solo se usa con «Sonido idéntico» y su resultado va a «Tu edición» (la versión corregida no se toca).

Qué NO hace: añadir ni quitar notas. Medido con partituras: decidir qué notas existen comparando audio empeora la
fidelidad de notas (piano 0,917 -> 0,821 en stems limpios); eso lo deciden los modelos entrenados. Aquí se corrige
lo continuo de las notas que ya existen, que es donde el audio tiene información precisa.

  python autocorreccion.py carpeta_salida
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SR = 22050
CONTEXTO = 1.0          # s de audio antes de la ventana que se tocan para incluir colas de notas anteriores
INICIOS = (-0.04, -0.025, -0.012, 0.012, 0.025, 0.04)     # s
FINALES = (0.6, 0.8, 1.25, 1.6)                           # x duración
VELOCIDADES = (0.75, 1.3)                                  # x velocity
MEJORA_MIN = 0.002      # una corrección se acepta si baja el error local al menos un 0,2 %


_TORCH = None


def _torch():
    """torch con CUDA si está disponible (y DESMEZCLA_GPU no es "0"); si no, None (se usa librosa)."""
    global _TORCH
    if _TORCH is None:
        _TORCH = False
        import os
        if os.environ.get("DESMEZCLA_GPU", "1") != "0":
            try:
                import torch
                if torch.cuda.is_available():
                    _TORCH = (torch, torch.device("cuda"))
            except Exception:  # noqa: BLE001
                pass
    return _TORCH or None


def _espectros_torch(y: np.ndarray, torch, disp):
    """Igual que _espectros (ventana Hann, centrado con relleno de ceros como librosa) pero en la GPU.
    Medido con torch en CPU frente a librosa: diferencias de 1e-6 a 1e-5 (float32) y la misma pérdida."""
    out = []
    x = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32)).to(disp)
    for nfft, hop in ((512, 128), (2048, 512)):
        xx = x if len(x) >= nfft else torch.nn.functional.pad(x, (0, nfft - len(x)))
        X = torch.stft(xx, n_fft=nfft, hop_length=hop, window=torch.hann_window(nfft, device=disp), center=True,
                       pad_mode="constant", return_complex=True)
        out.append((X.abs() ** 0.3).cpu().numpy())
    return out


def _espectros(y: np.ndarray):
    g = _torch()
    if g is not None:
        return _espectros_torch(y, *g)
    import librosa
    out = []
    for nfft, hop in ((512, 128), (2048, 512)):
        if len(y) < nfft:
            y = np.pad(y, (0, nfft - len(y)))
        out.append(np.abs(librosa.stft(y, n_fft=nfft, hop_length=hop, center=True)) ** 0.3)
    return out


def perdida(ref_specs, y: np.ndarray) -> float:
    """STFT multirresolución: media de |X_ref - X|^1 sobre magnitudes comprimidas (^0,3), en dos resoluciones."""
    tot = 0.0
    for R, Y in zip(ref_specs, _espectros(y)):
        n = min(R.shape[1], Y.shape[1])
        tot += float(np.mean(np.abs(R[:, :n] - Y[:, :n])))
    return tot / len(ref_specs)


class Motor:
    def __init__(self, referencia: np.ndarray, muestrario, notas: list[list], ganancia: float | None = None):
        import escucha
        self.tocar = escucha.tocar
        self.ref = referencia.astype(np.float32)
        self.mu = muestrario
        self.notas = [list(n[:4]) for n in notas]
        self.ganancia = 1.0
        self.ganancia = ganancia if ganancia is not None else self._ganancia()
        self.historial = []

    def _render(self, notas, a: float, b: float) -> np.ndarray:
        """Audio de las notas en [a, b) (con CONTEXTO antes para las colas), ya con la ganancia global."""
        a0 = max(0.0, a - CONTEXTO)
        largo = int((b - a0) * SR)
        sel = [[n[0] - a0, n[1] - a0, n[2], n[3]] for n in notas if n[0] < b and n[1] + 0.35 > a0 and n[0] >= a0]
        y = self.tocar(self.mu, sel, largo) * self.ganancia
        return y[int((a - a0) * SR):]

    def _ganancia(self) -> float:
        fin = min(len(self.ref) / SR, max((n[1] for n in self.notas), default=1) + 1)
        y = self._render(self.notas, 0.0, fin)
        r = self.ref[:len(y)]
        return float(np.sqrt(np.mean(r ** 2) / (np.mean(y ** 2) + 1e-12))) if len(y) else 1.0

    def _ventana(self, n):
        return max(0.0, n[0] - 0.12), min(len(self.ref) / SR, n[1] + 0.35)

    def _error(self, notas, a, b, ref_specs):
        return perdida(ref_specs, self._render(notas, a, b))

    def global_(self) -> dict:
        import comparar
        fin = min(len(self.ref) / SR, max((n[1] for n in self.notas), default=1) + 1)
        y = self._render(self.notas, 0.0, fin)
        r = self.ref[:len(y)]
        try:
            c = comparar.comparar(r, y)
            return {k: round(float(c[k]), 4) for k in ("mel", "mrstft", "croma", "alturas", "ataques", "dinamica")}
        except ValueError:
            return {}

    def vuelta(self, inicio=True, final=True, velocity=True) -> dict:
        cambios = {"inicio": 0, "final": 0, "velocity": 0}
        orden = sorted(range(len(self.notas)), key=lambda i: self.notas[i][0])
        for i in orden:
            n = self.notas[i]
            a, b = self._ventana(n)
            if b - a < 0.05:
                continue
            ref_specs = _espectros(self.ref[int(a * SR):int(b * SR)])
            base = self._error(self.notas, a, b, ref_specs)
            for tipo, activo in (("inicio", inicio), ("final", final), ("velocity", velocity)):
                if not activo:
                    continue
                mejor, mejor_n = base, None
                for cand in self._candidatos(i, tipo):
                    prueba = list(self.notas)
                    prueba[i] = cand
                    e = self._error(prueba, a, b, ref_specs)
                    if e < mejor * (1 - MEJORA_MIN):
                        mejor, mejor_n = e, cand
                if mejor_n is not None:
                    self.notas[i] = n = mejor_n
                    base = mejor
                    cambios[tipo] += 1
        return cambios

    def _candidatos(self, i, tipo):
        s, e, p, v = self.notas[i]
        dur = e - s
        if tipo == "inicio":
            ant = max((m[1] for m in self.notas if m[2] == p and m[0] < s - 1e-3), default=-1)
            for d in INICIOS:
                ns = s + d
                if ns > ant and ns < e - 0.03 and ns >= 0:
                    yield [round(ns, 4), e, p, v]
        elif tipo == "final":
            sig = min((m[0] for m in self.notas if m[2] == p and m[0] > s + 1e-3), default=1e9)
            for f in FINALES:
                ne = min(s + dur * f, sig - 0.005)
                if ne > s + 0.03 and abs(ne - e) > 0.005:
                    yield [s, round(ne, 4), p, v]
        else:
            for f in VELOCIDADES:
                nv = int(np.clip(round(v * f), 1, 127))
                if nv != v:
                    yield [s, e, p, nv]

    def corregir(self, vueltas: int = 2, **qué) -> list[list]:
        self.historial.append({"vuelta": 0, **self.global_()})
        for k in range(1, vueltas + 1):
            c = self.vuelta(**qué)
            self.historial.append({"vuelta": k, "cambios": c, **self.global_()})
            if sum(c.values()) == 0:
                break
        return self.notas


def corregir_pistas(salida: Path, pistas: list, vueltas: int = 2, **qué) -> tuple[list, dict]:
    """Aplica el motor a cada pista melódica con su stem y sus muestras. Devuelve (pistas nuevas, informe)."""
    import copy
    import escucha
    salida = Path(salida)
    pistas = copy.deepcopy(pistas)
    _, por_pista = escucha.muestrarios(salida, pistas)
    informe = {}
    for i, p in enumerate(pistas):
        if p["bateria"] or not p["notas"] or i not in por_pista or por_pista[i].vacio():
            continue
        ruta = salida / "stems" / f"{p.get('fuente') or p['stem']}.wav"
        if not ruta.exists():
            continue
        m = Motor(escucha.cargar(ruta), por_pista[i], p["notas"])
        p["notas"] = [list(n) for n in m.corregir(vueltas, **qué)]
        for campo in ("origen", "confianza"):          # el orden de las notas puede cambiar: fuera los datos por nota
            p.pop(campo, None)
        informe[p["nombre"]] = m.historial
    return pistas, informe


def corregir_salida(salida: Path, archivo: str = "correccion.json", vueltas: int = 2, guardar: bool = True,
                    **qué) -> dict:
    """Corrige las pistas de `archivo` y, con guardar, lo reescribe (y su MIDI). Devuelve el informe por pista."""
    import escucha
    salida = Path(salida)
    datos = json.loads((salida / archivo).read_text())
    datos["pistas"], informe = corregir_pistas(salida, datos["pistas"], vueltas, **qué)
    if guardar:
        datos.setdefault("autocorreccion", {})["informe"] = informe
        (salida / archivo).write_text(json.dumps(datos, ensure_ascii=False))
        (salida / "autocorreccion.json").write_text(json.dumps({"archivo": archivo, "que": qué, "informe": informe},
                                                                ensure_ascii=False))
        if datos.get("midi"):
            escucha.reescribir_midi(Path(datos["midi"]), datos["pistas"])
    return informe


# =============================================================================== Motor 2.0
"""
AI Autocorrection Engine 2.0 (sobre el motor 1.0, que se conserva tal cual):

1. Antes de tocar ninguna nota ajusta el SONIDO DEL REPRODUCTOR a cada pista: ataque y release (en el 1.0 eran fijos,
   0,18 s para todo; con un preset de cola larga el motor «compensaba» alargando las notas y las alejaba de las
   notas escritas). Es lo único que se ajusta por pista y no cambia el MIDI.
2. Optimizador por nota con búsqueda controlada: inicio, final y velocity; cada propuesta se mide en la ventana de la
   nota Y en la de cada vecina que se solapa: se rechaza si alguna vecina empeora (no se mejora una nota a costa de
   otra).
3. Dos objetivos independientes:
     «notas»  : nunca cambia alturas ni inicios; solo el final, y solo en los instrumentos y con la evidencia mínima
                que las pruebas con partitura avalan (perfil por instrumento).
     «sonido» : inicio, final y velocity, con su propio perfil por instrumento.
4. Registro de cada decisión: valor original, propuesto, diferencia, pérdida antes/después, confianza y motivo.
5. Perfiles por instrumento (piano, guitarra, bajo, sintes, percusión) en PERFILES: márgenes, umbrales y qué se
   permite; los valores de «notas» se fijan con las pruebas (ver README).
No añade ni quita notas. Modular: el criterio de aceptación (aceptar()) es el punto donde podrá entrar un modelo
aprendido.
"""

# «notas»: ninguna modificación está permitida porque NINGUNA ha demostrado mejorar la precisión de notas en la
# validación (24 instrumentos con partitura, umbral de evidencia 3 % y vecinas protegidas): bajo nota+final
# 0,582 -> 0,563 (3 mejor, 3 peor; una cae 0,862 -> 0,763), guitarra 0,127 -> 0,130 (1 cambio), piano sin cambios.
# El +0,17 de la guitarra en el motor 1.0 venía del release fijo del reproductor, no de una corrección real.
# Con «notas» el motor analiza y registra las propuestas (y por qué se rechazan) pero no cambia el MIDI.
NOTAS_PERMITIDO = {}   # p. ej. {"bajo": {"final": (0.7, 0.85)}} cuando un modelo o más datos lo avalen
PERFILES = {
    # ataque (s) y release (s) candidatos del reproductor, y lo que cada objetivo puede tocar
    "piano":    {"ataques": (0.0, 0.005), "releases": (0.1, 0.25, 0.5, 1.0),
                 "notas": {"final": False}, "sonido": {"inicio": (-0.025, -0.012, 0.012, 0.025), "final": (0.7, 0.85, 1.2, 1.4), "velocity": (0.8, 1.25)}},
    "guitarra": {"ataques": (0.0, 0.005, 0.02), "releases": (0.05, 0.15, 0.3, 0.6),
                 "notas": {"final": (0.5, 0.7, 0.85)}, "sonido": {"inicio": (-0.025, -0.012, 0.012, 0.025), "final": (0.6, 0.8, 1.25, 1.6), "velocity": (0.75, 1.3)}},
    "bajo":     {"ataques": (0.0, 0.005), "releases": (0.03, 0.08, 0.18, 0.4),
                 "notas": {"final": (0.7, 0.85)}, "sonido": {"inicio": (-0.02, -0.01, 0.01, 0.02), "final": (0.7, 0.85, 1.2, 1.4), "velocity": (0.8, 1.25)}},
    "sinte":    {"ataques": (0.0, 0.01, 0.04), "releases": (0.05, 0.18, 0.4, 0.8),
                 "notas": {"final": (0.5, 0.7, 0.85)}, "sonido": {"inicio": (-0.04, -0.02, 0.02, 0.04), "final": (0.6, 0.8, 1.25, 1.6), "velocity": (0.75, 1.3)}},
    "percusion": {"ataques": (0.0,), "releases": (0.05, 0.18),
                  "notas": {}, "sonido": {"velocity": (0.75, 1.3)}},
}
EVIDENCIA = {"notas": 0.03, "sonido": 0.004}     # mejora relativa mínima de la pérdida local para aceptar
COLA_MAX = 0.5          # s de cola que se miran tras cada nota (el release ajustado puede llegar a 1 s)
MAX_VECINAS = 4         # vecinas que se comprueban por cambio (las que caen en la zona que cambia)
TOLERANCIA_VECINAS = 0.002                       # una vecina puede empeorar como mucho un 0,2 %


def perfil_de(pista: dict) -> str:
    if pista.get("bateria"):
        return "percusion"
    st = (pista.get("fuente") or pista.get("stem") or "other").split("_")[0]
    return {"piano": "piano", "guitar": "guitarra", "bass": "bajo"}.get(st, "sinte")


def tocar_con(muestrario, notas, largo: int, ataque: float = 0.0, release: float = 0.18) -> np.ndarray:
    """Como escucha.tocar (misma especificación) pero con ataque y release ajustables."""
    out = np.zeros(largo, np.float32)
    if muestrario.vacio():
        return out
    rel = int(max(0.3, 2.5 * release) * SR)
    for n in notas:
        m = muestrario.m[muestrario.elegir(int(n[2]))]
        x = m["audio"]
        r = 2 ** ((int(n[2]) - m["raiz"]) / 12 - m["cents"] / 1200)
        dur = int((n[1] - n[0]) * SR)
        k = np.arange(max(1, dur + rel)) * r
        if m["bucle"] and k[-1] >= len(x) - 1:
            a, b = (v * SR / 44100 for v in m["bucle"])
            if b - a > 16:
                k = np.where(k >= b, a + np.mod(k - a, b - a), k)
        k = k[k < len(x) - 1]
        if not k.size:
            continue
        y = np.interp(k, np.arange(len(x)), x).astype(np.float32)
        if ataque > 0:
            na = min(len(y), int(ataque * SR))
            y[:na] *= np.linspace(0, 1, na, dtype=np.float32)
        if len(y) > dur:
            y[dur:] *= 10 ** (-5 * np.arange(len(y) - dur) / SR / max(0.01, release))
        y *= (n[3] / 127) ** 2
        i = int(n[0] * SR)
        j = min(largo, i + len(y))
        if j > i >= 0:
            out[i:j] += y[: j - i]
    return out


CACHE_ONDAS_BYTES = 300e6      # memoria máxima para notas ya sintetizadas (por instrumento)


class Motor2(Motor):
    """3.13: mismas decisiones que en la 3.12 (comprobado: notas, registro e historial idénticos) pero con cachés:
    cada nota se sintetiza una vez (renderizado incremental), los espectros del ORIGINAL por ventana y las pérdidas
    ya calculadas se reutilizan, y las medidas del original para el informe se calculan una sola vez."""

    def __init__(self, referencia, muestrario, notas, perfil: str = "sinte", objetivo: str = "notas"):
        from collections import OrderedDict
        self.ataque, self.release = 0.0, 0.18
        self.perfil, self.objetivo = perfil, objetivo
        self.registro: list[dict] = []
        self._ondas, self._bytes = OrderedDict(), 0     # nota ya sintetizada (sin colocar) -> audio
        self._refspec: dict = {}                        # ventana -> espectros del ORIGINAL (no cambia)
        self._memo: dict = {}                           # (ventana, reproductor, notas que suenan) -> pérdida
        self._cmp: dict = {}                            # medidas del original para comparar.comparar
        self.tiempos = {"ajuste_reproductor": 0.0, "vueltas": 0.0, "medida_global": 0.0}
        super().__init__(referencia, muestrario, notas)

    # --- renderizado incremental: cada nota se sintetiza una vez y luego solo se coloca y se suma
    def _onda(self, p: int, dur: int, v: int):
        clave = (p, dur, v, self.ataque, self.release)
        y = self._ondas.get(clave)
        if y is not None:
            self._ondas.move_to_end(clave)
            return y
        # (dur + 0.5) / SR: al volver a muestras, int() da exactamente `dur` (con dur / SR el redondeo perdía 1 muestra)
        y = tocar_con(self.mu, [[0.0, (dur + 0.5) / SR, p, v]], dur + int(max(0.3, 2.5 * self.release) * SR) + 1,
                      self.ataque, self.release)
        y = np.trim_zeros(y, "b")
        self._ondas[clave] = y
        self._bytes += y.nbytes
        while self._bytes > CACHE_ONDAS_BYTES and self._ondas:
            _, z = self._ondas.popitem(last=False)
            self._bytes -= z.nbytes
        return y

    def _sel(self, notas, a, b):
        a0 = max(0.0, a - CONTEXTO)
        return a0, [n for n in notas if n[0] < b and n[1] + 3 * self.release + 0.2 > a0 and n[0] >= a0]

    def _mezclar(self, a0, sel, a, b):
        largo = int((b - a0) * SR)
        out = np.zeros(largo, np.float32)
        if not self.mu.vacio():
            for n in sel:
                y = self._onda(int(n[2]), int(((n[1] - a0) - (n[0] - a0)) * SR), int(n[3]))
                i = int((n[0] - a0) * SR)
                j = min(largo, i + len(y))
                if j > i >= 0:
                    out[i:j] += y[: j - i]
        return (out * self.ganancia)[int((a - a0) * SR):]

    def _render(self, notas, a, b):
        a0, sel = self._sel(notas, a, b)
        return self._mezclar(a0, sel, a, b)

    def _ref_specs(self, a, b):
        clave = (int(a * SR), int(b * SR))
        r = self._refspec.get(clave)
        if r is None:
            r = self._refspec[clave] = _espectros(self.ref[clave[0]:clave[1]])
            if len(self._refspec) > 20000:
                self._refspec.clear()
        return r

    def _error(self, notas, a, b, ref_specs):
        a0, sel = self._sel(notas, a, b)
        clave = (int(a * SR), int(b * SR), self.ataque, self.release, self.ganancia, tuple(tuple(n[:4]) for n in sel))
        e = self._memo.get(clave)
        if e is None:
            e = self._memo[clave] = perdida(ref_specs, self._mezclar(a0, sel, a, b))
            if len(self._memo) > 200000:
                self._memo.clear()
        return e

    def global_(self) -> dict:
        import time
        import comparar
        t0 = time.time()
        fin = min(len(self.ref) / SR, max((n[1] for n in self.notas), default=1) + 1)
        y = self._render(self.notas, 0.0, fin)
        r = self.ref[:len(y)]
        try:
            c = comparar.comparar(r, y, cache=self._cmp)
            out = {k: round(float(c[k]), 4) for k in ("mel", "mrstft", "croma", "alturas", "ataques", "dinamica")}
        except ValueError:
            out = {}
        self.tiempos["medida_global"] += time.time() - t0
        return out

    def ajustar_sonido(self, max_s: float = 40.0) -> dict:
        """Ataque y release del reproductor para esta pista (por pérdida STFT en los primeros max_s segundos)."""
        P = PERFILES[self.perfil]
        fin = min(len(self.ref) / SR, max((n[1] for n in self.notas), default=1) + 1, max_s)
        ref_specs = _espectros(self.ref[:int(fin * SR)])
        mejor = None
        for at in P["ataques"]:
            for rl in P["releases"]:
                self.ataque, self.release = at, rl
                self.ganancia = 1.0
                self.ganancia = self._ganancia()
                e = perdida(ref_specs, self._render(self.notas, 0.0, fin))
                if mejor is None or e < mejor[0]:
                    mejor = (e, at, rl, self.ganancia)
        _, self.ataque, self.release, self.ganancia = mejor
        return {"ataque": self.ataque, "release": self.release}

    def _ventana_de(self, n):
        return max(0.0, n[0] - 0.12), min(len(self.ref) / SR, n[1] + 0.12 + min(COLA_MAX, 2 * self.release))

    def _vecinas(self, i, a, b):
        """Vecinas cuya ventana toca la zona [a, b) que cambia, de la más cercana a la más lejana."""
        c = self.notas[i][0]
        js = [j for j, m in enumerate(self.notas) if j != i and m[0] < b and self._ventana_de(m)[1] > a]
        return sorted(js, key=lambda j: abs(self.notas[j][0] - c))[:MAX_VECINAS]

    def aceptar(self, mejora_rel: float, vecinas_ok: bool) -> tuple[bool, float, str]:
        """Criterio de aceptación (aquí entrará un modelo aprendido). Devuelve (acepta, confianza, motivo)."""
        umbral = EVIDENCIA[self.objetivo]
        conf = float(np.clip(mejora_rel / (4 * umbral), 0, 1))
        if not vecinas_ok:
            return False, conf, "empeora una nota vecina"
        if mejora_rel < umbral:
            return False, conf, f"evidencia insuficiente (mejora {mejora_rel:.1%} < {umbral:.1%})"
        return True, conf, f"mejora la pérdida local un {mejora_rel:.1%} sin empeorar vecinas"

    def vuelta(self, **_):
        permitido = PERFILES[self.perfil][self.objetivo]
        aplicable = NOTAS_PERMITIDO.get(self.perfil, {}) if self.objetivo == "notas" else permitido
        cambios = {"inicio": 0, "final": 0, "velocity": 0}
        for i in sorted(range(len(self.notas)), key=lambda i: self.notas[i][0]):
            for tipo in ("final", "inicio", "velocity"):
                if not permitido.get(tipo):
                    continue
                n = self.notas[i]
                a, b = self._ventana_de(n)
                if b - a < 0.05:
                    continue
                ref_specs = self._ref_specs(a, b)
                base = self._error(self.notas, a, b, ref_specs)
                mejor = None
                for cand in self._candidatos2(i, tipo, permitido[tipo]):
                    prueba = list(self.notas)
                    prueba[i] = cand
                    e = self._error(prueba, a, b, ref_specs)
                    if mejor is None or e < mejor[0]:
                        mejor = (e, cand)
                if mejor is None:
                    continue
                e, cand = mejor
                mejora = (base - e) / max(base, 1e-9)
                vecinas_ok = True
                if mejora > 0:
                    prueba = list(self.notas)
                    prueba[i] = cand
                    za = min(n[0], cand[0]) - 0.05
                    zb = max(n[1], cand[1]) + min(COLA_MAX, 2 * self.release)
                    for j in self._vecinas(i, za, zb):
                        va, vb = self._ventana_de(self.notas[j])
                        rs = self._ref_specs(va, vb)
                        if self._error(prueba, va, vb, rs) > self._error(self.notas, va, vb, rs) * (1 + TOLERANCIA_VECINAS):
                            vecinas_ok = False
                            break
                ok, conf, motivo = self.aceptar(mejora, vecinas_ok) if mejora > 0 else (False, 0.0, "ninguna propuesta mejora")
                if ok and not aplicable.get(tipo):
                    ok, motivo = False, motivo + " · no se aplica: con «notas exactas» las pruebas no avalan este cambio"
                k = {"final": 1, "inicio": 0, "velocity": 3}[tipo]
                self.registro.append({"nota": i, "altura": int(n[2]), "t": round(n[0], 3), "parametro": tipo,
                                      "original": n[k], "propuesto": cand[k], "diferencia": round(cand[k] - n[k], 4),
                                      "perdida_antes": round(base, 5), "perdida_despues": round(e, 5),
                                      "confianza": round(conf, 3), "aceptada": ok, "motivo": motivo})
                if ok:
                    self.notas[i] = cand
                    cambios[tipo] += 1
        return cambios

    def _candidatos2(self, i, tipo, valores):
        s, e, p, v = self.notas[i]
        dur = e - s
        if tipo == "inicio":
            ant = max((m[1] for m in self.notas if m[2] == p and m[0] < s - 1e-3), default=-1)
            for d in valores:
                ns = s + d
                if ant < ns < e - 0.03 and ns >= 0:
                    yield [round(ns, 4), e, p, v]
        elif tipo == "final":
            sig = min((m[0] for m in self.notas if m[2] == p and m[0] > s + 1e-3), default=1e9)
            for f in valores:
                ne = min(s + dur * f, sig - 0.005)
                if ne > s + 0.03 and abs(ne - e) > 0.005:
                    yield [s, round(ne, 4), p, v]
        else:
            for f in valores:
                nv = int(np.clip(round(v * f), 1, 127))
                if nv != v:
                    yield [s, e, p, nv]

    def corregir(self, vueltas: int = 2, **_):
        import time
        t0 = time.time()
        self.sonido = self.ajustar_sonido()
        self.tiempos["ajuste_reproductor"] = time.time() - t0
        t0 = time.time()
        r = super().corregir(vueltas)
        self.tiempos["vueltas"] = time.time() - t0 - self.tiempos["medida_global"]
        self.tiempos = {k: round(v, 2) for k, v in self.tiempos.items()}
        return r


def _una_pista(salida: Path, pistas: list, i: int, objetivo: str, vueltas: int):
    """Motor 2.0 sobre la pista i. Devuelve (notas | None, informe) o None si no se puede procesar."""
    import time
    import escucha
    p = pistas[i]
    perfil = perfil_de(p)
    if p["bateria"] or not p["notas"]:
        return None
    if not PERFILES[perfil][objetivo]:
        return None, {"perfil": perfil, "omitida": f"con «{objetivo}» no se analiza {perfil}"}
    ruta = Path(salida) / "stems" / f"{p.get('fuente') or p['stem']}.wav"
    if not ruta.exists():
        return None
    t0 = time.time()
    _, por_pista = escucha.muestrarios(Path(salida), pistas)
    if i not in por_pista or por_pista[i].vacio():
        return None
    ref = escucha.cargar(ruta)
    t_carga = time.time() - t0
    m = Motor2(ref, por_pista[i], p["notas"], perfil, objetivo)
    notas = [list(n) for n in m.corregir(vueltas)]
    return notas, {"perfil": perfil, "sonido": m.sonido, "historial": m.historial, "registro": m.registro,
                   "segundos": round(time.time() - t0, 1), "tiempos": {"carga": round(t_carga, 2), **m.tiempos}}


PARALELO_MAX = None      # procesos a la vez (None = núcleos - 1); DESMEZCLA_PARALELO=0 lo desactiva


def corregir_pistas_v2(salida: Path, pistas: list, objetivo: str = "notas", vueltas: int = 2,
                       paralelo: bool | None = None) -> tuple[list, dict]:
    """Motor 2.0 sobre cada pista con su stem y sus muestras. Las pistas son independientes: con varias, cada una
    va en un proceso propio (`python autocorreccion.py --pista`, que solo carga el motor, no la app). Si algo falla
    en paralelo, se repite en secuencia. Devuelve (pistas nuevas, informe con registro y tiempos por etapa)."""
    import copy
    import json as _json
    import os
    import subprocess
    import tempfile
    import time
    salida = Path(salida)
    pistas = copy.deepcopy(pistas)
    t0 = time.time()
    candidatas = [i for i, p in enumerate(pistas) if not p["bateria"] and p["notas"]]
    if paralelo is None:
        paralelo = os.environ.get("DESMEZCLA_PARALELO", "1") != "0"
    nucleos = PARALELO_MAX or max(1, (os.cpu_count() or 2) - 1)
    usar_paralelo = bool(paralelo and len(candidatas) > 1 and nucleos > 1)
    resultados: dict = {}
    if usar_paralelo:
        try:
            with tempfile.TemporaryDirectory() as tmp:
                entrada = Path(tmp) / "pistas.json"
                entrada.write_text(_json.dumps(pistas))
                pendientes, activos = list(candidatas), {}
                while pendientes or activos:
                    while pendientes and len(activos) < nucleos:
                        i = pendientes.pop(0)
                        out = Path(tmp) / f"r{i}.json"
                        cmd = [sys.executable, str(Path(__file__).resolve()), "--pista", str(i), "--objetivo", objetivo,
                               "--vueltas", str(vueltas), "--salida", str(salida), "--entrada", str(entrada),
                               "--resultado", str(out)]
                        activos[i] = (subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE), out)
                    for i, (pr, out) in list(activos.items()):
                        if pr.poll() is not None:
                            err = pr.stderr.read().decode(errors="replace") if pr.stderr else ""
                            if pr.returncode != 0:
                                raise RuntimeError(f"pista {i}: {err[-500:]}")
                            resultados[i] = _json.loads(out.read_text())
                            del activos[i]
                    time.sleep(0.05)
        except Exception as e:  # noqa: BLE001 - en paralelo no salió: se hace en secuencia
            print("Autocorrección en paralelo no disponible, se hace en secuencia:", e)
            usar_paralelo, resultados = False, {}
    for i in candidatas:
        if i not in resultados:
            r = _una_pista(salida, pistas, i, objetivo, vueltas)
            resultados[i] = None if r is None else {"notas": r[0], "info": r[1]}
    informe = {}
    for i in candidatas:
        r = resultados.get(i)
        if not r:
            continue
        if r["notas"] is not None:
            pistas[i]["notas"] = r["notas"]
            for campo in ("origen", "confianza"):
                pistas[i].pop(campo, None)
        informe[pistas[i]["nombre"]] = r["info"]
    informe["_total"] = {"segundos": round(time.time() - t0, 1), "paralelo": usar_paralelo}
    return pistas, informe


# ------------------------------------------------------------------------------ relevancia por instrumento (adaptativo)
"""
Qué parámetros importan en cada instrumento, aprendido de las decisiones del motor (aceptadas y rechazadas).
Se acumula en un archivo de estadísticas (por perfil, objetivo y parámetro: propuestas, aceptadas, mejora media de las
aceptadas). Es INFORMACIÓN: no cambia el motor ni ningún modelo por sí sola. Para usarla (p. ej. dejar de probar un
parámetro que casi nunca se acepta y ganar velocidad) hay que validarla antes con partituras (ver validar_poda en la
documentación); mientras no se haga, PODA_VALIDADA está vacío y el motor prueba todo.
"""
PODA_VALIDADA: dict = {}      # p. ej. {("piano", "sonido"): {"velocity"}} cuando una validación lo avale


def estadisticas(informe: dict, objetivo: str) -> dict:
    """{perfil: {parametro: {propuestas, aceptadas, mejora_media}}} a partir del informe de corregir_pistas_v2."""
    out: dict = {}
    for nombre, inf in informe.items():
        if nombre.startswith("_") or not isinstance(inf, dict):
            continue
        for r in inf.get("registro", []):
            d = out.setdefault(inf.get("perfil", "?"), {}).setdefault(r["parametro"], {"propuestas": 0, "aceptadas": 0, "mejora": 0.0})
            d["propuestas"] += 1
            if r["aceptada"]:
                d["aceptadas"] += 1
                d["mejora"] += (r["perdida_antes"] - r["perdida_despues"]) / max(1e-9, r["perdida_antes"])
    for perfil in out.values():
        for d in perfil.values():
            d["mejora_media"] = round(d.pop("mejora") / max(1, d["aceptadas"]), 4)
            d["tasa"] = round(d["aceptadas"] / max(1, d["propuestas"]), 4)
    return {"objetivo": objetivo, "perfiles": out}


def acumular(ruta: Path, est: dict):
    """Suma unas estadísticas al archivo de relevancia (crea el archivo si no existe)."""
    ruta = Path(ruta)
    total = json.loads(ruta.read_text()) if ruta.exists() else {}
    obj = total.setdefault(est["objetivo"], {})
    for perfil, params in est["perfiles"].items():
        for par, d in params.items():
            t = obj.setdefault(perfil, {}).setdefault(par, {"propuestas": 0, "aceptadas": 0, "suma_mejora": 0.0})
            t["propuestas"] += d["propuestas"]
            t["aceptadas"] += d["aceptadas"]
            t["suma_mejora"] += d["mejora_media"] * d["aceptadas"]
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(total, ensure_ascii=False, indent=1))
    return total


if __name__ == "__main__":
    if "--pista" in sys.argv:          # trabajo de un proceso en paralelo (lo lanza corregir_pistas_v2)
        a = sys.argv
        arg = lambda k: a[a.index(k) + 1]
        r = _una_pista(Path(arg("--salida")), json.loads(Path(arg("--entrada")).read_text()), int(arg("--pista")),
                       arg("--objetivo"), int(arg("--vueltas")))
        Path(arg("--resultado")).write_text(json.dumps(None if r is None else {"notas": r[0], "info": r[1]},
                                                       ensure_ascii=False))
        sys.exit(0)
    r = corregir_salida(Path(sys.argv[1]), guardar="--no-guardar" not in sys.argv)
    print(json.dumps(r, indent=1, ensure_ascii=False))
