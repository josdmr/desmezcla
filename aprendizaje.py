#!/usr/bin/env python3
"""
aprendizaje.py - Centro de aprendizaje: la IA aprende de lo que corriges y de lo que le enseñas.

Dos modelos aprenden de ti, de verdad (se reentrenan con tus ejemplos):

  1. SONIDOS (clasificador de categorías: pad, pluck, reese...)
     Aprende cuando corriges la categoría de un sonido en el Sound Search o cuando le enseñas audios en
     el Centro de aprendizaje ("esto es un pluck"). Se reentrena con el conjunto base (modelos/sonidos_base.joblib)
     + tus ejemplos (con más peso).

  2. NOTAS (modelo del corrector: mantener / borrar / bajar o subir una octava)
     Aprende de tus ediciones en el MIDI Studio: al guardar, compara lo que propuso la IA (correccion.json)
     con lo que dejaste tú. Solo cuenta las zonas que tocaste (±3 s alrededor de tus cambios): ahí, lo que
     dejaste = "mantener", lo que borraste = "borrar", lo que moviste una octava = "bajar"/"subir".
     Se entrena un modelo personal que usa las medidas de la nota + la opinión del modelo base.

Regla de seguridad (igual para los dos): el modelo nuevo solo SUSTITUYE al actual si en datos que no vio
no es peor. Si no, se guarda el intento en el historial y se sigue con el anterior. Siempre se puede volver
al modelo original de fábrica.

Todo vive en la carpeta de proyectos (_aprendizaje/), así las actualizaciones de la app no lo borran.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

import velocidad

BASE = Path(__file__).resolve().parent
BASE_SONIDOS = BASE / "modelos" / "sonidos_base.joblib"   # rasgos, categoría y fuente del conjunto base
PESO_USUARIO = 6.0          # cuánto pesa un ejemplo tuyo frente a uno del conjunto base
AUTO_SONIDOS = 6            # reentreno automático cada N ejemplos de sonido nuevos
AUTO_NOTAS = 150            # ... y cada N notas revisadas nuevas
ZONA = 3.0                  # segundos alrededor de cada cambio que se consideran "revisados"


class Aprendizaje:
    def __init__(self, raiz: Path):
        self.raiz = Path(raiz)
        self.raiz.mkdir(parents=True, exist_ok=True)
        self.cerrojo = threading.Lock()
        self.entrenando = None

    # ------------------------------------------------------------------ almacenamiento
    def _f(self, nombre):
        return self.raiz / nombre

    def ajustes(self) -> dict:
        f = self._f("ajustes.json")
        a = {"auto": True}
        if f.exists():
            try:
                a.update(json.loads(f.read_text()))
            except ValueError:
                pass
        return a

    def poner_ajustes(self, **k):
        a = {**self.ajustes(), **k}
        self._f("ajustes.json").write_text(json.dumps(a))
        return a

    def historial(self) -> list:
        f = self._f("historial.json")
        return json.loads(f.read_text()) if f.exists() else []

    def _anotar(self, tipo: str, **datos):
        h = self.historial()
        h.append({"t": round(time.time()), "tipo": tipo, **datos})
        self._f("historial.json").write_text(json.dumps(h[-400:], ensure_ascii=False))

    def _cargar(self, nombre) -> dict:
        f = self._f(nombre)
        if not f.exists():
            return {}
        z = np.load(f, allow_pickle=False)
        return {k: z[k] for k in z.files}

    def _guardar(self, nombre, **arr):
        tmp = self._f(nombre + ".tmp.npz")
        np.savez(tmp, **arr)
        tmp.replace(self._f(nombre))

    # ------------------------------------------------------------------ 1. sonidos
    def añadir_sonido(self, audio: np.ndarray, sr: int, clase: str, origen: str = "") -> int:
        """Guarda un ejemplo etiquetado por ti. Un audio largo da varias ventanas de 2,5 s (hasta 6)."""
        from synth import inteligencia as I
        if clase not in I.CLASES:
            raise ValueError(f"Categoría desconocida: {clase}")
        a = np.asarray(audio, dtype=np.float32)
        if a.ndim == 1:
            a = np.stack([a, a])
        if sr != I.SR:
            import librosa
            a = np.stack([librosa.resample(x, orig_sr=sr, target_sr=I.SR) for x in a])
        n = int(I.DUR * I.SR)
        trozos = [a[:, i:i + n] for i in range(0, max(1, a.shape[1] - n // 2), n)][:6] or [a]
        F = np.stack([I.rasgos(np.pad(t, ((0, 0), (0, max(0, n - t.shape[1])))), I.SR) for t in trozos])
        with self.cerrojo:
            d = self._cargar("sonidos.npz")
            # el mismo origen corregido otra vez: manda la última etiqueta
            if d and origen:
                quedan = d["origen"] != origen
                d = {k: v[quedan] for k, v in d.items()}
            nuevos = {"X": F, "y": np.array([clase] * len(F)), "origen": np.array([origen or f"ej{time.time()}"] * len(F)),
                      "t": np.full(len(F), time.time())}
            d = {k: np.concatenate([d[k], nuevos[k]]) for k in nuevos} if d else nuevos
            self._guardar("sonidos.npz", **d)
        self._anotar("ejemplo_sonido", clase=clase, origen=Path(origen).name if origen else "", ventanas=len(F))
        self._quizas_auto("sonidos")
        return len(F)

    def entrenar_sonidos(self) -> dict:
        from sklearn.metrics import accuracy_score
        import joblib
        from synth import inteligencia as I
        u = self._cargar("sonidos.npz")
        if not u or len(u["y"]) < 3:
            raise ValueError("Aún no hay ejemplos tuyos de sonidos: corrige categorías o enséñale audios.")
        if not BASE_SONIDOS.exists():
            raise ValueError("Falta el conjunto base de sonidos (modelos/sonidos_base.joblib).")
        import joblib as _jl
        b = _jl.load(BASE_SONIDOS)
        Xb, yb, fb = b["X"], b["y"].astype(str), b["fuente"].astype(str)
        prueba_b = fb == "gm_prueba"                     # SoundFonts que nunca se usan para entrenar
        Xu, yu, ou = u["X"], u["y"].astype(str), u["origen"].astype(str)
        # validación: 1/4 de tus orígenes (sonidos completos, no ventanas sueltas) se apartan para medir
        orig = np.unique(ou)
        rng = np.random.default_rng(len(orig))
        aparte = set(rng.choice(orig, size=max(1, len(orig) // 4), replace=False)) if len(orig) >= 4 else set()
        mu = np.array([o in aparte for o in ou])

        def ajustar(Xa, ya, wa):
            return I.crear_modelo().fit(Xa, ya, **{_paso_pesos(I.crear_modelo()): wa})

        # referencia = lo que sabe ahora (base + tus ejemplos ya aprendidos); candidato = + los nuevos.
        # Los dos se entrenan igual y sin los datos de medida, para compararlos con justicia.
        previo = self._f("sonidos_usuario.joblib")
        t_prev = 0.0
        if previo.exists():
            t_prev = float(joblib.load(previo).get("creado") or 0)
        ya_sabia = u["t"] <= t_prev
        res = {"ejemplos": int(len(yu)), "sonidos": int(len(orig)), "nuevos": int((~ya_sabia).sum())}

        def con(mask):
            Xa = np.vstack([Xb[~prueba_b], Xu[mask]])
            ya = np.concatenate([yb[~prueba_b], yu[mask]])
            wa = np.concatenate([np.ones((~prueba_b).sum()), np.full(int(mask.sum()), PESO_USUARIO)])
            return ajustar(Xa, ya, wa)
        ref, cand = con(~mu & ya_sabia), con(~mu)
        res["base_actual"] = round(float(accuracy_score(yb[prueba_b], ref.predict(Xb[prueba_b]))), 3)
        res["base_nuevo"] = round(float(accuracy_score(yb[prueba_b], cand.predict(Xb[prueba_b]))), 3)
        if mu.any():
            res["tuyos_actual"] = round(float(accuracy_score(yu[mu], ref.predict(Xu[mu]))), 3)
            res["tuyos_nuevo"] = round(float(accuracy_score(yu[mu], cand.predict(Xu[mu]))), 3)
        # regla: no peor en lo general (tolerancia 1,5 puntos) y no peor en tus sonidos apartados
        ok = res["base_nuevo"] >= res["base_actual"] - 0.015 and res.get("tuyos_nuevo", 1) >= res.get("tuyos_actual", 0)
        res["aceptado"] = bool(ok)
        if ok:   # el definitivo aprende con todo: base completa + todos tus ejemplos
            m = ajustar(np.vstack([Xb, Xu]), np.concatenate([yb, yu]),
                        np.concatenate([np.ones(len(yb)), np.full(len(yu), PESO_USUARIO)]))
            joblib.dump({"modelo": m, "clases": list(m.classes_), "version": 2, "n": int(len(yb) + len(yu)),
                         "usuario": int(len(yu)), "metricas": res, "creado": time.time()}, previo)
            I.usar_modelo_usuario(previo)
        self._anotar("entreno_sonidos", **res)
        self._marcar_entrenado("sonidos", int(len(yu)))
        return res

    # ------------------------------------------------------------------ 2. notas (de tus ediciones)
    def añadir_edicion(self, proyecto: str, salida: Path, editadas: list) -> dict:
        """Compara lo que propuso la IA con lo que guardaste y guarda los ejemplos de esa canción."""
        import corrector
        import modelo_notas
        salida = Path(salida)
        f = salida / "correccion.json"
        if not f.exists():
            return {"notas": 0, "motivo": "sin corrección de la IA con la que comparar"}
        prop = json.loads(f.read_text())
        if len(prop["pistas"]) != len(editadas):
            return {"notas": 0, "motivo": "las pistas no coinciden"}
        notas, y = [], []
        for p, ed in zip(prop["pistas"], editadas):
            if p.get("bateria"):
                continue
            orig = [n for n in p["notas"]]
            nuevas = [n for n in (ed.get("notas") if isinstance(ed, dict) else ed)]
            et, cambios = _etiquetar(orig, nuevas)
            if not cambios:
                continue
            for j, (n, e) in enumerate(zip(orig, et)):
                if e is None or not any(abs(n[0] - c) <= ZONA for c in cambios):
                    continue
                notas.append({"s": n[0], "e": n[1], "p": n[2], "v": velocidad.decision(p, j), "stem": p["stem"]})
                y.append(e)
        if not notas:
            with self.cerrojo:
                self._quitar_proyecto("notas.npz", proyecto)
            return {"notas": 0, "motivo": "sin cambios en las notas"}
        evid = {}
        for st in {n["stem"] for n in notas}:
            w = salida / "stems" / f"{st}.wav"
            if w.exists():
                evid[st] = corrector.Evidencia(w)
        ton_ = set(prop.get("tonalidad", {}).get("escala") or []) or None
        X = modelo_notas.caracteristicas(notas, evid, ton_)
        base = modelo_notas.cargar_modelo(personal=False)
        P = (base["modelo"].predict_proba(modelo_notas.medidas_modelo(base, notas, evid, ton_, salida / "stems"))
             if base else np.tile([1.0, 0, 0, 0], (len(X), 1)))
        X = np.hstack([X, P])          # el modelo personal usa las medidas de siempre + la opinión del base
        with self.cerrojo:
            d = self._quitar_proyecto("notas.npz", proyecto, guardar=False)
            nuevos = {"X": X, "y": np.array(y), "proyecto": np.array([proyecto] * len(y)), "t": np.full(len(y), time.time())}
            d = {k: np.concatenate([d[k], nuevos[k]]) for k in nuevos} if d else nuevos
            self._guardar("notas.npz", **d)
        cuenta = {c: int(np.sum(np.array(y) == i)) for i, c in enumerate(modelo_notas.CLASES)}
        self._anotar("ejemplo_notas", proyecto=proyecto, notas=len(y), **cuenta)
        self._quizas_auto("notas")
        return {"notas": len(y), **cuenta}

    def añadir_verdad(self, proyecto: str, salida: Path, ref: list) -> dict:
        """Aprende de las notas REALES de toda la canción (p. ej. sacadas de tu proyecto de FL): cada nota que
        transcribió la IA se etiqueta como correcta, sobra, octava abajo u octava arriba, igual que en el
        entrenamiento del modelo base. ref = [[inicio, fin, altura], ...] en segundos."""
        import corrector
        import modelo_notas
        salida = Path(salida)
        f = salida / "correccion.json"
        if not f.exists():
            return {"notas": 0, "motivo": "sin corrección de la IA con la que comparar"}
        prop = json.loads(f.read_text())
        notas = [{"s": n[0], "e": n[1], "p": n[2], "v": velocidad.decision(p, j), "stem": p["stem"]}
                 for p in prop["pistas"] if not p.get("bateria") for j, n in enumerate(p["notas"])]
        if not notas or not ref:
            return {"notas": 0, "motivo": "sin notas que comparar"}
        y, _, _ = modelo_notas.etiquetas(notas, [list(r[:3]) for r in ref])
        evid = {}
        for st in {n["stem"] for n in notas}:
            w = salida / "stems" / f"{st}.wav"
            if w.exists():
                evid[st] = corrector.Evidencia(w)
        ton_ = set(prop.get("tonalidad", {}).get("escala") or []) or None
        X = modelo_notas.caracteristicas(notas, evid, ton_)
        base = modelo_notas.cargar_modelo(personal=False)
        P = (base["modelo"].predict_proba(modelo_notas.medidas_modelo(base, notas, evid, ton_, salida / "stems"))
             if base else np.tile([1.0, 0, 0, 0], (len(X), 1)))
        X = np.hstack([X, P])          # el modelo personal usa las medidas de siempre + la opinión del base
        with self.cerrojo:
            d = self._quitar_proyecto("notas.npz", proyecto, guardar=False)
            nuevos = {"X": X, "y": np.array(y), "proyecto": np.array([proyecto] * len(y)), "t": np.full(len(y), time.time())}
            d = {k: np.concatenate([d[k], nuevos[k]]) for k in nuevos} if d else nuevos
            self._guardar("notas.npz", **d)
        cuenta = {c: int(np.sum(np.array(y) == i)) for i, c in enumerate(modelo_notas.CLASES)}
        self._anotar("ejemplo_verdad", proyecto=proyecto, notas=len(y), **cuenta)
        self._quizas_auto("notas")
        return {"notas": len(y), **cuenta}

    def _quitar_proyecto(self, nombre, proyecto, guardar=True):
        d = self._cargar(nombre)
        if d:
            q = d["proyecto"] != proyecto
            d = {k: v[q] for k, v in d.items()}
            if guardar:
                self._guardar(nombre, **d)
        return d

    def entrenar_notas(self) -> dict:
        import joblib
        from sklearn.ensemble import HistGradientBoostingClassifier
        u = self._cargar("notas.npz")
        if not u or len(u["y"]) < 40:
            raise ValueError("Hacen falta al menos 40 notas revisadas por ti (edita y guarda en el MIDI Studio).")
        X, y, g = u["X"], u["y"].astype(int), u["proyecto"].astype(str)
        if len(np.unique(y)) < 2:
            raise ValueError("Tus ediciones aún no tienen variedad (solo mantener o solo borrar).")
        # validación por canciones si hay varias; si no, por bloques de tiempo de la misma canción
        grupos = g if len(np.unique(g)) >= 3 else np.array([f"{a}-{i // 40}" for i, a in enumerate(g)])
        from sklearn.model_selection import GroupKFold
        k = min(4, len(np.unique(grupos)))
        if k < 2:
            raise ValueError("Pocos datos todavía para medir si el modelo mejora.")
        nuevo = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=15,
                                                       l2_regularization=1.0, random_state=0)
        P = np.tile([1.0, 0, 0, 0], (len(y), 1))
        for tr, te in GroupKFold(n_splits=k).split(X, y, grupos):
            if len(np.unique(y[tr])) < 2:
                continue
            m = nuevo().fit(X[tr], y[tr])
            P[te] = 0
            P[np.ix_(te, m.classes_)] = m.predict_proba(X[te])
        # Se mide igual que lo usará el corrector: estas notas ya las dejó el modelo base, así que la referencia es
        # "no tocarlas"; el personal cambia una nota solo si supera los umbrales prudentes del corrector.
        pred = _decidir_corrector(P)
        arregla = int(np.sum((pred != 0) & (pred == y)))
        estropea = int(np.sum((pred != 0) & (pred != y)))
        res = {"notas": int(len(y)), "canciones": int(len(np.unique(g))),
               "acierto_base": round(float(np.mean(y == 0)), 3), "acierto_nuevo": round(float(np.mean(pred == y)), 3),
               "arregla": arregla, "estropea": estropea, "errores_que_quedaban": int(np.sum(y != 0))}
        # aceptar solo si arregla claramente más de lo que estropea (al menos 1 % de las notas, neto)
        res["aceptado"] = bool(arregla - estropea >= max(5, 0.01 * len(y)))
        if res["aceptado"]:
            m = nuevo().fit(X, y)
            joblib.dump({"modelo": m, "clases": [int(c) for c in m.classes_], "metricas": res, "creado": time.time()},
                        self._f("notas_usuario.joblib"))
        self._anotar("entreno_notas", **res)
        self._marcar_entrenado("notas", int(len(y)))
        return res

    # ------------------------------------------------------------------ automático, estado, restaurar
    def _marcar_entrenado(self, que, n):
        a = self.ajustes()
        a.setdefault("ultimo", {})[que] = n
        self.poner_ajustes(ultimo=a["ultimo"])

    def pendientes(self) -> dict:
        ult = self.ajustes().get("ultimo", {})
        s, n = self._cargar("sonidos.npz"), self._cargar("notas.npz")
        return {"sonidos": (len(s["y"]) if s else 0) - ult.get("sonidos", 0),
                "notas": (len(n["y"]) if n else 0) - ult.get("notas", 0)}

    def _quizas_auto(self, que):
        if not self.ajustes().get("auto", True) or self.entrenando:
            return
        p = self.pendientes()[que]
        if p >= (AUTO_SONIDOS if que == "sonidos" else AUTO_NOTAS):
            self.entrenar_en_fondo(que)

    def entrenar_en_fondo(self, que: str):
        if self.entrenando:
            return False

        def tarea():
            self.entrenando = que
            try:
                (self.entrenar_sonidos if que == "sonidos" else self.entrenar_notas)()
            except Exception as e:   # noqa: BLE001 - se guarda en el historial
                self._anotar(f"error_{que}", error=str(e)[:300])
            finally:
                self.entrenando = None
        threading.Thread(target=tarea, daemon=True).start()
        return True

    def restaurar(self, que: str):
        from synth import inteligencia as I
        f = self._f("sonidos_usuario.joblib" if que == "sonidos" else "notas_usuario.joblib")
        if f.exists():
            f.replace(f.with_suffix(".anterior"))
        if que == "sonidos":
            I.usar_modelo_usuario(None)
        self._anotar("restaurado", modelo=que)

    def estado(self) -> dict:
        s, n = self._cargar("sonidos.npz"), self._cargar("notas.npz")
        por_clase = {}
        if s:
            for c, o in set(zip(s["y"].astype(str), s["origen"].astype(str))):
                por_clase[c] = por_clase.get(c, 0) + 1
        modelos = {}
        for que in ("sonidos", "notas"):
            f = self._f(f"{que}_usuario.joblib")
            if f.exists():
                import joblib
                m = joblib.load(f)
                modelos[que] = {"creado": m.get("creado"), "metricas": m.get("metricas")}
        hist = self.historial()
        return {"ajustes": self.ajustes(), "entrenando": self.entrenando, "pendientes": self.pendientes(),
                "sonidos": {"ventanas": int(len(s["y"])) if s else 0, "sonidos": int(len(np.unique(s["origen"]))) if s else 0,
                            "por_clase": por_clase},
                "notas": {"notas": int(len(n["y"])) if n else 0,
                          "canciones": int(len(np.unique(n["proyecto"]))) if n else 0,
                          "por_tipo": {c: int(np.sum(n["y"] == i)) for i, c in enumerate(["mantener", "borrar", "bajar", "subir"])} if n else {}},
                "modelos": modelos, "historial": hist[-30:][::-1],
                "umbral_auto": {"sonidos": AUTO_SONIDOS, "notas": AUTO_NOTAS}}


# ----------------------------------------------------------------------------- utilidades
def _paso_pesos(modelo) -> str:
    """Nombre del argumento sample_weight según sea un Pipeline o un estimador suelto."""
    if hasattr(modelo, "steps"):
        return f"{modelo.steps[-1][0]}__sample_weight"
    return "sample_weight"


def _decidir_corrector(pr: np.ndarray, borrar: float = 0.85, octava: float = 0.70) -> np.ndarray:
    """Las mismas decisiones que aplica corrector.py en modo prudente (modelo_seguridad = 0,85)."""
    out = np.zeros(len(pr), int)
    oc = np.maximum(pr[:, 2], pr[:, 3])
    es_oc = (oc >= octava) & (oc > pr[:, 1])
    out[es_oc] = np.where(pr[es_oc, 2] >= pr[es_oc, 3], 2, 3)
    out[~es_oc & (pr[:, 1] >= borrar)] = 1
    return out


def _decidir(pr: np.ndarray, umbral=0.5) -> np.ndarray:
    """Decisión simple: cambia (borrar / octava) solo si la probabilidad pasa el umbral."""
    out = np.zeros(len(pr), int)
    c = pr[:, 1:].argmax(1) + 1
    out[pr[np.arange(len(pr)), c] >= umbral] = c[pr[np.arange(len(pr)), c] >= umbral]
    return out


def _etiquetar(orig: list, nuevas: list, tol: float = 0.06):
    """Para cada nota propuesta: 0 mantener, 1 borrar, 2 bajar octava, 3 subir octava (None = cambiada de otra
    forma, no se usa). Devuelve también los instantes de los cambios (para saber qué zonas revisaste)."""
    libres = list(range(len(nuevas)))
    por_clave = {}
    for j, m in enumerate(nuevas):
        por_clave.setdefault(m[2], []).append(j)

    def buscar(p, s):
        mejor = None
        for j in por_clave.get(p, []):
            if j in usados:
                continue
            d = abs(nuevas[j][0] - s)
            if d <= tol and (mejor is None or d < abs(nuevas[mejor][0] - s)):
                mejor = j
        return mejor
    usados = set()
    et = [None] * len(orig)
    for i, n in enumerate(orig):
        j = buscar(n[2], n[0])
        if j is not None:
            usados.add(j)
            et[i] = 0
    cambios = []
    for i, n in enumerate(orig):
        if et[i] is not None:
            continue
        for d, c in ((-12, 2), (12, 3)):
            j = buscar(n[2] + d, n[0])
            if j is not None:
                usados.add(j)
                et[i] = c
                break
        if et[i] is None:
            # ¿la moviste a otro tono / momento? (no es borrar ni octava: no se usa para aprender)
            cerca = [j for j in range(len(nuevas)) if j not in usados and abs(nuevas[j][0] - n[0]) <= 0.15
                     and abs(nuevas[j][2] - n[2]) <= 2]
            et[i] = None if cerca else 1
            if cerca:
                usados.add(cerca[0])
        cambios.append(n[0])
    cambios += [nuevas[j][0] for j in range(len(nuevas)) if j not in usados]   # notas que añadiste
    return et, cambios
