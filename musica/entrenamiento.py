"""
musica/entrenamiento.py - Entrenamiento REAL del compositor (no solo añadir archivos a la biblioteca).

  preparar()   biblioteca (musica/dataset.py) -> secuencias de eventos por partición (entreno/validación/prueba)
  Entrenador   bucle de entrenamiento con lotes, AdamW, tasa con calentamiento + coseno, validación periódica,
               checkpoints atómicos (ultimo.pt cada N pasos, mejor.pt con la mejor validación), REANUDACIÓN exacta
               (pesos + optimizador + paso + semilla), registro JSONL y parada a petición.
  instalar()   copia el mejor checkpoint como modelo de la app (modelos/compositor.joblib) si mejora al actual
               en la partición de PRUEBA (pérdida por evento).
  Ajuste fino: entrenar(desde=modelo de la app) parte del compositor instalado y lo adapta a tus ejemplos.

Uso por línea de comandos:
  python -m musica.entrenamiento preparar <dataset> <trabajo>
  python -m musica.entrenamiento entrenar <trabajo> [pasos]
"""
from __future__ import annotations

import json
import math
import sys
import threading
import time
from pathlib import Path

import numpy as np

from . import tokens as K

BASE = Path(__file__).resolve().parent.parent
RUTA_MODELO = BASE / "modelos" / "compositor.joblib"


# ----------------------------------------------------------------------------- datos
def preparar(dataset, trabajo: Path, ventana: int = 8, progreso=None) -> dict:
    """Convierte los ejemplos válidos de la biblioteca en secuencias de ids por partición."""
    trabajo = Path(trabajo)
    trabajo.mkdir(parents=True, exist_ok=True)
    seqs = {"entreno": [], "validacion": [], "prueba": []}
    items = dataset.lista()
    descartados = 0
    for k, it in enumerate(items):
        if progreso and k % 20 == 0:
            progreso(k / max(1, len(items)), f"Preparando {k}/{len(items)}: {it['nombre']}")
        try:
            pz = dataset.pieza(it["id"])
            ej = K.ejemplos_de_pieza(pz, it.get("genero") or "otro", ventana=ventana,
                                     salto=ventana if it["particion"] != "entreno" else max(1, ventana // 2))
        except Exception:   # noqa: BLE001
            descartados += 1
            continue
        if not ej:
            descartados += 1
        seqs[it["particion"]] += ej
    info = {"ventana": ventana, "vocabulario": len(K.VOCAB), "descartados": descartados}
    for nombre, lst in seqs.items():
        if not lst:
            continue
        lon = np.array([len(s) for s in lst])
        np.savez_compressed(trabajo / f"{nombre}.npz", datos=np.concatenate(lst).astype(np.int16), largos=lon)
        info[nombre] = {"secuencias": len(lst), "eventos": int(lon.sum())}
    (trabajo / "datos.json").write_text(json.dumps(info, indent=1))
    return info


class Lotes:
    """Secuencias -> lotes con recortes aleatorios que conservan el prefijo de condiciones."""

    def __init__(self, ruta: Path, contexto: int, semilla: int = 0):
        z = np.load(ruta)
        self.datos, self.largos = z["datos"].astype(np.int64), z["largos"]
        self.ini = np.concatenate([[0], np.cumsum(self.largos)[:-1]])
        self.ctx = contexto
        self.rng = np.random.default_rng(semilla)
        bar = K.ID["BAR"]
        self.es_bar = self.datos == bar

    def secuencia(self, i: int, aleatorio: bool = True) -> np.ndarray:
        a, n = self.ini[i], self.largos[i]
        s = self.datos[a:a + n]
        if n <= self.ctx + 1:
            return s
        pref = s[:7]                                         # BOS + 6 condiciones
        bars = np.where(self.es_bar[a + 7:a + n])[0] + 7
        bars = bars[bars < n - 16]
        k = int(self.rng.choice(bars)) if (aleatorio and len(bars)) else 7
        return np.concatenate([pref, s[k:k + self.ctx + 1 - 7]])

    def lote(self, tam: int):
        import torch
        idx = self.rng.integers(0, len(self.largos), tam)
        ss = [self.secuencia(i) for i in idx]
        L = max(len(s) for s in ss)
        x = np.zeros((tam, L), np.int64)
        for j, s in enumerate(ss):
            x[j, :len(s)] = s
        x = torch.from_numpy(x)
        return x[:, :-1], x[:, 1:]

    def todas(self, tam: int):
        """Recorrido determinista (validación/prueba): cada secuencia desde el principio."""
        import torch
        for a in range(0, len(self.largos), tam):
            ss = [self.secuencia(i, aleatorio=False) for i in range(a, min(a + tam, len(self.largos)))]
            L = max(len(s) for s in ss)
            x = np.zeros((len(ss), L), np.int64)
            for j, s in enumerate(ss):
                x[j, :len(s)] = s
            x = torch.from_numpy(x)
            yield x[:, :-1], x[:, 1:]


# ----------------------------------------------------------------------------- entrenador
class Entrenador:
    def __init__(self, trabajo: Path):
        self.trabajo = Path(trabajo)
        self.parar = threading.Event()
        self.estado = self._leer_estado()

    def _leer_estado(self) -> dict:
        f = self.trabajo / "estado.json"
        return json.loads(f.read_text()) if f.exists() else {"paso": 0, "historia": [], "mejor_val": None, "en_curso": False}

    def _guardar_estado(self):
        tmp = self.trabajo / "estado.json.tmp"
        tmp.write_text(json.dumps(self.estado))
        tmp.replace(self.trabajo / "estado.json")

    def _log(self, **d):
        with open(self.trabajo / "registro.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"t": round(time.time()), **d}) + "\n")

    def evaluar(self, modelo, particion: str, disp: str, tam: int = 16, max_lotes: int | None = None) -> float | None:
        import torch
        f = self.trabajo / f"{particion}.npz"
        if not f.exists():
            return None
        L = Lotes(f, modelo.c.contexto)
        modelo.eval()
        tot, n = 0.0, 0
        with torch.no_grad():
            for k, (x, y) in enumerate(L.todas(tam)):
                if max_lotes and k >= max_lotes:
                    break
                x, y = x.to(disp), y.to(disp)
                logits = modelo(x)
                l = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1),
                                                      ignore_index=0, reduction="sum")
                tot += float(l)
                n += int((y != 0).sum())
        modelo.train()
        return tot / max(n, 1)

    def entrenar(self, pasos: int = 4000, lote: int = 16, lr: float = 3e-4, cada_val: int = 250,
                 cada_ck: int = 100, desde: Path | None = None, config: dict | None = None, progreso=None) -> dict:
        """Entrena hasta `pasos` en total (si ya hay un checkpoint, REANUDA desde su paso)."""
        import torch
        from . import modelo as M
        disp = M.dispositivo()
        ultimo = self.trabajo / "ultimo.pt"
        if ultimo.exists():
            modelo, ck = M.cargar(ultimo, disp)
            opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.05)
            if ck.get("opt"):
                opt.load_state_dict(ck["opt"])
            paso = int(ck["paso"])
            torch.set_rng_state(ck["rng"])
            self._log(evento="reanudado", paso=paso, dispositivo=disp)
        else:
            if desde is not None and Path(desde).exists():
                modelo = cargar_app(Path(desde), disp)          # ajuste fino a partir del compositor instalado
                self._log(evento="ajuste_fino", desde=str(desde))
            else:
                modelo = M.Compositor(M.Config(vocab=len(K.VOCAB), **(config or {}))).to(disp)
            opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.05)
            paso = 0
            torch.manual_seed(0)
            self._log(evento="inicio", parametros=modelo.parametros(), dispositivo=disp, pasos=pasos)
        L = Lotes(self.trabajo / "entreno.npz", modelo.c.contexto, semilla=paso)
        self.estado.update(en_curso=True, total=pasos, dispositivo=disp, parametros=modelo.parametros())
        self._guardar_estado()
        t0, media = time.time(), None
        modelo.train()
        try:
            while paso < pasos and not self.parar.is_set():
                for g in opt.param_groups:
                    g["lr"] = M.tasa(paso, pasos, lr)
                x, y = L.lote(lote)
                x, y = x.to(disp), y.to(disp)
                perdida = modelo.perdida(x, y)
                opt.zero_grad(set_to_none=True)
                perdida.backward()
                torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
                opt.step()
                paso += 1
                v = float(perdida)
                media = v if media is None else 0.98 * media + 0.02 * v
                if paso % 20 == 0:
                    vel = 20 * lote / max(time.time() - t0, 1e-6)
                    t0 = time.time()
                    self.estado.update(paso=paso, perdida=round(media, 4), ejemplos_s=round(vel, 1))
                    self._guardar_estado()
                    if progreso:
                        progreso(paso / pasos, f"Paso {paso}/{pasos} · pérdida {media:.3f}")
                if paso % cada_ck == 0:
                    M.guardar(ultimo, modelo, opt, paso)
                if paso % cada_val == 0 or paso == pasos:
                    val = self.evaluar(modelo, "validacion", disp, max_lotes=40)
                    self.estado["historia"].append({"paso": paso, "entreno": round(media, 4), "validacion": round(val, 4) if val else None})
                    self._log(evento="validacion", paso=paso, entreno=media, validacion=val)
                    if val is not None and (self.estado["mejor_val"] is None or val < self.estado["mejor_val"]):
                        self.estado["mejor_val"] = round(val, 4)
                        self.estado["mejor_paso"] = paso
                        M.guardar(self.trabajo / "mejor.pt", modelo, None, paso, {"validacion": val})
                    self._guardar_estado()
        finally:
            M.guardar(ultimo, modelo, opt, paso)
            self.estado.update(en_curso=False, paso=paso)
            self._guardar_estado()
            self._log(evento="parado" if self.parar.is_set() else "fin", paso=paso)
        return self.estado

    def informe_prueba(self) -> dict:
        """Pérdida por evento y perplejidad en PRUEBA del mejor checkpoint y del modelo instalado."""
        from . import modelo as M
        disp = M.dispositivo()
        res = {}
        if (self.trabajo / "mejor.pt").exists():
            m, _ = M.cargar(self.trabajo / "mejor.pt", disp)
            p = self.evaluar(m, "prueba", disp)
            res["nuevo"] = {"perdida": round(p, 4), "perplejidad": round(math.exp(p), 2)} if p else None
        if RUTA_MODELO.exists():
            m = cargar_app(RUTA_MODELO, disp)
            p = self.evaluar(m, "prueba", disp)
            res["actual"] = {"perdida": round(p, 4), "perplejidad": round(math.exp(p), 2)} if p else None
        return res

    def instalar(self, forzar: bool = False) -> dict:
        """Instala el mejor checkpoint como compositor de la app si no es peor en prueba."""
        inf = self.informe_prueba()
        nuevo, inst = inf.get("nuevo"), inf.get("actual")
        if not nuevo:
            return {"instalado": False, "motivo": "no hay checkpoint", **inf}
        if inst and nuevo["perdida"] > inst["perdida"] + 1e-4 and not forzar:
            return {"instalado": False, "motivo": "no mejora al modelo actual en la partición de prueba", **inf}
        from . import modelo as M
        m, ck = M.cargar(self.trabajo / "mejor.pt", "cpu")
        guardar_app(m, RUTA_MODELO, {"prueba": nuevo, "paso": ck["paso"], "datos": self._datos_info()})
        return {"instalado": True, **inf}

    def _datos_info(self) -> dict:
        f = self.trabajo / "datos.json"
        return json.loads(f.read_text()) if f.exists() else {}


# ----------------------------------------------------------------------------- modelo de la app (joblib)
def guardar_app(modelo, ruta: Path, metricas: dict):
    """Pesos en numpy (float16) dentro de un .joblib: lo acepta el actualizador de la app y pesa la mitad."""
    import joblib
    from dataclasses import asdict
    sd = {k: v.detach().cpu().numpy().astype(np.float16) for k, v in modelo.state_dict().items()}
    joblib.dump({"config": asdict(modelo.c), "pesos": sd, "metricas": metricas, "vocab": K.VOCAB,
                 "creado": time.time()}, ruta, compress=3)


def cargar_app(ruta: Path = RUTA_MODELO, disp: str = "cpu"):
    import joblib
    import torch
    from . import modelo as M
    d = joblib.load(ruta)
    if d.get("vocab") != K.VOCAB:
        raise ValueError("El modelo se entrenó con otro vocabulario de eventos.")
    m = M.Compositor(M.Config(**d["config"]))
    m.load_state_dict({k: torch.from_numpy(v.astype(np.float32)) for k, v in d["pesos"].items()})
    return m.to(disp).eval()


def info_app(ruta: Path = RUTA_MODELO) -> dict | None:
    if not ruta.exists():
        return None
    import joblib
    d = joblib.load(ruta)
    return {"metricas": d.get("metricas"), "creado": d.get("creado"), "config": d.get("config")}


if __name__ == "__main__":
    orden = sys.argv[1]
    if orden == "preparar":
        from .dataset import Dataset
        print(json.dumps(preparar(Dataset(Path(sys.argv[2])), Path(sys.argv[3]), progreso=lambda f, m: print(m, flush=True)), indent=1))
    elif orden == "entrenar":
        e = Entrenador(Path(sys.argv[2]))
        e.entrenar(int(sys.argv[3]) if len(sys.argv) > 3 else 4000,
                   progreso=lambda f, m: print(m, flush=True) if int(f * 1000) % 25 == 0 else None)
        print(json.dumps(e.informe_prueba()))
