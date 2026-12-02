"""
musica/armonia.py - Progresiones armónicas aprendidas de ejemplos reales.

Modelo de Markov de 3.º orden (con suavizado y retroceso a órdenes menores) sobre ACORDES POR COMPÁS relativos a
la tónica ("V", "vi", "IVmaj7"...), separado por modo (mayor / menor). Se entrena con los acordes ANOTADOS de los
ejemplos cuando existen (POP909) y con los reconocidos por musica/analisis.py en el resto.

Es deliberadamente simple y transparente: sus probabilidades se pueden inspeccionar y la evaluación es medible
(log-verosimilitud en la partición de prueba frente a un modelo uniforme y a uno de 1.er orden).
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from . import analisis as A
from . import teoria as T

RUTA = Path(__file__).resolve().parent.parent / "modelos" / "progresiones.json"
ORDEN = 3
CAL_TOKEN = {"maj": "", "min": "m", "dim": "dim", "aug": "aug", "sus4": "sus4", "sus2": "sus2", "7": "7",
             "maj7": "maj7", "min7": "m7", "hdim7": "m7b5", "dim7": "dim7"}
TOKEN_CAL = {v: k for k, v in CAL_TOKEN.items()}


def token(raiz: int, cal: str, tonica: int) -> str:
    return f"{(raiz - tonica) % 12}:{CAL_TOKEN[cal]}"


def de_token(t: str, tonica: int) -> tuple[int, str]:
    g, c = t.split(":")
    return (int(g) + tonica) % 12, TOKEN_CAL[c]


def romano_token(t: str) -> str:
    g, c = t.split(":")
    return T.romano(int(g), TOKEN_CAL[c], 0)


def acordes_por_compas(pz, ton: dict | None = None) -> tuple[list[str], dict]:
    from .pieza import Pieza  # noqa: F401
    ton = ton or pz.anotaciones.get("tonalidad") or A.analizar_tonalidad(pz)
    acs = pz.anotaciones.get("acordes") or A.acordes(pz)
    out = []
    for c in range(pz.n_compases()):
        p0 = pz.primer_compas + c * pz.numerador
        a, z = pz.a_segundos(p0), pz.a_segundos(p0 + pz.numerador)
        dur = Counter()
        for x in acs:
            d = min(x[1], z) - max(x[0], a)
            if d > 0:
                dur[(x[2], x[3])] += d
        if dur:
            (r, q), _ = dur.most_common(1)[0]
            out.append(token(r, q, ton["tonica"]))
        else:
            out.append(None)
    return out, ton


class Progresiones:
    def __init__(self, cuentas: dict | None = None, orden: int = ORDEN, k: float = 3.0):
        # cuentas[modo][contexto "a|b|c"][siguiente] = n
        self.c = cuentas or {"mayor": {}, "menor": {}}
        self.orden, self.k = orden, k

    def entrenar(self, secuencias: list[tuple[str, list[str]]]):
        cu = {"mayor": defaultdict(Counter), "menor": defaultdict(Counter)}
        for modo, seq in secuencias:
            frases = [[]]
            for t in seq:
                if t is None:
                    frases.append([])
                else:
                    frases[-1].append(t)
            for f in frases:
                f = ["<s>"] + f
                for i in range(1, len(f)):
                    for o in range(0, self.orden + 1):
                        if i - o < 0:
                            break
                        ctx = "|".join(f[i - o:i])
                        cu[modo][ctx][f[i]] += 1
        self.c = {m: {k: dict(v) for k, v in d.items()} for m, d in cu.items()}
        return self

    def prob(self, modo: str, hist: list[str], sig: str) -> float:
        """Probabilidad con interpolación (Jelinek-Mercer) de todos los órdenes."""
        d = self.c.get(modo, {})
        vocab = d.get("", {})
        V = max(len(vocab), 1)
        p = 1.0 / V
        for o in range(0, self.orden + 1):
            if o > len(hist):
                break
            ctx = "|".join(hist[len(hist) - o:]) if o else ""
            cnt = d.get(ctx)
            if not cnt:
                continue
            tot = sum(cnt.values())
            lam = tot / (tot + self.k)
            p = lam * cnt.get(sig, 0) / tot + (1 - lam) * p
        return p

    def distribucion(self, modo: str, hist: list[str]) -> dict:
        vocab = self.c.get(modo, {}).get("", {})
        return {t: self.prob(modo, hist, t) for t in vocab}

    def generar(self, modo: str, compases: int, rng, temperatura: float = 1.0, frase: int = 4,
                variedad: float = 0.5, permitido=None, penal_repetir: float = 0.3) -> list[str]:
        """Progresión de `compases` compases con estructura de frase: el primer bloque de `frase` compases
        se repite (con variación) y la última frase cierra en tónica (cadencia)."""
        hist = ["<s>"]
        out = []
        for i in range(compases):
            dist = self.distribucion(modo, hist[-self.orden:])
            dist.pop("<s>", None)
            if permitido is not None:                  # p. ej. solo acordes cuyas notas están en la escala
                filtrada = {t: p for t, p in dist.items() if permitido(t)}
                dist = filtrada or dist
            # la tónica es el acorde más frecuente: sin freno, la progresión se queda quieta varios compases
            if out and out[-1] in dist:
                dist[out[-1]] *= penal_repetir
                if len(out) >= 2 and out[-2] == out[-1]:
                    dist[out[-1]] *= penal_repetir
            if not dist:
                break
            # repetición estructural: compases 5-8 repiten 1-4 salvo variación (y el final cadencial)
            if i >= frase and rng.random() > variedad and i < compases - 2:
                cand = out[i - frase]
                out.append(cand)
                hist.append(cand)
                continue
            if i == compases - 1 and compases >= 4:     # cadencia: la frase acaba en la tónica
                ton = "0:" if modo == "mayor" else "0:m"
                out.append(ton)
                hist.append(ton)
                continue
            if i == compases - 2:
                for t in dist:
                    if t.startswith(("7:", "5:")):    # V o IV antes de la tónica
                        dist[t] *= 2.5
            ks = list(dist)
            p = np.array([dist[k] for k in ks]) ** (1 / max(temperatura, 0.05))
            p /= p.sum()
            t = ks[int(rng.choice(len(ks), p=p))]
            out.append(t)
            hist.append(t)
        return out

    def logverosimilitud(self, secuencias) -> dict:
        tot, n, uni = 0.0, 0, 0.0
        for modo, seq in secuencias:
            hist = ["<s>"]
            V = max(len(self.c.get(modo, {}).get("", {})), 1)
            for t in seq:
                if t is None:
                    hist = ["<s>"]
                    continue
                tot += math.log(max(self.prob(modo, hist[-self.orden:], t), 1e-9))
                uni += math.log(1 / V)
                n += 1
                hist.append(t)
        return {"acordes": n, "logp_por_acorde": round(tot / max(n, 1), 3), "uniforme": round(uni / max(n, 1), 3),
                "perplejidad": round(math.exp(-tot / max(n, 1)), 2)}

    def guardar(self, ruta: Path = RUTA, metricas: dict | None = None):
        Path(ruta).write_text(json.dumps({"orden": self.orden, "k": self.k, "cuentas": self.c, "metricas": metricas or {}}))

    @staticmethod
    def cargar(ruta: Path = RUTA) -> "Progresiones | None":
        if not Path(ruta).exists():
            return None
        d = json.loads(Path(ruta).read_text())
        return Progresiones(d["cuentas"], d.get("orden", ORDEN), d.get("k", 3.0))


def secuencias_de_dataset(ds, particion: str) -> list:
    out = []
    for it in ds.lista():
        if it["particion"] != particion or not it.get("modo") or it.get("tipo") == "audio" and it.get("confianza", 0) < 0.5:
            continue
        try:
            pz = ds.pieza(it["id"])
            # solo piezas con armonía de verdad: acordes anotados o acompañamiento (acordes/bajo o 3+ voces).
            # Una melodía sola da "acordes" de dos notas (sus2, etc.) que estropean las estadísticas.
            roles = {p.rol for p in pz.pistas if not p.bateria}
            if not pz.anotaciones.get("acordes") and not (roles & {"acordes", "bajo"}) and \
                    sum(1 for p in pz.pistas if not p.bateria) < 3:
                continue
            seq, ton = acordes_por_compas(pz)
        except Exception:   # noqa: BLE001
            continue
        out.append((ton["modo"], seq))
    return out


def entrenar_desde_dataset(ds, guardar: bool = True, secuencias: dict | None = None) -> dict:
    """Elige orden (1-3) y suavizado con la VALIDACIÓN; informa en PRUEBA frente al 1.er orden."""
    sq = secuencias or {p: secuencias_de_dataset(ds, p) for p in ("entreno", "validacion", "prueba")}
    mejor = None
    rejilla = []
    for orden in (1, 2, 3):
        for k in (1.0, 3.0, 10.0, 30.0, 100.0):
            m = Progresiones(orden=orden, k=k).entrenar(sq["entreno"])
            v = m.logverosimilitud(sq["validacion"])["logp_por_acorde"]
            rejilla.append({"orden": orden, "k": k, "validacion_logp": v})
            if mejor is None or v > mejor[0]:
                mejor = (v, orden, k, m)
    _, orden, k, m = mejor
    base = Progresiones(orden=1, k=3.0).entrenar(sq["entreno"])
    res = {"entreno": len(sq["entreno"]), "validacion": len(sq["validacion"]), "prueba": len(sq["prueba"]),
           "elegido": {"orden": orden, "k": k}, "modelo": m.logverosimilitud(sq["prueba"]),
           "orden_1": base.logverosimilitud(sq["prueba"]), "rejilla": rejilla}
    if guardar:
        m.guardar(metricas={kk: v for kk, v in res.items() if kk != "rejilla"})
    return res
