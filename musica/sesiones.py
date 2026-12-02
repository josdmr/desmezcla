"""
musica/sesiones.py - Composiciones del Compositor IA guardadas con todas sus VERSIONES.

<raiz>/<id>/
  sesion.json            petición, información de generación, lista de versiones (origen, puntuación, fecha)
  v<k>.json              la pieza de cada versión (Pieza.dict())
  v<k>.mid               su MIDI (se escribe al pedirlo)
  v<k>_eval.json         evaluación musical
  v<k>.wav               audio renderizado (al pedirlo)
"""
from __future__ import annotations

import json
import time
import uuid
from pathlib import Path

from . import evaluador as V
from .pieza import Pieza, guardar_midi


class Sesiones:
    def __init__(self, raiz: Path):
        self.raiz = Path(raiz)
        self.raiz.mkdir(parents=True, exist_ok=True)

    def _c(self, sid: str) -> Path:
        c = self.raiz / sid
        if not c.is_dir() or "/" in sid or ".." in sid:
            raise FileNotFoundError(sid)
        return c

    def nueva(self, pz: Pieza, info: dict, origen: str = "generado") -> str:
        sid = time.strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        c = self.raiz / sid
        c.mkdir()
        (c / "sesion.json").write_text(json.dumps({"id": sid, "creado": time.time(), "info": info, "versiones": []},
                                                  ensure_ascii=False))
        self.añadir_version(sid, pz, origen)
        return sid

    def datos(self, sid: str) -> dict:
        return json.loads((self._c(sid) / "sesion.json").read_text())

    def _guardar(self, sid: str, d: dict):
        (self._c(sid) / "sesion.json").write_text(json.dumps(d, ensure_ascii=False))

    def añadir_version(self, sid: str, pz: Pieza, origen: str, extra: dict | None = None) -> int:
        d = self.datos(sid)
        k = len(d["versiones"])
        c = self._c(sid)
        (c / f"v{k}.json").write_text(json.dumps(pz.dict()))
        pet = d["info"].get("peticion") or {}
        ev = V.evaluar(pz, pet.get("escala"), pet.get("complejidad"))
        (c / f"v{k}_eval.json").write_text(json.dumps(ev, ensure_ascii=False))
        d["versiones"].append({"k": k, "origen": origen, "puntuacion": ev["puntuacion"], "creado": time.time(),
                               "notas": sum(len(p.notas) for p in pz.pistas), **(extra or {})})
        self._guardar(sid, d)
        return k

    def pieza(self, sid: str, k: int | None = None) -> tuple[Pieza, int]:
        d = self.datos(sid)
        k = len(d["versiones"]) - 1 if k is None else int(k)
        return Pieza.desde_dict(json.loads((self._c(sid) / f"v{k}.json").read_text())), k

    def evaluacion(self, sid: str, k: int) -> dict:
        return json.loads((self._c(sid) / f"v{k}_eval.json").read_text())

    def midi(self, sid: str, k: int) -> Path:
        pz, k = self.pieza(sid, k)
        ruta = self._c(sid) / f"v{k}.mid"
        ton = pz.anotaciones.get("tonalidad")
        return guardar_midi(pz, ruta, ton)

    def lista(self, limite: int = 50) -> list:
        out = []
        for c in sorted(self.raiz.iterdir(), reverse=True)[:limite]:
            f = c / "sesion.json"
            if f.exists():
                d = json.loads(f.read_text())
                pet = d["info"].get("peticion", {})
                out.append({"id": d["id"], "creado": d["creado"], "versiones": len(d["versiones"]),
                            "puntuacion": d["versiones"][-1]["puntuacion"] if d["versiones"] else None,
                            "resumen": f"{pet.get('genero', '')} · {pet.get('bpm', '')} BPM · {pet.get('compases', '')} compases",
                            "progresion": d["info"].get("progresion")})
        return out

    def borrar(self, sid: str):
        import shutil
        shutil.rmtree(self._c(sid))
