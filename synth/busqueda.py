"""
synth/busqueda.py - AI Sound Search.

Biblioteca local indexada (todo en tu ordenador):
  - "proyecto": los sonidos recortados de cada canción convertida (sonidos/<pista>/*.wav)
  - "carpeta":  tus carpetas de samples (wav, mp3, flac, aiff, ogg)
  - "vital":    tus presets de Vital (.vital). Se indexan por nombre, autor, estilo y carpeta; si Vital
                está disponible (synth/vital_render.py) se renderizan (Do3, 1,5 s) para poder buscarlos
                también por sonido.
  - "freesound" (opcional): búsqueda de texto en Freesound con TU clave de API (sonidos con licencias
                Creative Commons; se muestra la licencia de cada uno). Sin clave no se usa.

Cada sonido se describe con los mismos rasgos acústicos del reconocedor (synth/inteligencia.py) y, si hay
modelo, con su categoría. Parecido = coseno entre rasgos estandarizados (0-1), por sonido; por texto se
puntúan coincidencias en nombre, ruta, categoría y sinónimos.

Índice: <proyectos>/_biblioteca/indice.npz + indice.json · favoritos: favoritos.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from pathlib import Path

import numpy as np

from . import inteligencia as I

EXT_AUDIO = {".wav", ".mp3", ".flac", ".aif", ".aiff", ".ogg", ".m4a"}
SINONIMOS = {
    "lead": ["lead", "solo", "melodía", "melodia"], "pluck": ["pluck", "pulsado", "pizz"],
    "pad": ["pad", "colchón", "colchon", "ambient", "ambiente"], "supersaw": ["supersaw", "saw", "trance"],
    "future_bass": ["future", "fb", "chord"], "riddim": ["riddim"], "dubstep": ["dubstep", "screech"],
    "growl": ["growl", "gruñido"], "wobble": ["wobble", "wob"], "reese": ["reese", "neuro", "dnb"],
    "sub_bass": ["sub", "808", "bajo"], "arpegio": ["arp", "arpegio", "arpeggio", "seq", "sequence"],
    "piano": ["piano", "keys", "rhodes", "ep"], "guitarra": ["guitar", "guitarra", "gtr"],
    "cuerdas": ["strings", "cuerdas", "violin", "orchestra"], "campanas": ["bell", "bells", "campana", "glock", "mallet"],
    "fx": ["fx", "efecto", "sfx", "texture"], "riser": ["riser", "sweep", "uplifter", "build"],
    "impacto": ["impact", "impacto", "hit", "boom", "downlifter"],
    "percusion": ["drum", "perc", "kick", "snare", "hat", "percusión", "percusion", "clap"],
}


def carpetas_vital_por_defecto() -> list[Path]:
    home = Path.home()
    c = [home / "Documents" / "Vital", home / "Music" / "Vital", home / ".local" / "share" / "vital",
         Path(os.environ.get("APPDATA", home)) / "vital"]
    return [p for p in c if p.exists()]


class Biblioteca:
    def __init__(self, raiz: Path, proyectos: Path):
        self.raiz = Path(raiz)
        self.raiz.mkdir(parents=True, exist_ok=True)
        self.proyectos = Path(proyectos)
        self.cfg_f = self.raiz / "ajustes.json"
        self.cfg = json.loads(self.cfg_f.read_text()) if self.cfg_f.exists() else {"carpetas": [], "vital": [], "freesound_clave": ""}
        self.items: list[dict] = []
        self.X = np.zeros((0, 0), np.float32)
        self.estado = {"indexando": False, "hechos": 0, "total": 0, "mensaje": ""}
        self._cargar()

    # ------------------------------------------------------------- persistencia
    def _cargar(self):
        if (self.raiz / "indice.json").exists() and (self.raiz / "indice.npz").exists():
            self.items = json.loads((self.raiz / "indice.json").read_text())
            self.X = np.load(self.raiz / "indice.npz")["X"]
            if len(self.items) != len(self.X):
                self.items, self.X = [], np.zeros((0, 0), np.float32)

    def _guardar(self):
        (self.raiz / "indice.json").write_text(json.dumps(self.items, ensure_ascii=False))
        np.savez_compressed(self.raiz / "indice.npz", X=self.X)

    def guardar_ajustes(self, **k):
        self.cfg.update({a: b for a, b in k.items() if b is not None})
        self.cfg_f.write_text(json.dumps(self.cfg, ensure_ascii=False, indent=1))

    def favoritos(self) -> list:
        f = self.raiz / "favoritos.json"
        return json.loads(f.read_text()) if f.exists() else []

    def marcar_favorito(self, iid: str, si: bool = True) -> list:
        fav = [x for x in self.favoritos() if x != iid]
        if si:
            fav.append(iid)
        (self.raiz / "favoritos.json").write_text(json.dumps(fav))
        return fav

    # ------------------------------------------------------------- indexado
    def fuentes(self) -> list[dict]:
        """Lista de lo que se puede indexar ahora."""
        res = []
        for c in sorted(self.proyectos.iterdir()) if self.proyectos.exists() else []:
            si = c / "salida" / "sonidos" / "sonidos.json"
            if c.name.startswith("_") or not si.exists():
                continue
            meta = json.loads((c / "proyecto.json").read_text()) if (c / "proyecto.json").exists() else {}
            for ent in json.loads(si.read_text())["pistas"]:
                for m in ent["muestras"]:
                    ruta = c / "salida" / "sonidos" / m["archivo"]
                    if ruta.exists():
                        res.append({"tipo": "proyecto", "ruta": str(ruta),
                                    "nombre": f"{meta.get('nombre', c.name)} · {ent['nombre']} · {Path(m['archivo']).stem}",
                                    "nota": m.get("raiz")})
        for carpeta in self.cfg.get("carpetas", []):
            for ruta in Path(carpeta).rglob("*"):
                if ruta.suffix.lower() in EXT_AUDIO and ruta.is_file() and ruta.stat().st_size < 60e6:
                    res.append({"tipo": "carpeta", "ruta": str(ruta), "nombre": ruta.stem,
                                "carpeta": ruta.parent.name})
        for carpeta in self.cfg.get("vital") or [str(p) for p in carpetas_vital_por_defecto()]:
            for ruta in Path(carpeta).rglob("*.vital"):
                res.append({"tipo": "vital", "ruta": str(ruta), "nombre": ruta.stem, "carpeta": ruta.parent.name})
        return res

    def indexar(self, progreso=None, max_seg_por_archivo: float = 6.0):
        """Indexa lo nuevo o cambiado (por ruta y fecha). Se puede llamar en un hilo."""
        import librosa
        if self.estado["indexando"]:
            return
        self.estado.update(indexando=True, hechos=0, mensaje="Buscando archivos…")
        try:
            fuentes = self.fuentes()
            viejos = {it["id"]: (it, self.X[k]) for k, it in enumerate(self.items)}
            nuevos_items, nuevos_X = [], []
            vital = None
            self.estado["total"] = len(fuentes)
            for k, f in enumerate(fuentes):
                ruta = Path(f["ruta"])
                try:
                    mtime = ruta.stat().st_mtime
                except OSError:
                    continue
                iid = hashlib.sha1(f"{f['ruta']}|{mtime}".encode()).hexdigest()[:16]
                if iid in viejos:
                    it, x = viejos[iid]
                    nuevos_items.append(it)
                    nuevos_X.append(x)
                    continue
                it = {**f, "id": iid, "mtime": mtime}
                audio = None
                if f["tipo"] == "vital":
                    try:
                        d = json.loads(ruta.read_text(errors="ignore"))
                        it.update(autor=d.get("author", ""), estilo=d.get("preset_style", ""), comentario=str(d.get("comments", ""))[:200])
                        if vital is None:
                            from .vital_render import Vital
                            try:
                                vital = Vital()
                            except Exception:   # noqa: BLE001  sin Vital: solo texto
                                vital = False
                        if vital:
                            vital.cargar_preset(d)
                            audio = vital.render([(0.0, 1.5, 48, 0.8)], I.SR, cola=0.5)
                            import soundfile as sf
                            (self.raiz / "previas").mkdir(exist_ok=True)
                            sf.write(str(self.raiz / "previas" / f"{iid}.wav"), audio.T, I.SR)
                            it["previa"] = f"previas/{iid}.wav"
                    except Exception:  # noqa: BLE001
                        pass
                else:
                    try:
                        y, _ = librosa.load(str(ruta), sr=I.SR, mono=False, duration=max_seg_por_archivo)
                        audio = np.stack([y, y]) if y.ndim == 1 else y[:2]
                    except Exception:  # noqa: BLE001
                        audio = None
                x = None
                if audio is not None and np.abs(audio).max() > 1e-4:
                    try:
                        x = I.rasgos(audio, I.SR)
                        it["sonido"] = True
                        if I.disponible():
                            it["categorias"] = I.clasificar(audio, I.SR)[:3]
                    except Exception as e:  # noqa: BLE001  un archivo raro no detiene el indexado
                        it["error"] = str(e)[:100]
                        x = None
                if x is None:
                    x = np.zeros(nuevos_X[0].shape if nuevos_X else (175,), np.float32)
                    it["sonido"] = False
                nuevos_items.append(it)
                nuevos_X.append(x)
                self.estado.update(hechos=k + 1, mensaje=f"Indexando {k + 1}/{len(fuentes)}: {f['nombre'][:60]}")
                if progreso:
                    progreso((k + 1) / max(1, len(fuentes)), self.estado["mensaje"])
            self.items = nuevos_items
            self.X = np.stack(nuevos_X).astype(np.float32) if nuevos_X else np.zeros((0, 0), np.float32)
            self._guardar()
            self.estado["mensaje"] = f"{len(self.items)} sonidos en la biblioteca"
        finally:
            self.estado["indexando"] = False

    def indexar_en_segundo_plano(self):
        threading.Thread(target=self.indexar, daemon=True).start()

    # ------------------------------------------------------------- búsqueda
    def _norm(self):
        con = np.array([it.get("sonido", False) for it in self.items])
        if not con.any():
            return None, None, con
        mu = self.X[con].mean(0)
        sd = self.X[con].std(0) + 1e-6
        return mu, sd, con

    def buscar(self, audio: np.ndarray | None = None, sr: int = I.SR, texto: str = "", categoria: str = "",
               tipo: str = "", limite: int = 20) -> dict:
        n = len(self.items)
        if not n:
            return {"resultados": [], "consulta": {}}
        puntos = np.zeros(n)
        consulta = {}
        if audio is not None:
            mu, sd, con = self._norm()
            q = I.rasgos(audio, sr)
            if mu is not None:
                Z = (self.X - mu) / sd
                zq = (q - mu) / sd
                cos = (Z @ zq) / (np.linalg.norm(Z, axis=1) * np.linalg.norm(zq) + 1e-9)
                puntos += np.where(con, (cos + 1) / 2, 0)
            if I.disponible():
                consulta["categorias"] = I.clasificar(audio, sr)[:3]
        if texto.strip():
            palabras = [w for w in re.split(r"\W+", texto.lower()) if len(w) > 1]
            clases_txt = {c for c, sins in SINONIMOS.items() for w in palabras for s in sins if w == s or (len(w) > 3 and s.startswith(w))}
            consulta["clases_texto"] = sorted(clases_txt)
            textos = [" ".join(str(it.get(c, "")) for c in ("nombre", "carpeta", "autor", "estilo", "comentario", "ruta")).lower()
                      for it in self.items]
            # cada palabra pesa más cuanto más rara es en la biblioteca (IDF): «reese» > «bass»
            idf = {w: np.log((n + 1) / (1 + sum(w in t for t in textos))) + 1 for w in palabras}
            suma_idf = sum(idf.values()) or 1
            for k, it in enumerate(self.items):
                hay = textos[k]
                tp = sum(idf[w] for w in palabras if w in hay) / suma_idf
                cats = {c for c, _ in it.get("categorias", [])}
                tp += 0.6 * bool(clases_txt & cats)
                puntos[k] += tp * (0.5 if audio is not None else 1.0)
        mask = np.ones(n, bool)
        if categoria:
            mask &= np.array([any(c == categoria and p >= 0.15 for c, p in it.get("categorias", [])) for it in self.items])
        if tipo:
            mask &= np.array([it["tipo"] == tipo for it in self.items])
        if audio is None and not texto.strip():
            puntos = np.array([max([p for c, p in it.get("categorias", []) if c == categoria] or [0.5]) for it in self.items])
        puntos = np.where(mask, puntos, -1)
        orden = [i for i in np.argsort(-puntos) if puntos[i] > 0][:limite]
        fav = set(self.favoritos())
        res = [{**{k: v for k, v in self.items[i].items() if k != "mtime"}, "puntuacion": round(float(puntos[i]), 3),
                "favorito": self.items[i]["id"] in fav} for i in orden]
        return {"resultados": res, "consulta": consulta}

    def corregir_categoria(self, iid: str, clase: str) -> dict | None:
        """Tu corrección manda en la búsqueda desde ya (y el Centro de aprendizaje la usa para reentrenar)."""
        it = self.item(iid)
        if not it:
            return None
        it["categorias"] = [[clase, 1.0]] + [[c, p] for c, p in it.get("categorias", []) if c != clase][:2]
        it["categoria_tuya"] = clase
        self._guardar()
        return it

    def audio_de(self, iid: str) -> Path | None:
        it = self.item(iid)
        if not it:
            return None
        if it["tipo"] == "vital":
            return self.raiz / it["previa"] if it.get("previa") else None
        return Path(it["ruta"])

    def item(self, iid: str) -> dict | None:
        return next((it for it in self.items if it["id"] == iid), None)


# ----------------------------------------------------------------------------- Freesound (opcional)
def freesound(texto: str, clave: str, limite: int = 15) -> list:
    """Búsqueda de texto en la API v2 de Freesound (https://freesound.org/docs/api/). Necesita tu clave."""
    import urllib.parse
    import urllib.request
    q = urllib.parse.urlencode({"query": texto, "token": clave, "page_size": limite,
                                "fields": "id,name,username,license,previews,duration,tags"})
    with urllib.request.urlopen(f"https://freesound.org/apiv2/search/text/?{q}", timeout=15) as r:
        d = json.loads(r.read().decode())
    return [{"tipo": "freesound", "id": f"fs{x['id']}", "nombre": x["name"], "autor": x.get("username"),
             "licencia": x.get("license"), "url": x.get("previews", {}).get("preview-hq-mp3"),
             "pagina": f"https://freesound.org/s/{x['id']}/", "duracion": x.get("duration")} for x in d.get("results", [])]
