"""
musica/dataset.py - Biblioteca de ejemplos musicales para entrenar.

Importar NO es entrenar: aquí solo se reúnen, analizan, limpian y reparten los ejemplos. El entrenamiento real
está en musica/entrenamiento.py y usa la partición "entreno"; "validacion" decide cuándo parar y qué checkpoint
guardar; "prueba" solo se usa para el informe final.

Cada ejemplo:
  - MIDI solo, audio solo (se transcribe, con su confianza) o PAR MIDI + audio (mismo nombre en la misma carpeta;
    el par sirve para aprender la relación nota <-> sonido, ver musica/sincronia.py).
  - se analiza (tonalidad, escala, tempo, compás, instrumentos/roles, compases) y se clasifica por género
    (etiqueta del usuario o nombre de la carpeta), instrumento, BPM y tonalidad.
  - duplicados: huella exacta (mismas notas en la misma rejilla) y huella transpuesta (igual salvo transporte).
  - limpieza: se descartan (con motivo) archivos rotos, vacíos, demasiado cortos, con tempo absurdo, etc.
  - partición determinista por huella transpuesta: una canción y sus transportes caen siempre en la misma.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import threading
import time
from collections import Counter
from pathlib import Path

import numpy as np

from . import analisis as A
from .pieza import TICKS, Pieza, Pista, cargar_midi, cargar_pop909, rol_de

EXT_MIDI = {".mid", ".midi"}
EXT_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aiff", ".aif"}
GENEROS = {
    "pop": ["pop"], "rock": ["rock", "metal", "punk"], "edm": ["edm", "electro", "dance", "festival"],
    "house": ["house", "deep house", "tech house"], "techno": ["techno", "trance"], "trap": ["trap", "drill"],
    "hiphop": ["hiphop", "hip hop", "hip-hop", "rap", "boom bap"], "reggaeton": ["reggaeton", "dembow", "latin"],
    "lofi": ["lofi", "lo-fi", "chill"], "jazz": ["jazz", "swing", "bossa"], "funk": ["funk", "soul", "disco"],
    "rnb": ["rnb", "r&b"], "dnb": ["dnb", "drum and bass", "jungle"], "dubstep": ["dubstep", "riddim", "brostep"],
    "ambient": ["ambient", "cine", "cinematic", "film"], "clasica": ["clasica", "classical", "barroco", "bach", "chorale"],
    "folk": ["folk", "celtic", "irish", "country"], "afro": ["afro", "afrobeat", "latin"],
}


def genero_de(texto: str) -> str:
    t = texto.lower()
    for g, sin in GENEROS.items():
        if any(re.search(rf"(^|[^a-z]){re.escape(s)}([^a-z]|$)", t) for s in sin):
            return g
    return "sin_genero"


def bpm_rango(bpm: float) -> str:
    for lo, hi in ((0, 80), (80, 100), (100, 120), (120, 135), (135, 155), (155, 999)):
        if lo <= bpm < hi:
            return f"{lo}-{hi if hi < 999 else '+'}"
    return "?"


def huellas(pz: Pieza) -> tuple[str, str]:
    """(exacta, transpuesta). En segundos redondeados a 20 ms desde la primera nota (no depende de la rejilla de
    pulsos con que se leyó el archivo); la transpuesta resta la nota más grave. Sin notas de altura: la batería."""
    ns = [n for _, n in pz.notas()] or [n for _, n in pz.notas(True)]
    if not ns:
        return "vacio", "vacio"
    t0 = min(n[0] for n in ns)
    filas = sorted((int(round((n[0] - t0) / 0.02)), int(round((n[1] - n[0]) / 0.02)), int(n[2])) for n in ns)
    base = min(f[2] for f in filas)
    ex = hashlib.sha1(str(filas).encode()).hexdigest()[:16]
    tr = hashlib.sha1(str([(a, d, p - base) for a, d, p in filas]).encode()).hexdigest()[:16]
    return ex, tr


def particion(h: str) -> str:
    x = int(h[:8], 16) % 100
    return "entreno" if x < 80 else ("validacion" if x < 90 else "prueba")


def validar(pz: Pieza) -> str | None:
    """Motivo de descarte, o None si el ejemplo sirve."""
    ns = [n for _, n in pz.notas(True)]
    if not ns:
        return "sin notas"
    if pz.n_compases() < 2:
        return "demasiado corto (menos de 2 compases)"
    if not 30 <= pz.tempo <= 300:
        return f"tempo fuera de rango ({pz.tempo:.0f} BPM)"
    alt = np.array([n[2] for n in ns])
    if alt.min() < 0 or alt.max() > 127:
        return "alturas imposibles"
    mel = [n for _, n in pz.notas()]
    if len(mel) >= 20 and Counter(n[2] for n in mel).most_common(1)[0][1] / len(mel) > 0.95:
        return "casi todas las notas iguales"
    largas = [n for n in ns if pz.a_pulsos(n[1]) - pz.a_pulsos(n[0]) > 64]
    if len(largas) > 0.2 * len(ns):
        return "notas de duración anómala"
    return None


class Dataset:
    def __init__(self, raiz: Path):
        self.raiz = Path(raiz)
        (self.raiz / "piezas").mkdir(parents=True, exist_ok=True)
        (self.raiz / "archivos").mkdir(exist_ok=True)
        self.cerrojo = threading.Lock()
        self.estado = {"importando": False, "hechos": 0, "total": 0, "mensaje": ""}
        f = self.raiz / "indice.json"
        self.items: dict = json.loads(f.read_text()) if f.exists() else {}

    def _guardar(self):
        tmp = self.raiz / "indice.json.tmp"
        tmp.write_text(json.dumps(self.items, ensure_ascii=False))
        tmp.replace(self.raiz / "indice.json")

    def pieza(self, iid: str) -> Pieza:
        return Pieza.desde_dict(json.loads((self.raiz / "piezas" / f"{iid}.json").read_text()))

    # ------------------------------------------------------------------ alta de un ejemplo
    def _alta(self, pz: Pieza, tipo: str, genero: str, etiquetas: list, rutas: dict, licencia: str = "",
              confianza: float = 1.0, extra: dict | None = None) -> dict:
        motivo = validar(pz)
        ex, tr = huellas(pz)
        iid = ex
        ya = self.items.get(iid)
        if ya:
            return {**ya, "duplicado_de": iid}
        dup_tr = next((k for k, v in self.items.items() if v.get("huella_t") == tr and v["estado"] == "ok"), None)
        info = {"id": iid, "nombre": pz.nombre, "tipo": tipo, "genero": genero, "etiquetas": etiquetas, "rutas": rutas,
                "licencia": licencia, "confianza": round(float(confianza), 3), "huella": ex, "huella_t": tr,
                "particion": particion(tr), "creado": time.time(), **(extra or {})}
        if motivo:
            info.update(estado="descartado", motivo=motivo)
        elif dup_tr:
            info.update(estado="duplicado", motivo=f"igual (transpuesto) que {self.items[dup_tr]['nombre']}", duplicado_de=dup_tr)
        else:
            info["estado"] = "ok"
        if not motivo:
            con_altura = any(True for _ in pz.notas())
            ton = A.analizar_tonalidad(pz) if con_altura else {"nombre": None, "tonica": None, "modo": None,
                                                                "escala": None, "confianza": None}
            roles = Counter(p.rol for p in pz.pistas)
            info.update(tempo=round(pz.tempo, 1), bpm=bpm_rango(pz.tempo), compas=f"{pz.numerador}/4",
                        compases=pz.n_compases(), tonalidad=ton["nombre"], tonica=ton["tonica"], modo=ton["modo"],
                        escala=ton["escala"], conf_tonalidad=ton["confianza"], roles=dict(roles),
                        instrumentos=[{"nombre": p.nombre, "rol": p.rol, "programa": p.programa, "bateria": p.bateria,
                                       "notas": len(p.notas)} for p in pz.pistas],
                        notas=sum(len(p.notas) for p in pz.pistas))
            (self.raiz / "piezas" / f"{iid}.json").write_text(json.dumps(pz.dict()))
        with self.cerrojo:
            self.items[iid] = info
            self._guardar()
        return info

    # ------------------------------------------------------------------ importadores
    def importar_archivos(self, rutas: list, genero: str = "", etiquetas: list | None = None, copiar: bool = True,
                          transcribir: str = "instrumento") -> list:
        """MIDI y audio sueltos o carpetas (recursivo). Audio + MIDI con el mismo nombre = par sincronizado."""
        archivos = []
        for r in rutas:
            r = Path(r)
            archivos += [x for x in r.rglob("*") if x.suffix.lower() in EXT_MIDI | EXT_AUDIO] if r.is_dir() else [r]
        grupos: dict = {}
        for f in archivos:
            grupos.setdefault((str(f.parent), f.stem.lower()), {}).setdefault(
                "midi" if f.suffix.lower() in EXT_MIDI else "audio", f)
        self.estado.update(importando=True, hechos=0, total=len(grupos), mensaje="Importando…")
        res = []
        try:
            for k, ((carpeta, _), g) in enumerate(sorted(grupos.items())):
                gen = genero or genero_de(f"{carpeta} {next(iter(g.values())).stem}")
                self.estado.update(hechos=k, mensaje=f"Analizando {next(iter(g.values())).name}")
                try:
                    res.append(self._importar_grupo(g, gen, etiquetas or [], copiar, transcribir))
                except Exception as e:   # noqa: BLE001 - un archivo roto no detiene la importación
                    arch = next(iter(g.values()))
                    iid = "roto_" + hashlib.sha1(str(arch).encode()).hexdigest()[:12]
                    info = {"id": iid, "nombre": arch.name, "tipo": "?", "genero": gen, "etiquetas": etiquetas or [],
                            "rutas": {k: str(v) for k, v in g.items()}, "estado": "descartado", "particion": "-",
                            "motivo": f"no se pudo leer ({type(e).__name__}: {str(e)[:100]})", "creado": time.time()}
                    with self.cerrojo:
                        self.items[iid] = info
                        self._guardar()
                    res.append(info)
        finally:
            self.estado.update(importando=False, hechos=len(grupos), mensaje=f"{len(res)} ejemplos procesados")
        return res

    def _importar_grupo(self, g: dict, genero: str, etiquetas: list, copiar: bool, transcribir: str) -> dict:
        rutas = {}
        if copiar:
            dest = self.raiz / "archivos"
            for k, f in g.items():
                h = hashlib.sha1(f.read_bytes()).hexdigest()[:10]
                d = dest / f"{h}_{f.name}"
                if not d.exists():
                    shutil.copy(f, d)
                rutas[k] = str(d)
        else:
            rutas = {k: str(f) for k, f in g.items()}
        if "midi" in g:
            pz = cargar_midi(Path(rutas["midi"]), g["midi"].stem)
            tipo = "par" if "audio" in g else "midi"
            return self._alta(pz, tipo, genero, etiquetas, rutas, confianza=1.0)
        from . import transcripcion
        nombre = g["audio"].stem
        if transcribir == "cancion":
            pz, info = transcripcion.transcribir_cancion(Path(rutas["audio"]), nombre)
        else:
            pz, info = transcripcion.transcribir_instrumento(Path(rutas["audio"]), nombre)
        info.pop("confianza_notas", None)
        return self._alta(pz, "audio", genero, etiquetas, rutas, confianza=info.get("confianza") or 0.0,
                          extra={"transcripcion": info})

    def importar_pop909(self, carpeta: Path, limite: int | None = None) -> int:
        dirs = sorted(d for d in Path(carpeta).iterdir() if d.is_dir() and (d / f"{d.name}.mid").exists())[:limite]
        n = 0
        self.estado.update(importando=True, total=len(dirs), hechos=0)
        try:
            for k, d in enumerate(dirs):
                self.estado.update(hechos=k, mensaje=f"POP909 {d.name}")
                pz = cargar_pop909(d)
                info = self._alta(pz, "midi", "pop", ["POP909"], {"midi": str(d / f"{d.name}.mid")},
                                  "MIT · POP909 (Wang et al., ISMIR 2020)", extra={"anotado": True})
                n += info.get("estado") == "ok"
        finally:
            self.estado["importando"] = False
        return n

    def importar_groove(self, carpeta: Path, limite: int | None = None) -> int:
        """Groove MIDI Dataset (Magenta, CC BY 4.0): batería humana con estilo y BPM."""
        import csv
        carpeta = Path(carpeta)
        info_csv = next(carpeta.rglob("info.csv"))
        filas = list(csv.DictReader(info_csv.open()))
        filas = [f for f in filas if f["beat_type"] == "beat" and f["time_signature"] == "4-4"][:limite]
        n = 0
        for f in filas:
            ruta = info_csv.parent / f["midi_filename"]
            pz = cargar_midi(ruta, f"{f['style']} {f['bpm']}")
            for p in pz.pistas:
                p.bateria, p.rol = True, "percusion"
            estilo = f["style"].split("/")[0]
            gen = {"hiphop": "hiphop", "funk": "funk", "rock": "rock", "jazz": "jazz", "latin": "afro", "soul": "funk",
                   "pop": "pop", "reggae": "afro", "afrobeat": "afro", "dance": "edm", "punk": "rock", "gospel": "funk",
                   "neworleans": "jazz", "blues": "rock", "country": "folk", "afrocuban": "afro"}.get(estilo, "sin_genero")
            info = self._alta(pz, "midi", gen, ["Groove", estilo], {"midi": str(ruta)},
                              "CC BY 4.0 · Groove MIDI Dataset (Gillick et al., Magenta)")
            n += info.get("estado") == "ok"
        return n

    def importar_music21(self, colecciones=("essenFolksong", "ryansMammoth", "oneills1850", "bach"),
                         limite: int | None = None) -> int:
        """Corpus de music21 (obras de dominio público): melodías folk y corales."""
        from music21 import corpus
        n = 0
        rutas = [p for p in corpus.getCorePaths() if any(f"/{c}/" in str(p) for c in colecciones)]
        for r in rutas:
            try:
                obra = corpus.parse(r)
            except Exception:   # noqa: BLE001
                continue
            obras = list(obra.scores) if hasattr(obra, "scores") else [obra]
            for k, sc in enumerate(obras):
                pz = pieza_de_music21(sc, f"{Path(str(r)).stem} {k + 1}" if len(obras) > 1 else Path(str(r)).stem)
                if pz is None:
                    continue
                col = next(c for c in colecciones if f"/{c}/" in str(r))
                info = self._alta(pz, "midi", "clasica" if col == "bach" else "folk", ["music21", col], {"music21": str(r)},
                                  "Dominio público · corpus de music21")
                n += info.get("estado") == "ok"
                if limite and n >= limite:
                    return n
        return n

    # ------------------------------------------------------------------ gestión
    def quitar(self, iid: str):
        with self.cerrojo:
            self.items.pop(iid, None)
            (self.raiz / "piezas" / f"{iid}.json").unlink(missing_ok=True)
            self._guardar()

    def etiquetar(self, iid: str, genero: str | None = None, etiquetas: list | None = None):
        with self.cerrojo:
            it = self.items[iid]
            if genero:
                it["genero"] = genero
            if etiquetas is not None:
                it["etiquetas"] = etiquetas
            self._guardar()

    def lista(self, estado: str = "ok", **filtro) -> list:
        out = []
        for it in self.items.values():
            if estado and it["estado"] != estado:
                continue
            if any(v and it.get(k) != v for k, v in filtro.items()):
                continue
            out.append(it)
        return sorted(out, key=lambda x: x["nombre"])

    def estadisticas(self) -> dict:
        ok = self.lista()
        cuenta = lambda k: dict(Counter(str(it.get(k)) for it in ok).most_common())
        roles = Counter()
        for it in ok:
            roles.update(it.get("roles", {}).keys())
        return {"total": len(self.items), "ok": len(ok),
                "descartados": sum(1 for v in self.items.values() if v["estado"] == "descartado"),
                "duplicados": sum(1 for v in self.items.values() if v["estado"] == "duplicado"),
                "por_genero": cuenta("genero"), "por_bpm": cuenta("bpm"), "por_tonalidad": cuenta("tonalidad"),
                "por_particion": cuenta("particion"), "por_tipo": cuenta("tipo"), "por_rol": dict(roles.most_common()),
                "compases": int(sum(it.get("compases", 0) for it in ok)), "notas": int(sum(it.get("notas", 0) for it in ok))}


def pieza_de_music21(sc, nombre: str) -> Pieza | None:
    """Partitura de music21 -> Pieza (negra = 1 pulso a 100 BPM; con cifrados como acordes anotados)."""
    from music21 import harmony, meter
    tempo = 100.0
    seg = 60.0 / tempo
    pistas = []
    for k, parte in enumerate(sc.parts):
        ns = []
        for x in parte.flatten().notes:
            if isinstance(x, harmony.ChordSymbol):
                continue
            ini, dur = float(x.offset), float(x.quarterLength)
            if dur <= 0:
                continue
            for p in (x.pitches if x.isChord else [x.pitch]):
                ns.append([round(ini * seg, 4), round((ini + dur) * seg, 4), int(p.midi), 90])
        if ns:
            nom = parte.partName or f"Voz {k + 1}"
            pistas.append(Pista(nom, sorted(ns), 0, False, rol_de(nom, ns)))
    if not pistas:
        return None
    ts = sc.recurse().getElementsByClass(meter.TimeSignature).first()
    num = ts.numerator if ts and ts.denominator == 4 else (ts.numerator // 3 if ts and ts.denominator == 8 and ts.numerator % 3 == 0 else 4)
    fin = max(n[1] for p in pistas for n in p.notas)
    pulsos = np.arange(0, fin / seg + 2) * seg
    if ts and ts.denominator == 8 and ts.numerator % 3 == 0:
        pulsos = np.arange(0, fin / (seg * 1.5) + 2) * seg * 1.5
    # anacrusa: el primer compás puede estar incompleto
    primer = 0
    m1 = sc.parts[0].getElementsByClass("Measure").first() if sc.parts else None
    if m1 is not None and getattr(m1, "paddingLeft", 0):
        primer = int(round((num - m1.paddingLeft) % num)) if num else 0
    if len(pistas) == 1:
        pistas[0].rol = "melodia"
    acs = []
    from .teoria import clase
    simb = list(sc.recurse().getElementsByClass(harmony.ChordSymbol))
    for a, b in zip(simb, simb[1:] + [None]):
        try:
            r = clase(a.root().name.replace("-", "b"))
            cal = "min" if a.quality == "minor" else ("dim" if a.quality == "diminished" else "maj")
            ini = float(a.getOffsetInHierarchy(sc)) * seg
            fin_a = float(b.getOffsetInHierarchy(sc)) * seg if b is not None else fin
            acs.append([ini, fin_a, r, cal])
        except Exception:   # noqa: BLE001
            continue
    pz = Pieza(pistas, pulsos, int(num or 4), primer, nombre, "music21")
    if acs:
        pz.anotaciones["acordes"] = acs
    return pz
