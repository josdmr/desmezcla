#!/usr/bin/env python3
"""
asistente.py - AI Music Assistant de AI MIDI Studio.

Convierte instrucciones musicales (español o inglés) en OPERACIONES ESTRUCTURADAS sobre las notas:

  escala        ajustar las notas a una tonalidad/escala ("ajusta las notas a F minor")
  bajo_acordes  que el bajo toque notas de cada acorde ("haz que el bajo siga los acordes")
  segunda_voz   crear una segunda melodía en terceras/sextas dentro de la tonalidad
  simplificar   quitar adornos y notas muy cortas, una sola nota a la vez
  duplicados    quitar notas repetidas (misma tecla solapada o en dos pistas)
  bateria       mejorar el patrón de batería: rejilla, golpes dobles y acentos
  progresion    crear una pista de acordes (los detectados o los que digas: "Am F C G")
  ritmo         staccato, legato, swing, cuantizar, doble o mitad de duración
  transponer    subir/bajar semitonos u octavas
  dinamica      más o menos fuerza, o igualarla

Cada instrucción produce una PROPUESTA (no toca nada): se ve antes de aplicarla. Al aplicarla se guarda
como versión editada y se apila en un historial; el MIDI original y el corregido nunca se modifican,
y cualquier paso se puede deshacer.

Funciona sin internet: el intérprete reconoce verbos, instrumentos, partes de la canción, tonalidades y
números. Si no entiende algo, lo dice en vez de inventar.
"""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

import numpy as np

NOTAS = {"c": 0, "do": 0, "d": 2, "re": 2, "e": 4, "mi": 4, "f": 5, "fa": 5, "g": 7, "sol": 7, "a": 9, "la": 9,
         "b": 11, "si": 11}
NOMBRES = ["Do", "Do♯", "Re", "Mi♭", "Mi", "Fa", "Fa♯", "Sol", "La♭", "La", "Si♭", "Si"]
ESCALAS = {"mayor": [0, 2, 4, 5, 7, 9, 11], "menor": [0, 2, 3, 5, 7, 8, 10], "armonica": [0, 2, 3, 5, 7, 8, 11],
           "dorica": [0, 2, 3, 5, 7, 9, 10], "frigia": [0, 1, 3, 5, 7, 8, 10], "mixolidia": [0, 2, 4, 5, 7, 9, 10],
           "pentatonica": [0, 2, 4, 7, 9], "pentatonica menor": [0, 3, 5, 7, 10], "blues": [0, 3, 5, 6, 7, 10]}
PAPELES = {"bajo": ["bajo", "bass", "808", "sub"], "voz": ["voz", "vocal", "voice", "cantante"],
           "melodia": ["melodía", "melodia", "melody", "lead", "principal"],
           "acordes": ["acordes", "chords", "pad", "acompañamiento"], "arpegio": ["arpegio", "arp", "guitarra", "guitar", "rítmica"],
           "piano": ["piano", "teclado", "keys"], "bateria": ["batería", "bateria", "drums", "drum", "percusión", "beat"]}


# ----------------------------------------------------------------------------- contexto musical
class Contexto:
    def __init__(self, pistas, tempo, tonalidad=None, acordes=None, secciones=None, compases=None):
        self.pistas = pistas
        self.tempo = float(tempo)
        self.beat = 60.0 / self.tempo
        self.tonalidad = tonalidad or {}
        self.acordes = acordes or []
        self.secciones = secciones or []
        self.origen = (compases[0] % self.beat) if compases else 0.0

    def escala(self):
        t = self.tonalidad
        if not t:
            return None, None
        modo = "menor" if t.get("modo") == "menor" else "mayor"
        return int(t["tonica"]), modo

    def acorde_en(self, t):
        for a in self.acordes:
            if a["inicio"] <= t < a["fin"]:
                return set(a.get("tonos") or [])
        return set()

    def pistas_de(self, papel):
        res = []
        for i, p in enumerate(self.pistas):
            nom = (p.get("nombre") or "").lower()
            pap = p.get("papel") or ""
            if papel == "bateria" and p.get("bateria"):
                res.append(i)
            elif not p.get("bateria") and (pap == papel or any(w in nom for w in PAPELES.get(papel, [papel]))
                                           or (papel == "bajo" and p.get("stem", "").startswith("bass"))
                                           or (papel == "voz" and p.get("stem", "").startswith("vocals"))):
                res.append(i)
        return res

    def melodia_principal(self):
        for papel in ("voz", "melodia"):
            r = self.pistas_de(papel)
            if r:
                return r[0]
        mel = [i for i, p in enumerate(self.pistas) if not p.get("bateria") and p["notas"]]
        return max(mel, key=lambda i: np.mean([n[2] for n in self.pistas[i]["notas"]])) if mel else None


def _clase_en_escala(pc, tonica, intervalos):
    return (pc - tonica) % 12 in intervalos


def _mas_cercana(p, permitido):
    """Tecla más cercana a p cuya clase está en `permitido` (empate: hacia abajo)."""
    if p % 12 in permitido:
        return p
    for d in range(1, 7):
        if (p - d) % 12 in permitido:
            return p - d
        if (p + d) % 12 in permitido:
            return p + d
    return p


def _en_tramo(n, tramos):
    return not tramos or any(a - 0.02 <= n[0] < b - 0.02 for a, b in tramos)


# ----------------------------------------------------------------------------- operaciones
def op_escala(ctx, pistas, objetivo, tramos, tonica=None, modo=None, **_):
    if tonica is None:
        tonica, modo = ctx.escala()
        if tonica is None:
            return "No sé la tonalidad de la canción: dímela (por ejemplo «ajusta a La menor»).", 0
    intervalos = ESCALAS.get(modo or "mayor", ESCALAS["mayor"])
    permitido = {(tonica + i) % 12 for i in intervalos}
    cambios = 0
    for i in objetivo:
        if pistas[i].get("bateria"):
            continue
        for n in pistas[i]["notas"]:
            if _en_tramo(n, tramos) and n[2] % 12 not in permitido:
                n[2] = _mas_cercana(n[2], permitido)
                cambios += 1
    return f"{cambios} notas llevadas a la escala de {NOMBRES[tonica]} {modo}.", cambios


def op_bajo_acordes(ctx, pistas, objetivo, tramos, **_):
    if not ctx.acordes:
        return "No hay acordes detectados en esta canción.", 0
    cambios = 0
    for i in objetivo:
        for n in pistas[i]["notas"]:
            if not _en_tramo(n, tramos):
                continue
            ac = ctx.acorde_en(n[0] + 0.01)
            if not ac:
                continue
            # en tiempo fuerte, preferir la fundamental (la primera nota del acorde detectado)
            fuerte = abs(((n[0] - ctx.origen) / ctx.beat) - round((n[0] - ctx.origen) / ctx.beat)) < 0.15
            nueva = _mas_cercana(n[2], ac)
            if fuerte:
                a = next((x for x in ctx.acordes if x["inicio"] <= n[0] + 0.01 < x["fin"]), None)
                if a and a.get("tonos"):
                    raiz = _raiz(a)
                    if raiz is not None:
                        cand = _mas_cercana(n[2], {raiz})
                        if abs(cand - n[2]) <= 5:
                            nueva = cand
            if nueva != n[2]:
                n[2] = nueva
                cambios += 1
    return f"{cambios} notas del bajo ahora son notas del acorde (la fundamental en los tiempos fuertes).", cambios


def _raiz(acorde):
    nombre = acorde.get("nombre", "")
    m = re.match(r"(Do|Re|Mi|Fa|Sol|La|Si)([♯♭#b]?)", nombre)
    if not m:
        return None
    pc = NOTAS[m.group(1).lower()] + {"♯": 1, "#": 1, "♭": -1, "b": -1}.get(m.group(2), 0)
    return pc % 12


def op_segunda_voz(ctx, pistas, objetivo, tramos, intervalo="tercera", direccion="arriba", **_):
    tonica, modo = ctx.escala()
    if tonica is None:
        return "No sé la tonalidad de la canción para armonizar.", 0
    base = objetivo[0] if objetivo else ctx.melodia_principal()
    if base is None:
        return "No encontré una melodía que armonizar.", 0
    escala = sorted((tonica + i) % 12 for i in ESCALAS[modo])
    grados = {"tercera": 2, "sexta": 5, "cuarta": 3, "quinta": 4, "octava": 7}.get(intervalo, 2)
    signo = -1 if direccion == "abajo" else 1
    nuevas = []
    for n in pistas[base]["notas"]:
        if not _en_tramo(n, tramos):
            continue
        p = _mas_cercana(n[2], set(escala))
        # subir/bajar `grados` pasos de la escala
        pc, oct_ = p % 12, p // 12
        k = escala.index(pc)
        k2 = k + signo * grados
        oct2 = oct_ + k2 // len(escala)
        q = oct2 * 12 + escala[k2 % len(escala)]
        nuevas.append([n[0], n[1], int(np.clip(q, 0, 127)), max(1, int(n[3] * 0.8))])
    nombre = f"Segunda voz ({intervalo}s {'abajo' if signo < 0 else 'arriba'})"
    pistas.append({"nombre": nombre, "stem": pistas[base].get("stem", "other"), "programa": pistas[base].get("programa", 0),
                   "bateria": False, "papel": "segunda_voz", "notas": nuevas})
    return f"Nueva pista «{nombre}» con {len(nuevas)} notas sobre {pistas[base]['nombre']}, dentro de {NOMBRES[tonica]} {modo}.", len(nuevas)


def op_simplificar(ctx, pistas, objetivo, tramos, **_):
    quitadas = 0
    minimo = ctx.beat / 4 * 0.75          # notas de menos de 3/4 de semicorchea = adornos
    for i in objetivo:
        p = pistas[i]
        if p.get("bateria"):
            continue
        dentro = [n for n in p["notas"] if _en_tramo(n, tramos)]
        fuera = [n for n in p["notas"] if not _en_tramo(n, tramos)]
        dentro.sort(key=lambda n: (n[0], -n[2]))
        res = []
        for n in dentro:
            if n[1] - n[0] < minimo:
                quitadas += 1
                continue
            if res and abs(n[0] - res[-1][0]) < 0.03:      # acorde -> se queda la más aguda (la melodía)
                quitadas += 1
                continue
            if res and res[-1][2] == n[2] and n[0] - res[-1][1] < ctx.beat / 8:   # misma nota repetida pegada
                res[-1][1] = max(res[-1][1], n[1])
                quitadas += 1
                continue
            if res and res[-1][1] > n[0]:
                res[-1][1] = n[0]
            res.append(n)
        cortas = [n for n in res if n[1] - n[0] < minimo]     # recortadas al solaparse: también sobran
        quitadas += len(cortas)
        res = [n for n in res if n[1] - n[0] >= minimo]
        p["notas"] = sorted(fuera + res)
    return f"{quitadas} notas quitadas o unidas (adornos, notas de acorde y repeticiones).", quitadas


def op_duplicados(ctx, pistas, objetivo, tramos, **_):
    quitadas = 0
    for i in objetivo:
        p = pistas[i]
        ns = sorted(p["notas"], key=lambda n: (n[2], n[0]))
        res = []
        for n in ns:
            if res and res[-1][2] == n[2] and n[0] < res[-1][1] - 0.01 and _en_tramo(n, tramos):
                res[-1][1] = max(res[-1][1], n[1])
                quitadas += 1
                continue
            res.append(n)
        p["notas"] = sorted(res)
    # la misma nota a la vez en dos pistas melódicas: se queda en la de más notas
    vistas = {}
    for i in sorted(objetivo, key=lambda i: -len(pistas[i]["notas"])):
        if pistas[i].get("bateria"):
            continue
        quedan = []
        for n in pistas[i]["notas"]:
            clave = (n[2], round(n[0] / 0.03))
            if clave in vistas and _en_tramo(n, tramos):
                quitadas += 1
                continue
            vistas[clave] = i
            quedan.append(n)
        pistas[i]["notas"] = quedan
    return f"{quitadas} notas duplicadas quitadas.", quitadas


def op_bateria(ctx, pistas, objetivo, tramos, fuerza=0.75, **_):
    obj = [i for i in objetivo if pistas[i].get("bateria")] or [i for i, p in enumerate(pistas) if p.get("bateria")]
    if not obj:
        return "No hay pista de batería.", 0
    paso = ctx.beat / 4
    cambios = dobles = 0
    for i in obj:
        res = []
        for n in sorted(pistas[i]["notas"]):
            if not _en_tramo(n, tramos):
                res.append(n)
                continue
            q = ctx.origen + round((n[0] - ctx.origen) / paso) * paso
            d = (q - n[0]) * fuerza
            if abs(d) > 0.002:
                cambios += 1
            n[0], n[1] = n[0] + d, n[1] + d
            if res and res[-1][2] == n[2] and abs(res[-1][0] - n[0]) < 0.04:   # golpe doble (flam involuntario)
                res[-1][3] = max(res[-1][3], n[3])
                dobles += 1
                continue
            # acentos: bombo y caja en tiempo fuerte más fuertes; hi-hat en contratiempo más suave
            en_tiempo = abs(((n[0] - ctx.origen) / ctx.beat) - round((n[0] - ctx.origen) / ctx.beat)) < 0.1
            if n[2] in (35, 36, 38, 40) and en_tiempo:
                n[3] = max(n[3], 100)
            elif n[2] in (42, 44) and not en_tiempo:
                n[3] = min(n[3], 80)
            res.append(n)
        pistas[i]["notas"] = sorted(res)
    return f"Batería a la rejilla de semicorcheas ({int(fuerza * 100)} %): {cambios} golpes ajustados, {dobles} golpes dobles unidos, acentos en los tiempos.", cambios + dobles


def op_progresion(ctx, pistas, objetivo, tramos, acordes_txt=None, **_):
    if acordes_txt:
        lista = [a for a in (_acorde_de_texto(x) for x in acordes_txt) if a]
        if not lista:
            return "No entendí los acordes (usa por ejemplo «Am F C G» o «La m, Fa, Do, Sol»).", 0
        compas = ctx.beat * 4
        fin = max((n[1] for p in pistas for n in p["notas"]), default=compas * 8)
        tramos_t = tramos or [(0.0, fin)]
        bloques = []
        for a, b in tramos_t:
            t, k = a, 0
            while t < b - 0.05:
                bloques.append((t, min(b, t + compas), lista[k % len(lista)]))
                t += compas
                k += 1
        origen = "la progresión pedida"
    else:
        if not ctx.acordes:
            return "No hay acordes detectados: dime cuáles quieres (por ejemplo «Am F C G»).", 0
        bloques = [(a["inicio"], a["fin"], (_raiz(a), set(a.get("tonos") or []))) for a in ctx.acordes
                   if _en_tramo([a["inicio"]], tramos) and a.get("tonos")]
        origen = "los acordes detectados"
    notas = []
    for s, e, (raiz, tonos) in bloques:
        if raiz is None or not tonos:
            continue
        base = 48 + raiz                     # voz grave alrededor de Do3
        voces = sorted({base + ((pc - raiz) % 12) for pc in tonos})
        for p in voces:
            notas.append([round(s, 4), round(e - 0.01, 4), int(p), 80])
        notas.append([round(s, 4), round(e - 0.01, 4), int(36 + raiz), 85])       # fundamental grave
    pistas.append({"nombre": "Progresión de acordes", "stem": "other", "programa": 89, "bateria": False,
                   "papel": "acordes", "notas": sorted(notas)})
    return f"Nueva pista «Progresión de acordes» con {len(bloques)} acordes ({origen}).", len(notas)


def _acorde_de_texto(t):
    t = t.strip()
    m = re.match(r"^(do|re|mi|fa|sol|la|si|[a-g])\s*([#♯b♭]?)\s*(m(?!aj)|menor|min)?", t, re.I)
    if not m:
        return None
    raiz = (NOTAS[m.group(1).lower()] + {"#": 1, "♯": 1, "b": -1, "♭": -1}.get(m.group(2), 0)) % 12
    menor = bool(m.group(3))
    return raiz, {raiz, (raiz + (3 if menor else 4)) % 12, (raiz + 7) % 12}


def op_ritmo(ctx, pistas, objetivo, tramos, estilo="cuantizar", rejilla=0.25, **_):
    cambios = 0
    for i in objetivo:
        p = pistas[i]
        ns = sorted(p["notas"])
        for k, n in enumerate(ns):
            if not _en_tramo(n, tramos):
                continue
            dur = n[1] - n[0]
            if estilo == "staccato":
                n[1] = n[0] + max(0.03, dur * 0.5)
            elif estilo == "legato":
                sig = next((m[0] for m in ns[k + 1:] if m[0] > n[0] + 0.02), None)
                if sig is not None and sig - n[0] < ctx.beat * 2:
                    n[1] = max(n[1], sig - 0.005)
            elif estilo == "swing":
                pos = (n[0] - ctx.origen) / (ctx.beat / 2)
                if abs(pos - round(pos)) < 0.12 and round(pos) % 2 == 1:     # corchea a contratiempo
                    d = ctx.beat / 6
                    n[0] += d
                    n[1] += d
            elif estilo in ("doble", "mitad"):
                n[1] = n[0] + dur * (2 if estilo == "doble" else 0.5)
            else:   # cuantizar
                paso = ctx.beat * rejilla
                q = ctx.origen + round((n[0] - ctx.origen) / paso) * paso
                n[0], n[1] = q, q + max(paso * 0.5, dur)
            cambios += 1
        p["notas"] = sorted(ns)
    nombres = {"staccato": "staccato (notas cortas)", "legato": "legato (notas unidas)", "swing": "swing",
               "doble": "notas el doble de largas", "mitad": "notas la mitad de largas",
               "cuantizar": f"cuantizado a 1/{int(round(4 / rejilla))}"}
    return f"Ritmo: {nombres.get(estilo, estilo)} en {cambios} notas.", cambios


def op_transponer(ctx, pistas, objetivo, tramos, semitonos=0, **_):
    c = 0
    for i in objetivo:
        if pistas[i].get("bateria"):
            continue
        for n in pistas[i]["notas"]:
            if _en_tramo(n, tramos):
                n[2] = int(np.clip(n[2] + semitonos, 0, 127))
                c += 1
    return f"{c} notas transpuestas {semitonos:+d} semitonos.", c


def op_dinamica(ctx, pistas, objetivo, tramos, factor=1.0, igualar=False, **_):
    c = 0
    for i in objetivo:
        vs = [n[3] for n in pistas[i]["notas"]] or [90]
        media = float(np.mean(vs))
        for n in pistas[i]["notas"]:
            if not _en_tramo(n, tramos):
                continue
            n[3] = int(np.clip(round(media if igualar else media + (n[3] - media) * factor + (factor - 1) * 10), 1, 127))
            c += 1
    return (f"Fuerza igualada en {c} notas." if igualar else f"Dinámica {'más marcada' if factor > 1 else 'más suave'} en {c} notas."), c


OPS = {"escala": op_escala, "bajo_acordes": op_bajo_acordes, "segunda_voz": op_segunda_voz, "simplificar": op_simplificar,
       "duplicados": op_duplicados, "bateria": op_bateria, "progresion": op_progresion, "ritmo": op_ritmo,
       "transponer": op_transponer, "dinamica": op_dinamica}


# ----------------------------------------------------------------------------- intérprete
def interpretar(texto: str, ctx: Contexto) -> list:
    """Texto -> lista de operaciones {op, objetivo: [pistas], tramos: [(ini, fin)], params, explicacion}."""
    t = " " + texto.lower().replace(",", " , ") + " "
    ops = []
    # instrumentos mencionados
    objetivo = []
    for papel, palabras in PAPELES.items():
        if any(re.search(rf"\b{re.escape(w)}\b", t) for w in palabras):
            objetivo += [i for i in ctx.pistas_de(papel) if i not in objetivo]
    for i, p in enumerate(ctx.pistas):     # también por nombre exacto de pista
        if p["nombre"].lower() in t and i not in objetivo:
            objetivo.append(i)
    todas = re.search(r"\b(todo|todas|toda|all|everything|canción|cancion|song)\b", t)
    melodicas = [i for i, p in enumerate(ctx.pistas) if not p.get("bateria")]
    # partes de la canción
    tramos, partes = [], []
    for s in ctx.secciones:
        nom = s["nombre"].lower()
        tipo = (s.get("tipo") or "").lower()
        if re.search(rf"\b{re.escape(nom)}\b", t) or (tipo and re.search(rf"\b(el |la |los |las |en )?{re.escape(tipo)}s?\b", t)
                                                       and not re.search(rf"{re.escape(tipo)}\s*\d", t)):
            tramos.append((s["inicio"], s["fin"]))
            partes.append(s["nombre"])
    def añadir(op, obj, expl, **params):
        ops.append({"op": op, "objetivo": obj, "tramos": tramos, "params": params, "explicacion": expl, "partes": partes})

    # tonalidad pedida
    menciona_ton = re.search(r"\b(en|a|to|in)\s+(do|re|mi|fa|sol|la|si|[a-g])\s*([#♯b♭]|sostenido|bemol|sharp|flat)?\s*"
                             r"(mayor|menor|major|minor|m)\b", t)
    if re.search(r"escala|tonalidad|\bkey\b|ajusta.*\ba\b|\bto [a-g]|scale|fuera de tono|desafin", t) or menciona_ton:
        tonica = modo = None
        mm = re.search(r"\b(?:a|en|to|in)\s+(do|re|mi|fa|sol|la|si|[a-g])\s*([#♯b♭]|sharp|flat|sostenido|bemol)?\s*"
                       r"(major|mayor|minor|menor|m\b|d[oó]rica|dorian|pentat[oó]nica(?: menor)?|pentatonic|blues|arm[oó]nica)?"
                       r"(?!\s*(?:escala|tonalidad|canci|key|song|melod|nota))", t)
        if mm:
            tonica = (NOTAS[mm.group(1)] + (1 if mm.group(2) in ("#", "♯", "sharp", "sostenido") else -1 if mm.group(2) in ("b", "♭", "flat", "bemol") else 0)) % 12
            md = mm.group(3) or "mayor"
            modo = ("menor" if md in ("minor", "menor", "m") else "dorica" if md.startswith(("dór", "dor")) else
                    "pentatonica menor" if "menor" in md and "pentat" in md else "pentatonica" if "pentat" in md else
                    "blues" if md == "blues" else "armonica" if md.startswith("arm") else "mayor")
        obj = objetivo or melodicas
        expl = f"Ajustar a {NOMBRES[tonica]} {modo}" if tonica is not None else "Ajustar a la tonalidad detectada"
        añadir("escala", obj, expl, tonica=tonica, modo=modo)
    if re.search(r"(siga|sigan|follow|en los acordes|con los acordes|encaj).*(acorde|chord)|bajo.*acorde|bass.*chord", t):
        añadir("bajo_acordes", objetivo and [i for i in objetivo if i in ctx.pistas_de("bajo")] or ctx.pistas_de("bajo"),
               "El bajo toca notas de cada acorde")
    if re.search(r"segunda (voz|melod)|second (melody|voice)|armon[ií]a vocal|harmon(y|ize)|armoniza|contramelod|counter", t):
        intervalo = "sexta" if re.search(r"sexta|sixth", t) else "quinta" if re.search(r"quinta|fifth", t) else \
            "octava" if re.search(r"octava|octave", t) else "tercera"
        direccion = "abajo" if re.search(r"abajo|debajo|below|lower|grave", t) else "arriba"
        base = [i for i in objetivo if not ctx.pistas[i].get("bateria")][:1]
        añadir("segunda_voz", base, f"Segunda voz en {intervalo}s {direccion}", intervalo=intervalo, direccion=direccion)
    if re.search(r"simplific|simplif|más simple|mas simple|limpia la melod|simpler", t):
        obj = objetivo or ([ctx.melodia_principal()] if ctx.melodia_principal() is not None else [])
        añadir("simplificar", obj, "Simplificar (quitar adornos y notas de relleno)")
    if re.search(r"duplicad|repetid|duplicate|dobles", t) and not re.search(r"bater|drum", t):
        añadir("duplicados", objetivo or list(range(len(ctx.pistas))), "Quitar notas duplicadas")
    if re.search(r"(bater[ií]a|drums?|beat|percusi)", t) and re.search(r"mejor|arregl|improve|fix|tight|limpi|cuadr|ajust", t):
        añadir("bateria", ctx.pistas_de("bateria"), "Mejorar el patrón de batería")
    if re.search(r"progresi[oó]n|chord progression|crea(r)? (unos |los )?acordes|create .*chords", t):
        # los acordes se escriben con mayúscula (Am, F, La m, Sol): así no se confunden con «la», «a», «de»
        acs = re.findall(r"\b(?:Do|Re|Mi|Fa|Sol|La|Si|[A-G])\s*[#♯b♭]?\s*(?:m(?!aj)|menor|min)?(?=[\s,\-–]|$)", texto)
        añadir("progresion", [], "Crear una pista de acordes", acordes_txt=acs if len(acs) >= 2 else None)
    est = None
    if re.search(r"doble de larg|más largas|mas largas|longer", t):
        est = "doble"
    elif re.search(r"mitad de larg|más cortas|mas cortas|shorter", t):
        est = "mitad"
    elif re.search(r"staccato|notas cortas|corto|short", t):
        est = "staccato"
    elif re.search(r"legato|ligad|unid|smooth|long notes", t):
        est = "legato"
    elif re.search(r"swing|shuffle", t):
        est = "swing"
    elif re.search(r"cuantiz|quantiz|a tiempo|al tempo|on beat|en la rejilla|cuadra", t) and not re.search(r"bater|drum", t):
        est = "cuantizar"
    if est or re.search(r"cambia el ritmo|change the rhythm", t):
        reji = 0.5 if re.search(r"1/8|corcheas|eighth", t) else 1.0 if re.search(r"1/4|negras|quarter", t) else 0.25
        obj = objetivo or ([ctx.melodia_principal()] if ctx.melodia_principal() is not None else melodicas)
        añadir("ritmo", obj, f"Cambiar el ritmo: {est or 'swing (también puedes pedir staccato, legato, cuantizar o notas más largas)'}",
               estilo=est or "swing", rejilla=reji)
    m = re.search(r"(sube|subir|up|transpon\w*|baja|bajar|down)\D{0,25}?(\d+|una|un|dos|tres)?\s*(octavas?|octaves?|semitonos?|semitones?|tonos?)", t)
    if m:
        cant = {"una": 1, "un": 1, "dos": 2, "tres": 3}.get(m.group(2) or "1", None) or int(m.group(2) or 1)
        unidad = m.group(3)
        semis = cant * (12 if unidad.startswith("octav") else 1 if unidad.startswith("semit") else 2)
        if re.search(r"baja|bajar|down", m.group(1)):
            semis = -semis
        añadir("transponer", objetivo or melodicas, f"Transponer {semis:+d} semitonos", semitonos=semis)
    if re.search(r"(más|mas|more) (fuerte|din[aá]mic|dynamic|expresiv)|(menos|less) (fuerte|din[aá]mic)|iguala la fuerza|same velocity|suaviza", t):
        igualar = bool(re.search(r"iguala|same velocity", t))
        factor = 0.7 if re.search(r"menos|less|suaviza", t) else 1.4
        añadir("dinamica", objetivo or melodicas, "Ajustar la fuerza (dinámica)", factor=factor, igualar=igualar)
    if not ops and re.search(r"corrig|arregla|fix|incorrect|mal|wrong", t):
        # «corrige las notas incorrectas» = llevar a la tonalidad + quitar duplicados
        añadir("escala", objetivo or melodicas, "Corregir notas fuera de la tonalidad", tonica=None, modo=None)
        añadir("duplicados", objetivo or melodicas, "Quitar notas duplicadas")
    return ops


# ----------------------------------------------------------------------------- propuesta, aplicar, deshacer
def contexto_de(sal: Path, pistas):
    res = json.loads((sal / "resumen.json").read_text())
    corr = json.loads((sal / "correccion.json").read_text()) if (sal / "correccion.json").exists() else {}
    sj = json.loads((sal / "secciones.json").read_text()) if (sal / "secciones.json").exists() else {}
    tempo = sj.get("tempo") if sj.get("tempo") and abs(sj["tempo"] - res["tempo"]) / res["tempo"] < 0.03 else res["tempo"]
    return Contexto(pistas, tempo, corr.get("tonalidad"), corr.get("acordes"), sj.get("secciones"), sj.get("compases"))


def base_actual(sal: Path):
    """Pistas de la versión que se edita: la edición guardada o la corregida."""
    arch = "edicion.json" if (sal / "edicion.json").exists() else ("correccion.json" if (sal / "correccion.json").exists() else "resumen.json")
    return json.loads((sal / arch).read_text())["pistas"], arch


def proponer(sal: Path, texto: str) -> dict:
    pistas, arch = base_actual(sal)
    ctx = contexto_de(sal, pistas)
    ops = interpretar(texto, ctx)
    if not ops:
        return {"entendido": False, "mensaje": "No entendí la instrucción. Prueba con: «ajusta las notas a F minor», "
                "«haz que el bajo siga los acordes», «crea una segunda melodía», «simplifica la melodía principal», "
                "«elimina notas duplicadas», «mejora el patrón de batería», «crea una progresión Am F C G», "
                "«pon la melodía en staccato» o «sube el bajo una octava»."}
    nuevas = copy.deepcopy(pistas)
    for p in nuevas:
        p["notas"] = [list(n[:4]) for n in p["notas"]]
    pasos = []
    for o in ops:
        ctx.pistas = nuevas
        objetivo = [i for i in o["objetivo"] if i is not None and i < len(nuevas)]
        msg, n = OPS[o["op"]](ctx, nuevas, objetivo, o["tramos"], **o["params"])
        pasos.append({"op": o["op"], "explicacion": o["explicacion"], "resultado": msg, "cambios": n,
                      "pistas": [nuevas[i]["nombre"] for i in objetivo],
                      "partes": o["partes"]})
    # diferencias por pista
    dif = []
    for i, p in enumerate(nuevas):
        antes = {tuple(round(x, 3) for x in n[:3]) for n in pistas[i]["notas"]} if i < len(pistas) else set()
        despues = {tuple(round(x, 3) for x in n[:3]) for n in p["notas"]}
        if antes != despues or i >= len(pistas):
            dif.append({"pista": p["nombre"], "nueva": i >= len(pistas), "quitadas": len(antes - despues),
                        "añadidas": len(despues - antes)})
    pid = time.strftime("%H%M%S-") + str(abs(hash(texto)) % 10000)
    carpeta = sal / "asistente"
    carpeta.mkdir(exist_ok=True)
    (carpeta / f"propuesta_{pid}.json").write_text(json.dumps({"texto": texto, "pistas": nuevas, "pasos": pasos,
                                                              "base": arch}, ensure_ascii=False))
    return {"entendido": True, "id": pid, "pasos": pasos, "diferencias": dif, "pistas": nuevas}


def historial(sal: Path) -> list:
    f = sal / "asistente" / "historial.json"
    return json.loads(f.read_text()) if f.exists() else []


def aplicar(sal: Path, pid: str, guardar_edicion) -> dict:
    """guardar_edicion(pistas) escribe edicion.json + MIDI (la misma función que el editor)."""
    carpeta = sal / "asistente"
    prop = json.loads((carpeta / f"propuesta_{pid}.json").read_text())
    hist = historial(sal)
    # se guarda la versión anterior para poder deshacer
    previa = json.loads((sal / "edicion.json").read_text())["pistas"] if (sal / "edicion.json").exists() else None
    paso = len(hist) + 1
    (carpeta / f"antes_{paso:03d}.json").write_text(json.dumps({"pistas": previa}, ensure_ascii=False))
    guardar_edicion(prop["pistas"])
    hist.append({"paso": paso, "texto": prop["texto"], "pasos": [p["resultado"] for p in prop["pasos"]], "hora": time.time()})
    (carpeta / "historial.json").write_text(json.dumps(hist, ensure_ascii=False, indent=1))
    return {"historial": hist}


def deshacer(sal: Path, guardar_edicion, borrar_edicion) -> dict:
    carpeta = sal / "asistente"
    hist = historial(sal)
    if not hist:
        return {"historial": hist, "mensaje": "No hay nada del asistente que deshacer."}
    ultimo = hist.pop()
    previa = json.loads((carpeta / f"antes_{ultimo['paso']:03d}.json").read_text())["pistas"]
    if previa is None:
        borrar_edicion()
    else:
        guardar_edicion(previa)
    (carpeta / "historial.json").write_text(json.dumps(hist, ensure_ascii=False, indent=1))
    return {"historial": hist, "mensaje": f"Deshecho: «{ultimo['texto']}»."}
