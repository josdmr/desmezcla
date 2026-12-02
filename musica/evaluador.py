"""
musica/evaluador.py - Evaluación musical justificable y correcciones automáticas que respetan la intención.

Cada criterio es una medida concreta (no una opinión), con su valor, su puntuación 0..1, cómo se calcula y los
problemas concretos encontrados (compás y pista). La nota global (0..100) es la media ponderada.

  tonalidad        % de la duración de las notas dentro de la escala
  armonia          % de ataques en tiempo fuerte que son notas del acorde que suena
  bajo_acordes     % de compases cuyo bajo empieza en la fundamental (o 3.ª/5.ª) del acorde
  choques          disonancias de 2.ª menor / 9.ª menor entre pistas en tiempo fuerte
  melodia          grados conjuntos, saltos grandes, saltos recuperados, notas repetidas, ámbito
  ritmo            variedad de patrones por compás y síncopa dentro de lo pedido
  continuidad      compases vacíos y huecos largos en partes que deberían sonar; solapes en líneas monofónicas
  fraseo           finales de frase en notas del acorde y cadencia final en la tónica
  repeticion       proporción de compases repetidos: ni monótono (>85 %) ni sin identidad (<10 %)
  dinamica         variación de velocity y acentos en tiempos fuertes
  rango            notas dentro del rango cómodo de cada instrumento
"""
from __future__ import annotations

import copy
from collections import Counter

import numpy as np

from . import teoria as T
from .pieza import Pieza

PESOS = {"tonalidad": 1.2, "armonia": 1.3, "bajo_acordes": 1.0, "choques": 1.0, "melodia": 1.2, "ritmo": 0.8,
         "continuidad": 0.8, "fraseo": 0.9, "repeticion": 1.0, "dinamica": 0.6, "rango": 0.6}
MONO = {"melodia", "lead", "pluck", "riff", "contramelodia", "bajo", "sub", "808"}


def _escala(pz: Pieza, escala: str | None):
    ton = pz.anotaciones.get("tonalidad")
    if not ton:
        from .analisis import analizar_tonalidad
        ton = analizar_tonalidad(pz)
    esc = escala or ton.get("escala") or ton["modo"]
    if esc not in T.ESCALAS:
        esc = ton["modo"]
    return int(ton["tonica"]), esc


def _acordes(pz: Pieza):
    acs = pz.anotaciones.get("acordes")
    if not acs:
        from .analisis import acordes
        acs = acordes(pz)
    return acs


def _acorde_en(acs, t):
    for a in acs:
        if a[0] - 1e-6 <= t < a[1]:
            return a
    return None


def _pulso(pz, t):
    return float(pz.a_pulsos(t)) - pz.primer_compas


def _fuerte(pz, t, tol=0.06) -> bool:
    b = _pulso(pz, t)
    return abs(b - round(b)) < tol


def _compas(pz, t) -> int:
    return int(np.floor(_pulso(pz, t) / pz.numerador + 1e-6))


def _puntuar(x, malo, bueno):
    """Lineal entre 'malo' (0) y 'bueno' (1); funciona en los dos sentidos."""
    if bueno == malo:
        return 1.0
    return float(np.clip((x - malo) / (bueno - malo), 0, 1))


def evaluar(pz: Pieza, escala: str | None = None, complejidad: float | None = None) -> dict:
    tonica, esc = _escala(pz, escala)
    pcs = T.escala_pcs(tonica, esc)
    acs = _acordes(pz)
    crit, problemas = {}, []
    melodicas = [(i, p) for i, p in enumerate(pz.pistas) if not p.bateria and p.notas]
    nc = max(1, pz.n_compases())

    # tonalidad
    dur_in = dur_tot = 0.0
    for i, p in melodicas:
        for n in p.notas:
            d = n[1] - n[0]
            dur_tot += d
            if n[2] % 12 in pcs:
                dur_in += d
            elif d >= 60 / pz.tempo * 0.9 or _fuerte(pz, n[0]):
                problemas.append({"tipo": "fuera_de_escala", "pista": p.nombre, "compas": _compas(pz, n[0]) + 1,
                                  "detalle": f"{T.nombre_nota(n[2])} no está en {T.NOMBRES[tonica]} {esc}"})
    x = dur_in / dur_tot if dur_tot else 1.0
    crit["tonalidad"] = {"valor": round(x, 3), "puntuacion": _puntuar(x, 0.8, 0.97), "como": "duración dentro de la escala"}

    # armonía
    tot = ok = 0
    for i, p in melodicas:
        if p.rol in ("bajo", "sub", "808"):
            continue
        for n in p.notas:
            if not _fuerte(pz, n[0]):
                continue
            a = _acorde_en(acs, n[0] + 0.01)
            if a is None:
                continue
            tot += 1
            if n[2] % 12 in T.acorde_pcs(a[2], a[3]):
                ok += 1
    x = ok / tot if tot else 1.0
    crit["armonia"] = {"valor": round(x, 3), "puntuacion": _puntuar(x, 0.5, 0.85), "como": "notas del acorde en tiempo fuerte"}

    # bajo y acordes
    bajos = [p for _, p in melodicas if p.rol in ("bajo", "sub", "808")]
    if bajos and acs:
        tot = ok = 0
        for c in range(nc):
            t0 = float(pz.a_segundos(pz.primer_compas + c * pz.numerador))
            primeras = [n for p in bajos for n in p.notas if abs(n[0] - t0) < 0.08]
            a = _acorde_en(acs, t0 + 0.01)
            if not primeras or a is None:
                continue
            tot += 1
            n = min(primeras, key=lambda x: x[2])
            if (n[2] - a[2]) % 12 in (0, 7) or (n[2] - a[2]) % 12 == T.CALIDADES[a[3]][1]:
                ok += 1
            else:
                problemas.append({"tipo": "bajo_fuera_del_acorde", "pista": bajos[0].nombre, "compas": c + 1,
                                  "detalle": f"bajo {T.nombre_nota(n[2])} sobre {T.nombre_acorde(a[2], a[3])}"})
        x = ok / tot if tot else 1.0
        crit["bajo_acordes"] = {"valor": round(x, 3), "puntuacion": _puntuar(x, 0.5, 0.95), "como": "bajo en 1.ª/3.ª/5.ª al empezar el compás"}

    # choques entre pistas
    choques = 0
    ataques = 0
    for ia, pa in melodicas:
        for n in pa.notas:
            if not _fuerte(pz, n[0]):
                continue
            ataques += 1
            for ib, pb in melodicas:
                if ib <= ia:
                    continue
                for m in pb.notas:
                    if m[0] <= n[0] + 0.02 and m[1] > n[0] + 0.05 and abs(m[2] - n[2]) % 12 in (1, 11) and abs(m[2] - n[2]) < 26:
                        choques += 1
                        if choques <= 30:
                            problemas.append({"tipo": "choque", "pista": f"{pa.nombre} / {pb.nombre}", "compas": _compas(pz, n[0]) + 1,
                                              "detalle": f"{T.nombre_nota(n[2])} contra {T.nombre_nota(m[2])} (2.ª menor)"})
    x = choques / max(ataques, 1)
    crit["choques"] = {"valor": round(x, 3), "puntuacion": _puntuar(x, 0.15, 0.01), "como": "2.ª menor entre pistas en tiempo fuerte"}

    # melodía
    lineas = [p for _, p in melodicas if p.rol in ("melodia", "lead", "pluck", "riff", "contramelodia")]
    if lineas:
        from .analisis import melodia as mel
        ms = [mel(p.notas) for p in lineas]
        ms = [m for m in ms if m]
        if ms:
            g = np.mean([m["grados_conjuntos"] for m in ms])
            s = np.mean([m["saltos"] for m in ms])
            rec = np.mean([m["saltos_recuperados"] for m in ms])
            rep = np.mean([m["repetidas"] for m in ms])
            amb = max(max(n[2] for n in p.notas) - min(n[2] for n in p.notas) for p in lineas)
            pt = np.mean([_puntuar(g, 0.15, 0.45), _puntuar(s, 0.45, 0.15), _puntuar(rec, 0.1, 0.6),
                          _puntuar(rep, 0.6, 0.3), _puntuar(amb, 28, 16) if amb > 16 else _puntuar(amb, 2, 7)])
            crit["melodia"] = {"valor": {"grados_conjuntos": round(float(g), 3), "saltos": round(float(s), 3),
                                         "saltos_recuperados": round(float(rec), 3), "repetidas": round(float(rep), 3),
                                         "ambito": int(amb)}, "puntuacion": float(pt), "como": "movimiento, saltos y ámbito"}
            if s > 0.35:
                problemas.append({"tipo": "melodia_saltos", "pista": lineas[0].nombre, "compas": None,
                                  "detalle": f"{100 * s:.0f} % de saltos grandes (más de una 3.ª mayor)"})

    # ritmo
    from .analisis import patrones, sincopa
    var, sincs = [], []
    for _, p in melodicas + [(i, p) for i, p in enumerate(pz.pistas) if p.bateria]:
        pats = patrones(pz, p.notas, top=50)
        if pats:
            dif = len(pats) / max(1, sum(x["veces"] for x in pats))
            var.append(dif)
        sincs.append(sincopa(pz, p.notas))
    v = float(np.mean(var)) if var else 0.5
    s = float(np.mean(sincs)) if sincs else 0.0
    objetivo = 0.05 + 0.3 * (complejidad if complejidad is not None else 0.5)
    pt = np.mean([_puntuar(v, 0.03, 0.2) if v < 0.2 else _puntuar(v, 0.95, 0.6), 1 - min(1, abs(s - objetivo) / 0.35)])
    crit["ritmo"] = {"valor": {"variedad_patrones": round(v, 3), "sincopa": round(s, 3), "sincopa_objetivo": round(objetivo, 3)},
                     "puntuacion": float(pt), "como": "patrones distintos por compás y síncopa"}

    # continuidad
    vacios, solapes = 0, 0
    for _, p in melodicas:
        con = {_compas(pz, n[0]) for n in p.notas}
        vac = [c for c in range(nc) if c not in con and c - 1 not in con]   # dos compases seguidos en silencio
        vacios += len(vac)
        if p.rol in MONO:
            ns = sorted(p.notas)
            solapes += sum(1 for a, b in zip(ns, ns[1:]) if b[0] < a[1] - 0.03 and b[0] - a[0] > 0.03)
    x = vacios / max(1, nc * len(melodicas))
    crit["continuidad"] = {"valor": {"compases_vacios": vacios, "solapes_monofonicos": solapes},
                           "puntuacion": float(np.mean([_puntuar(x, 0.3, 0.0), _puntuar(solapes, 10, 0)])),
                           "como": "silencios largos y solapes en líneas de una voz"}
    if solapes:
        problemas.append({"tipo": "solapes", "pista": "líneas monofónicas", "compas": None, "detalle": f"{solapes} notas solapadas"})

    # fraseo y cadencia
    pts = []
    for p in lineas:
        ns = sorted(p.notas)
        for c in range(3, nc, 4):
            fin = [n for n in ns if _compas(pz, n[0]) == c]
            if not fin:
                continue
            u = fin[-1]
            a = _acorde_en(acs, u[0] + 0.01)
            pts.append(1.0 if (a and u[2] % 12 in T.acorde_pcs(a[2], a[3])) else 0.0)
        if ns:
            u = ns[-1]
            pts.append(1.0 if u[2] % 12 == tonica or u[2] % 12 in T.acorde_pcs(*(_acorde_en(acs, u[0] + 0.01) or [0, 0, tonica, "maj"])[2:4]) else 0.0)
            if u[2] % 12 not in T.acorde_pcs(*(_acorde_en(acs, u[0] + 0.01) or [0, 0, tonica, "maj"])[2:4]):
                problemas.append({"tipo": "final_abierto", "pista": p.nombre, "compas": nc, "detalle": "la frase final no acaba en nota del acorde"})
    if acs:
        ult = acs[-1]
        pts.append(1.0 if (ult[2] - tonica) % 12 == 0 else 0.5 if (ult[2] - tonica) % 12 in (5, 7) else 0.0)
    crit["fraseo"] = {"valor": round(float(np.mean(pts)), 3) if pts else None,
                      "puntuacion": float(np.mean(pts)) if pts else 1.0, "como": "finales de frase en el acorde y cadencia"}

    # repetición / variedad
    reps = []
    for p in lineas + bajos:
        firmas = []
        for c in range(nc):
            notas_c = [n for n in p.notas if _compas(pz, n[0]) == c]
            firmas.append(tuple((round((_pulso(pz, n[0]) % pz.numerador) * 4), n[2]) for n in sorted(notas_c)))
        llenos = [f for f in firmas if f]
        if len(llenos) >= 4:
            vistos, r = set(), 0
            for f in llenos:
                r += f in vistos
                vistos.add(f)
            reps.append(r / len(llenos))
    if reps:
        x = float(np.mean(reps))
        pt = _puntuar(x, 0.95, 0.75) if x > 0.75 else (_puntuar(x, -0.05, 0.15) if x < 0.15 else 1.0)
        crit["repeticion"] = {"valor": round(x, 3), "puntuacion": float(pt), "como": "compases repetidos (identidad sin monotonía)"}
        if x > 0.85:
            problemas.append({"tipo": "monotonia", "pista": None, "compas": None, "detalle": f"{100 * x:.0f} % de compases idénticos"})

    # dinámica
    vs = [n[3] for _, p in melodicas for n in p.notas]
    if len(vs) > 4:
        sd = float(np.std(vs))
        fuertes = [n[3] for _, p in melodicas for n in p.notas if _fuerte(pz, n[0])]
        debiles = [n[3] for _, p in melodicas for n in p.notas if not _fuerte(pz, n[0])]
        acento = (np.mean(fuertes) - np.mean(debiles)) if fuertes and debiles else 0.0
        crit["dinamica"] = {"valor": {"desviacion": round(sd, 1), "acento": round(float(acento), 1)},
                            "puntuacion": float(np.mean([_puntuar(sd, 1, 8) if sd < 25 else _puntuar(sd, 40, 25),
                                                         _puntuar(acento, -5, 4)])),
                            "como": "variación de velocity y acentos"}
        if sd < 2:
            problemas.append({"tipo": "dinamica_plana", "pista": None, "compas": None, "detalle": "todas las notas con la misma fuerza"})

    # rango
    from .generador import INSTRUMENTOS
    fuera = tot = 0
    for _, p in melodicas:
        r = INSTRUMENTOS.get(p.rol, {}).get("rango")
        if not r:
            continue
        for n in p.notas:
            tot += 1
            if not r[0] - 2 <= n[2] <= r[1] + 2:
                fuera += 1
    if tot:
        crit["rango"] = {"valor": round(1 - fuera / tot, 3), "puntuacion": _puntuar(1 - fuera / tot, 0.85, 1.0),
                         "como": "notas en el rango cómodo del instrumento"}

    total = sum(PESOS[k] * v["puntuacion"] for k, v in crit.items()) / sum(PESOS[k] for k in crit)
    return {"puntuacion": round(100 * total, 1), "criterios": crit, "problemas": problemas[:60],
            "tonalidad": f"{T.NOMBRES[tonica]} {esc}"}


# ----------------------------------------------------------------------------- correcciones
def corregir(pz: Pieza, escala: str | None = None, max_iter: int = 3, complejidad: float | None = None) -> tuple[Pieza, list]:
    """Corrige solo lo que el evaluador marca, de menos a más invasivo, y para cuando ya no mejora."""
    actual = copy.deepcopy(pz)
    ev = evaluar(actual, escala, complejidad)
    historia = [{"iteracion": 0, "puntuacion": ev["puntuacion"], "cambios": []}]
    for it in range(1, max_iter + 1):
        cand = copy.deepcopy(actual)
        cambios = _aplicar(cand, ev, escala)
        if not cambios:
            break
        ev2 = evaluar(cand, escala, complejidad)
        historia.append({"iteracion": it, "puntuacion": ev2["puntuacion"], "cambios": cambios})
        if ev2["puntuacion"] < ev["puntuacion"] + 0.05:
            historia[-1]["descartada"] = True        # no mejora: se mantiene la versión anterior
            break
        actual, ev = cand, ev2
    return actual, historia


def _aplicar(pz: Pieza, ev: dict, escala: str | None) -> list:
    tonica, esc = _escala(pz, escala)
    pcs = T.escala_pcs(tonica, esc)
    acs = _acordes(pz)
    tipos = Counter(p["tipo"] for p in ev["problemas"])
    cr = ev["criterios"]
    cambios = []
    sp = 60 / pz.tempo
    from .generador import INSTRUMENTOS
    for p in pz.pistas:
        if p.bateria:
            continue
        ns = sorted(p.notas)
        nuevas = []
        for i, n in enumerate(ns):
            s, e, alt, v = n
            a = _acorde_en(acs, s + 0.01)
            tonos = T.acorde_pcs(a[2], a[3]) if a else []
            # 1) fuera de escala en tiempo fuerte o nota larga -> nota más cercana (del acorde si es tiempo fuerte)
            if alt % 12 not in pcs and (e - s >= sp * 0.9 or _fuerte(pz, s)):
                paso = (i > 0 and abs(ns[i - 1][2] - alt) <= 2) and (i + 1 < len(ns) and abs(ns[i + 1][2] - alt) <= 2)
                if not paso:      # una nota de paso cromática que resuelve por grado se respeta
                    destino = [q for q in range(alt - 2, alt + 3) if q % 12 in (tonos if _fuerte(pz, s) and tonos else pcs)]
                    destino = destino or [q for q in range(alt - 2, alt + 3) if q % 12 in pcs]
                    if destino:
                        nueva = min(destino, key=lambda q: (abs(q - alt), q))
                        cambios.append(f"{p.nombre}: {T.nombre_nota(alt)} → {T.nombre_nota(nueva)} (compás {_compas(pz, s) + 1})")
                        alt = nueva
            # 2) bajo al empezar compás: fundamental del acorde
            if p.rol in ("bajo", "sub", "808") and a and abs(_pulso(pz, s) % pz.numerador) < 0.06 \
                    and cr.get("bajo_acordes", {}).get("puntuacion", 1) < 0.9:
                iv = (alt - a[2]) % 12
                if iv not in (0, 7) and iv != T.CALIDADES[a[3]][1]:
                    nueva = min((q for q in range(alt - 6, alt + 7) if q % 12 == a[2]), key=lambda q: abs(q - alt))
                    cambios.append(f"{p.nombre}: bajo {T.nombre_nota(alt)} → fundamental {T.nombre_nota(nueva)} (compás {_compas(pz, s) + 1})")
                    alt = nueva
            # 3) rango del instrumento
            r = INSTRUMENTOS.get(p.rol, {}).get("rango")
            if r:
                antes = alt
                while alt < r[0] - 2:
                    alt += 12
                while alt > r[1] + 2:
                    alt -= 12
                if alt != antes:
                    cambios.append(f"{p.nombre}: {T.nombre_nota(antes)} llevada a su rango ({T.nombre_nota(alt)})")
            nuevas.append([s, e, alt, v])
        # 4) solapes en líneas de una voz
        if p.rol in MONO:
            for k in range(len(nuevas) - 1):
                if nuevas[k + 1][0] < nuevas[k][1] - 0.03 and nuevas[k + 1][0] - nuevas[k][0] > 0.03:
                    nuevas[k][1] = nuevas[k + 1][0] - 0.005
                    cambios.append(f"{p.nombre}: solape recortado")
        # 5) final de la frase en nota del acorde
        if p.rol in ("melodia", "lead", "pluck", "contramelodia") and nuevas and tipos.get("final_abierto"):
            u = nuevas[-1]
            a = _acorde_en(acs, u[0] + 0.01)
            if a and u[2] % 12 not in T.acorde_pcs(a[2], a[3]):
                q = min((q for q in range(u[2] - 4, u[2] + 5) if q % 12 in T.acorde_pcs(a[2], a[3])), key=lambda q: abs(q - u[2]))
                cambios.append(f"{p.nombre}: final {T.nombre_nota(u[2])} → {T.nombre_nota(q)}")
                u[2] = q
        p.notas = nuevas
    # 6a) choque de la MELODÍA que entra sobre un acompañamiento sostenido: si no es una apoyatura (resuelve por
    #     grado conjunto a una nota del acorde), la nota de la melodía pasa a la nota del acorde más cercana
    if tipos.get("choque"):
        principales = {"melodia", "lead", "pluck", "riff", "contramelodia"}
        acomp = [n for p in pz.pistas if not p.bateria and p.rol not in principales for n in p.notas]
        for p in pz.pistas:
            if p.rol not in principales:
                continue
            ns = sorted(p.notas)
            for i, m in enumerate(ns):
                if not _fuerte(pz, m[0]):
                    continue
                if not any(n[0] < m[0] - 0.02 and n[1] > m[0] + 0.05 and abs(m[2] - n[2]) % 12 in (1, 11) for n in acomp):
                    continue
                a = _acorde_en(acs, m[0] + 0.01)
                if not a:
                    continue
                tonos = T.acorde_pcs(a[2], a[3])
                sig = ns[i + 1] if i + 1 < len(ns) else None
                if sig and abs(sig[2] - m[2]) <= 2 and sig[2] % 12 in tonos:
                    continue                                   # apoyatura que resuelve: se respeta
                q = min((q for q in range(m[2] - 3, m[2] + 4) if q % 12 in tonos), key=lambda q: abs(q - m[2]))
                cambios.append(f"{p.nombre}: {T.nombre_nota(m[2])} → {T.nombre_nota(q)} (chocaba con el acompañamiento)")
                m[2] = q
            p.notas = ns
    # 6b) choques: se mueve la nota del ACOMPAÑAMIENTO que ataca contra la melodía
    if tipos.get("choque"):
        principales = {"melodia", "lead", "pluck", "riff"}
        mel = [n for p in pz.pistas if p.rol in principales for n in p.notas]
        for p in pz.pistas:
            if p.bateria or p.rol in principales:
                continue
            for n in p.notas:
                if not _fuerte(pz, n[0]):
                    continue
                if any(m[0] <= n[0] + 0.02 and m[1] > n[0] + 0.05 and abs(m[2] - n[2]) % 12 in (1, 11) for m in mel):
                    a = _acorde_en(acs, n[0] + 0.01)
                    if a:
                        cands = [q for q in range(n[2] - 3, n[2] + 4) if q % 12 in T.acorde_pcs(a[2], a[3])
                                 and not any(abs(m[2] - q) % 12 in (1, 11) for m in mel if m[0] <= n[0] + 0.02 and m[1] > n[0] + 0.05)]
                        if cands:
                            q = min(cands, key=lambda q: abs(q - n[2]))
                            cambios.append(f"{p.nombre}: choque resuelto {T.nombre_nota(n[2])} → {T.nombre_nota(q)}")
                            n[2] = q
    # 7) dinámica plana -> acentos en tiempos fuertes (sin tocar las alturas)
    if tipos.get("dinamica_plana"):
        for p in pz.pistas:
            for n in p.notas:
                n[3] = int(np.clip(n[3] + (8 if _fuerte(pz, n[0]) else -6), 1, 127))
        cambios.append("Acentos en tiempos fuertes (velocity)")
    # 8) monotonía -> variación en la segunda mitad de la línea principal
    if tipos.get("monotonia"):
        from .generador import variar
        for k, p in enumerate(pz.pistas):
            if p.rol in ("melodia", "lead", "pluck", "contramelodia") and p.notas:
                mitad = pz.a_segundos(pz.primer_compas + pz.numerador * (pz.n_compases() // 2))
                v = variar(pz, k, 0.35, semilla=7)
                p.notas = [n for n in p.notas if n[0] < mitad] + [n for n in v.pistas[k].notas if n[0] >= mitad]
                cambios.append(f"{p.nombre}: variación en la segunda mitad (demasiado repetitivo)")
                break
    return cambios
