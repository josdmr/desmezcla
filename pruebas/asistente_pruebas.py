#!/usr/bin/env python3
"""
Pruebas del AI Music Assistant: cada instrucción se comprueba por su RESULTADO musical.

  python pruebas/asistente_pruebas.py carpeta_salida_de_un_proyecto
"""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import asistente as A  # noqa: E402


def correr(ctx, pistas0, texto):
    ctx = copy.copy(ctx)
    pistas = copy.deepcopy(pistas0)
    for p in pistas:
        p["notas"] = [list(n[:4]) for n in p["notas"]]
    ctx.pistas = pistas
    ops = A.interpretar(texto, ctx)
    msgs = []
    for o in ops:
        obj = [i for i in o["objetivo"] if i is not None and i < len(pistas)]
        msg, _ = A.OPS[o["op"]](ctx, pistas, obj, o["tramos"], **o["params"])
        msgs.append(f"{o['op']}: {msg}")
    return ops, pistas, msgs


def main():
    sal = Path(sys.argv[1])
    pistas0, _ = A.base_actual(sal)
    ctx = A.contexto_de(sal, pistas0)
    bajo = ctx.pistas_de("bajo")[0]
    mel = ctx.melodia_principal()
    resultados = []

    def prueba(texto, comprobar, descripcion):
        ops, pistas, msgs = correr(ctx, pistas0, texto)
        try:
            ok, detalle = comprobar(ops, pistas)
        except Exception as e:  # noqa: BLE001
            ok, detalle = False, f"error: {e}"
        resultados.append(ok)
        print(f"{'OK ' if ok else 'MAL'} «{texto}» -> {[o['op'] for o in ops]} · {descripcion}: {detalle}")
        for m in msgs:
            print("      ", m)

    fa_menor = {(5 + i) % 12 for i in A.ESCALAS["menor"]}
    prueba("Ajusta las notas a F minor",
           lambda o, p: (all(n[2] % 12 in fa_menor for q in p if not q["bateria"] for n in q["notas"]), "todas en Fa menor"),
           "todas las notas melódicas en la escala")
    la_menor = {(9 + i) % 12 for i in A.ESCALAS["menor"]}
    prueba("pon la melodía en La menor",
           lambda o, p: (o[0]["params"]["tonica"] == 9 and all(n[2] % 12 in la_menor for n in p[o[0]["objetivo"][0]]["notas"]), "La menor"),
           "tonalidad pedida en español")

    def bajo_en_acorde(o, p):
        dentro = [n[2] % 12 in ctx.acorde_en(n[0] + 0.01) for n in p[bajo]["notas"] if ctx.acorde_en(n[0] + 0.01)]
        return np.mean(dentro) == 1.0, f"{np.mean(dentro):.0%} del bajo en su acorde"
    prueba("Haz que el bajo siga los acordes", bajo_en_acorde, "notas del bajo dentro del acorde")

    def segunda(o, p):
        nueva = p[-1]
        base = p[o[0]["objetivo"][0]] if o[0]["objetivo"] else p[mel]
        esc = {(ctx.escala()[0] + i) % 12 for i in A.ESCALAS[ctx.escala()[1]]}
        dist = [b[2] - a[2] for a, b in zip(sorted(base["notas"]), sorted(nueva["notas"]))]
        en_escala = all(n[2] % 12 in esc for n in nueva["notas"])
        return len(p) == len(pistas0) + 1 and en_escala and set(dist) <= {3, 4}, f"intervalos {sorted(set(dist))}, en escala {en_escala}"
    prueba("Crea una segunda melodía", segunda, "nueva pista en terceras dentro de la tonalidad")

    def simple(o, p):
        mel = o[0]["objetivo"][0]
        ns = sorted(p[mel]["notas"])
        minimo = ctx.beat / 4 * 0.75
        mono = all(b[0] >= a[1] - 1e-6 for a, b in zip(ns, ns[1:]))
        return mono and all(n[1] - n[0] >= minimo for n in ns) and len(ns) < len(pistas0[mel]["notas"]), \
            f"{len(pistas0[mel]['notas'])} -> {len(ns)} notas, una a la vez: {mono}"
    prueba("Simplifica la melodía principal", simple, "menos notas, sin adornos, monofónica")

    def sin_dup(o, p):
        malas = 0
        for q in p:
            ns = sorted(q["notas"], key=lambda n: (n[2], n[0]))
            malas += sum(1 for a, b in zip(ns, ns[1:]) if a[2] == b[2] and b[0] < a[1] - 0.011)
        return malas == 0, f"{malas} solapes de la misma tecla"
    prueba("Elimina notas duplicadas", sin_dup, "ninguna tecla solapada consigo misma")

    def bateria(o, p):
        b = [i for i, q in enumerate(p) if q["bateria"]][0]
        paso = ctx.beat / 4
        err0 = np.mean([abs(((n[0] - ctx.origen) / paso) - round((n[0] - ctx.origen) / paso)) for n in pistas0[b]["notas"]])
        err1 = np.mean([abs(((n[0] - ctx.origen) / paso) - round((n[0] - ctx.origen) / paso)) for n in p[b]["notas"]])
        return err1 < err0 * 0.5, f"desvío medio de la rejilla {err0:.3f} -> {err1:.3f} (en semicorcheas)"
    prueba("Mejora el patrón de batería", bateria, "golpes más cerca de la rejilla")

    def prog(o, p):
        nueva = p[-1]
        acs = [{9, 0, 4}, {5, 9, 0}, {0, 4, 7}, {7, 11, 2}]
        compas = ctx.beat * 4
        ok = all(n[2] % 12 in acs[int(round(n[0] / compas)) % 4] for n in nueva["notas"])
        return ok and nueva["nombre"].startswith("Progres"), f"{len(nueva['notas'])} notas, todas del acorde de su compás: {ok}"
    prueba("Crea una progresión Am F C G", prog, "Am F C G compás a compás")
    prueba("Crea una progresión armónica",
           lambda o, p: (p[-1]["nombre"].startswith("Progres") and len(p[-1]["notas"]) > 0, f"{len(p[-1]['notas'])} notas de los acordes detectados"),
           "acordes detectados como pista")
    prueba("Pon la melodía en staccato",
           lambda o, p: (all(abs((b[1] - b[0]) - max(0.03, (a[1] - a[0]) * 0.5)) < 1e-6 for a, b in zip(sorted(pistas0[o[0]["objetivo"][0]]["notas"]), sorted(p[o[0]["objetivo"][0]]["notas"]))), "mitad de duración"),
           "notas a la mitad")
    prueba("Sube el bajo una octava",
           lambda o, p: (all(b[2] - a[2] == 12 for a, b in zip(sorted(pistas0[bajo]["notas"]), sorted(p[bajo]["notas"]))), "+12 semitonos"),
           "transposición")
    prueba("Cambia el ritmo de la melodía a swing",
           lambda o, p: (o[0]["params"]["estilo"] == "swing" and any(abs(a[0] - b[0]) > 0.01 for a, b in zip(sorted(pistas0[o[0]["objetivo"][0]]["notas"]), sorted(p[o[0]["objetivo"][0]]["notas"]))), "contratiempos desplazados"),
           "swing")
    prueba("Corrige las notas incorrectas",
           lambda o, p: ([x["op"] for x in o] == ["escala", "duplicados"], "escala + duplicados"),
           "interpretación de una orden general")
    prueba("haz algo bonito", lambda o, p: (o == [], "no inventa"), "instrucción que no entiende")
    print(f"\n{sum(resultados)}/{len(resultados)} pruebas correctas")


if __name__ == "__main__":
    main()
