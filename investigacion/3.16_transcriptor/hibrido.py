#!/usr/bin/env python3
"""
3.16 · Híbrido experimental «H316» (fuera de producción): Basic Pitch + transcriptor propio + validador.

1. Candidatas por stem: unión de Basic Pitch (como en la app) y del transcriptor propio con umbrales bajos
   (combinador.lecturas y combinador.candidatas, sin cambios).
2. Rasgos (ESQUEMA, N_RASGOS): las 28 medidas de combinador.rasgos y además:
     pico_db                 energía de la tecla menos la mayor de sus vecinas (±1, ±2), primeros 120 ms
     energia                 energía propia (canal 5 de las entradas del transcriptor), primeros 120 ms
     dif_vs_fundamental      max(energía de q - energía propia) entre candidatas q que suenan con p - q en ARMONICOS (si no, -2)
     dif_vs_armonico         max(energía propia - energía de q) entre candidatas q que suenan con q - p en ARMONICOS (si no, -2)
     capa_octava             otra candidata del MISMO stem a ±12/±24 que empieza a la vez (±50 ms)
     duplicada_otro_stem     misma altura y mismo evento (inicio a ±50 ms y solape >= 50 % de la más corta) en OTRO stem
     mas_fuerte_que_duplicada
   La coincidencia de altura con un armónico es una pista, no una prueba: el modelo aprende cuánto pesa.
3. Etiqueta de entrenamiento (por stem y uno a uno): cada nota real se asigna AL stem separado donde más suena (energía
   de su tecla, como transcriptor.repartir_verdad). Una candidata es positiva solo si empareja, en su propio stem, con una
   nota real de la misma altura a ±50 ms que no haya emparejado ya otra candidata.
4. Salida en tres grupos: aceptadas (p >= u_alta, irían al MIDI); propuestas (u_baja <= p < u_alta, lista aparte con sus
   motivos, nunca se incorporan solas); descartadas. Entre stems distintos, el mismo evento se queda una sola vez.
5. Evaluación por canción con TP, FP y FN explícitos (emparejamiento uno a uno de mir_eval, sin mirar el stem), errores
   de octava (estimaciones no emparejadas con una referencia a ±12/±24 a ±50 ms) y duplicados.

  python hibrido.py rasgos carpeta_banco [...]
  python hibrido.py entrenar --entreno b1 [...] --validacion b2 [...] --modelo ruta.joblib
  python hibrido.py evaluar --modelo ruta.joblib --prueba b3 [...] --json res.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE / "pruebas")); sys.path.insert(0, str(Path(__file__).resolve().parent))
ARMONICOS = (12, 19, 24, 28, 31)
CATS = ("bass", "piano", "guitar", "vocals", "other")
ESQUEMA = "h316-v2"
EXTRA = ("pico_db", "energia", "dif_vs_fundamental", "dif_vs_armonico", "capa_octava", "duplicada_otro_stem", "mas_fuerte_que_duplicada")


def n_comb():
    import combinador as CB
    return CB.N_RASGOS


def n_rasgos():
    return n_comb() + len(EXTRA)


def cat_de(st):
    b = st.split("_")[0]
    return b if b in CATS else "other"


def mismo_evento(s1, e1, s2, e2, tol=0.05):
    if abs(s1 - s2) > tol:
        return False
    solape = min(e1, e2) - max(s1, s2)
    return solape >= 0.5 * max(1e-3, min(e1 - s1, e2 - s2))


def energia_nota(en, s, e, p, fps, p0, n_teclas):
    """Media de la energía de la tecla p en los primeros 120 ms de la nota; 0 si no hay datos. Nunca NaN."""
    k = int(p) - p0
    T = en.shape[0]
    a = int(np.floor(max(0.0, s) * fps))
    b = int(np.ceil(min(e, s + 0.12) * fps))
    b = max(b, a + 1)
    if not 0 <= k < n_teclas or a >= T:
        return 0.0
    seg = en[a:min(T, b), k]
    v = float(np.mean(seg)) if seg.size else 0.0
    return v if np.isfinite(v) else 0.0


def rasgos_cancion(d: Path, forzar=False):
    import combinador as CB
    import ia_a_midi
    import transcriptor as T
    dest = d / "salida" / "h316.npz"
    if dest.exists() and not forzar:
        z = np.load(dest, allow_pickle=False)
        if str(z["esquema"]) == ESQUEMA:
            return
    filas, cands, stems, tiempos = [], [], [], {}
    for st in sorted((d / "salida" / "stems").glob("*.wav")):
        if st.stem.startswith("drums") or ia_a_midi.es_silencio(st):
            continue
        cat = cat_de(st.stem)
        t0 = time.time()
        bp, ia, X, on, fr = CB.lecturas(st, cat)
        tiempos[st.stem] = time.time() - t0
        c = CB.candidatas(bp, ia)
        if not c:
            continue
        F = CB.rasgos(c, X, on, fr, cat)
        assert F.shape[1] == n_comb(), "combinador.rasgos cambió de tamaño"
        en = np.nan_to_num(X[5].astype(np.float32))
        S = np.array([x[0] for x in c], float); E = np.array([x[1] for x in c], float); P = np.array([x[2] for x in c], int)
        ener = np.array([energia_nota(en, s, e, p, T.FPS, T.P0, T.NP) for s, e, p in zip(S, E, P)])
        ext = []
        for i, (s, e, p) in enumerate(zip(S, E, P)):
            vec = [energia_nota(en, s, e, q, T.FPS, T.P0, T.NP) for q in (p - 2, p - 1, p + 1, p + 2) if 0 <= q - T.P0 < T.NP]
            pico = ener[i] - max(vec) if vec else 0.0
            son = (S <= s + 0.03) & (E > s + 0.03); son[i] = False
            dif = p - P
            fund = son & np.isin(dif, ARMONICOS)            # q sería la fundamental de p
            arm = son & np.isin(-dif, ARMONICOS)            # q sería un armónico de p
            d_fund = float(np.max(ener[fund] - ener[i])) if fund.any() else -2.0
            d_arm = float(np.max(ener[i] - ener[arm])) if arm.any() else -2.0
            a_la_vez = np.abs(S - s) <= 0.05; a_la_vez[i] = False
            capa = float(np.any(a_la_vez & np.isin(np.abs(dif), (12, 24))))
            ext.append([pico, ener[i], d_fund, d_arm, capa])
        filas.append(np.hstack([F, np.array(ext, np.float32)]))
        cands += [[x[0], x[1], x[2], x[4], x[5]] for x in c]; stems += [st.stem] * len(c)
    if filas:
        Xall = np.vstack(filas); C = np.array(cands, float); st_arr = np.array(stems, dtype="U32")
        ener_all = Xall[:, n_comb() + EXTRA.index("energia")]
        dup = np.zeros(len(C)); fuerte = np.ones(len(C))
        for i in range(len(C)):
            otros = [j for j in np.where((C[:, 2] == C[i, 2]) & (st_arr != st_arr[i]))[0]
                     if mismo_evento(C[i, 0], C[i, 1], C[j, 0], C[j, 1])]
            if otros:
                dup[i] = 1; fuerte[i] = float(ener_all[i] >= ener_all[otros].max())
        Xall = np.hstack([Xall, dup[:, None], fuerte[:, None]]).astype(np.float32)
    else:
        Xall = np.zeros((0, n_rasgos()), np.float32); C = np.zeros((0, 5)); st_arr = np.zeros(0, dtype="U32")
    Xall = np.nan_to_num(Xall, nan=0.0, posinf=0.0, neginf=0.0)
    assert Xall.shape[1] == n_rasgos(), (Xall.shape, n_rasgos())
    np.savez_compressed(dest, X=Xall, cands=C, stems=st_arr, tiempos=json.dumps(tiempos), esquema=ESQUEMA)


# ----------------------------------------------------------------------------- etiquetas (por stem, uno a uno)
def reparto_verdad(d: Path, stems: list[str]) -> list:
    """Cada nota real -> stem separado donde más energía tiene en su tecla (primeros 200 ms). Lista [s, e, p, stem]."""
    import librosa
    v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
    ref = [[n[0], n[1], int(n[2])] for c, x in v["verdad"].items() if c != "drums" for n in x]
    if len(stems) == 1:
        return [r + [stems[0]] for r in ref]
    dbs = {}
    for st in stems:
        y, _ = librosa.load(str(d / "salida" / "stems" / f"{st}.wav"), sr=22050, mono=True)
        dbs[st] = 20 * np.log10(np.abs(librosa.cqt(y, sr=22050, hop_length=256, fmin=librosa.midi_to_hz(21), n_bins=88)) + 1e-6)
    fps = 22050 / 256
    out = []
    for s, e, p in ref:
        k = p - 21; a = int(s * fps); b = max(a + 2, int(min(e, s + 0.2) * fps))
        mejor = max(stems, key=lambda st: float(dbs[st][k, a:b].mean()) if 0 <= k < 88 and a < dbs[st].shape[1] else -1e9)
        out.append([s, e, p, mejor])
    return out


def etiquetas(d: Path, C, stems_cand) -> np.ndarray:
    stems = sorted({str(x) for x in stems_cand})
    ref = reparto_verdad(d, stems)
    y = np.zeros(len(C), np.int8)
    for st in stems:
        ic = [i for i in range(len(C)) if str(stems_cand[i]) == st]
        ir = [j for j, r in enumerate(ref) if r[3] == st]
        pares = sorted((abs(C[i, 0] - ref[j][0]), i, j) for i in ic for j in ir
                       if int(C[i, 2]) == ref[j][2] and abs(C[i, 0] - ref[j][0]) <= 0.05)
        usadas_c, usadas_r = set(), set()
        for _, i, j in pares:
            if i not in usadas_c and j not in usadas_r:
                y[i] = 1; usadas_c.add(i); usadas_r.add(j)
    return y


# ----------------------------------------------------------------------------- decisión
def motivo(x, nombres):
    f = dict(zip(nombres, x))
    m = []
    m.append("la dan las dos redes" if f.get("c00", 0) and f.get("c01", 0) else "solo Basic Pitch" if f.get("c00", 0) else "solo el transcriptor propio")
    if f["dif_vs_fundamental"] > -2: m.append(f"coincide con un armónico de otra nota (dif. {f['dif_vs_fundamental']:+.2f})")
    if f["capa_octava"]: m.append("posible capa de octava de otra nota del mismo stem")
    if f["duplicada_otro_stem"]: m.append("también aparece en otro stem")
    m.append(f"pico {f['pico_db']:+.2f}")
    return "; ".join(m)


def decidir(C, st, p, u_alta, u_baja, X=None):
    """(aceptadas, propuestas). Entre stems DISTINTOS, el mismo evento (misma altura, mismo evento) se queda una vez."""
    nombres = [f"c{i:02d}" for i in range(n_comb())] + list(EXTRA)
    orden = np.argsort(-p); tomadas = []; ac, pr = [], []
    for i in orden:
        if p[i] < u_baja:
            break
        s, e, q, sti = float(C[i, 0]), float(C[i, 1]), int(C[i, 2]), str(st[i])
        if any(q == q2 and sti != st2 and mismo_evento(s, e, s2, e2) for s2, e2, q2, st2 in tomadas):
            continue
        tomadas.append((s, e, q, sti))
        fila = [s, e, q, sti, float(p[i])]
        if p[i] >= u_alta:
            ac.append(fila)
        else:
            pr.append(fila + [motivo(X[i], nombres) if X is not None else ""])
    return ac, pr


# ----------------------------------------------------------------------------- métricas (TP/FP/FN explícitos)
def metricas(est, d: Path):
    """est: [[s, e, p, ...]]. Emparejamiento uno a uno (mir_eval vía pruebas/metricas.emparejar, que devuelve pares
    (índice_referencia, índice_estimación) aunque su docstring diga lo contrario; lo fija una prueba)."""
    from metricas import emparejar
    v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
    ref = [[n[0], n[1], int(n[2])] for c, x in v["verdad"].items() if c != "drums" for n in x]
    pares = emparejar([list(e[:3]) for e in est], ref)
    ref_emp = {int(i) for i, _ in pares}; est_emp = {int(j) for _, j in pares}
    tp = len(pares); fp = len(est) - tp; fn = len(ref) - tp
    R = np.array(ref, float).reshape(-1, 3)
    octava = sum(1 for j, e in enumerate(est) if j not in est_emp and len(R) and
                 np.any((np.abs(R[:, 0] - e[0]) <= 0.05) & np.isin(np.abs(R[:, 2] - e[2]), (12, 24))))
    dup = sum(1 for j in range(len(est)) for k in range(j) if int(est[j][2]) == int(est[k][2]) and
              mismo_evento(est[j][0], est[j][1], est[k][0], est[k][1]))
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "n_ref": len(ref), "n_est": len(est), "precision": p, "recall": r,
            "f1": 2 * p * r / max(1e-9, p + r), "errores_octava": octava, "duplicados": dup,
            "ref_emparejadas": sorted(ref_emp)}


# ----------------------------------------------------------------------------- datos
def cargar(bancos):
    out = []
    for b in bancos:
        for d in sorted(Path(b).iterdir()):
            f = d / "salida" / "h316.npz"
            if f.exists():
                z = np.load(f, allow_pickle=False)
                if str(z["esquema"]) != ESQUEMA or z["X"].shape[1] != n_rasgos():
                    raise ValueError(f"{f}: rasgos de otro esquema ({z['esquema']}); recalcular con «rasgos»")
                out.append((d, z["X"], z["cands"], z["stems"], json.loads(str(z["tiempos"]))))
    return out


def origen(d: Path):
    """Identidad de la partitura de una canción: semilla si existe; si no, el uid; si no, la ruta."""
    v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
    return str(v.get("semilla") or v.get("uid") or d.resolve())


def comprobar_particiones(**grupos):
    vistos = {}
    for nombre, datos in grupos.items():
        for x in datos:
            o = origen(x[0])
            if o in vistos and vistos[o] != nombre:
                raise ValueError(f"la partitura {o} está en «{vistos[o]}» y en «{nombre}»: fuga de datos")
            vistos[o] = nombre


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=("rasgos", "entrenar", "evaluar")); ap.add_argument("bancos", nargs="*")
    ap.add_argument("--entreno", nargs="*", default=[]); ap.add_argument("--validacion", nargs="*", default=[])
    ap.add_argument("--prueba", nargs="*", default=[]); ap.add_argument("--modelo"); ap.add_argument("--json")
    ap.add_argument("--forzar", action="store_true")
    a = ap.parse_args()
    if a.orden == "rasgos":
        for b in a.bancos:
            for d in sorted(Path(b).iterdir()):
                if (d / "salida" / "stems").exists() and (d / "verdad.json").exists():
                    rasgos_cancion(d, a.forzar); print("rasgos", d.name, flush=True)
    elif a.orden == "entrenar":
        from sklearn.ensemble import HistGradientBoostingClassifier
        import joblib
        tr, va = cargar(a.entreno), cargar(a.validacion)
        if not tr or not va:
            ap.error("hacen falta canciones de entrenamiento Y de validación")
        comprobar_particiones(entreno=tr, validacion=va)
        X = np.vstack([x[1] for x in tr]); y = np.concatenate([etiquetas(x[0], x[2], x[3]) for x in tr])
        if len(np.unique(y)) < 2:
            raise ValueError("el entrenamiento solo tiene una clase")
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, y)
        pv = [m.predict_proba(x[1])[:, 1] if len(x[1]) else np.zeros(0) for x in va]
        f1 = {}
        for u in np.round(np.arange(0.2, 0.81, 0.05), 2):
            f1[float(u)] = float(np.mean([metricas(decidir(x[2], x[3], p, u, u)[0], x[0])["f1"] for x, p in zip(va, pv)]))
        u_alta = max(f1, key=f1.get)
        # u_baja: el umbral MÁS BAJO cuyas propuestas añaden aciertos con precisión >= 30 % (se recorren todos)
        prec = {}
        for u in np.round(np.arange(0.05, u_alta, 0.05), 2):
            tp_ac = tp_tot = n_pr = 0
            for x, p in zip(va, pv):
                ac, pr = decidir(x[2], x[3], p, u_alta, float(u))
                tp_ac += metricas(ac, x[0])["tp"]; tp_tot += metricas(ac + pr, x[0])["tp"]; n_pr += len(pr)
            prec[float(u)] = (tp_tot - tp_ac) / n_pr if n_pr else None
        validos = [u for u, v in prec.items() if v is not None and v >= 0.30]
        u_baja = min(validos) if validos else u_alta
        joblib.dump({"modelo": m, "esquema": ESQUEMA, "u_alta": u_alta, "u_baja": u_baja, "f1_validacion_por_umbral": f1,
                     "precision_propuestas_validacion": prec, "entreno": [str(x[0]) for x in tr],
                     "validacion": [str(x[0]) for x in va]}, a.modelo)
        print(f"u_alta {u_alta:.2f} (F1 de AJUSTE en validación {f1[u_alta]:.3f}, no es una estimación de prueba) · u_baja {u_baja:.2f}")
    elif a.orden == "evaluar":
        import joblib
        M = joblib.load(a.modelo); m = M["modelo"]
        if M["esquema"] != ESQUEMA:
            raise ValueError("modelo de otro esquema de rasgos")
        prueba = cargar(a.prueba)
        usados = {origen(Path(x)) for x in M["entreno"] + M["validacion"]}
        fuga = [str(x[0]) for x in prueba if origen(x[0]) in usados]
        if fuga:
            raise ValueError(f"canciones de prueba usadas al entrenar o ajustar: {fuga[:3]}")
        res = {}
        for d, X, C, st, tiempos in prueba:
            t0 = time.time(); p = m.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
            ac, pr = decidir(C, st, p, M["u_alta"], M["u_baja"], X); t_val = time.time() - t0
            lb = json.loads((d / "salida" / "linea_base.json").read_text(encoding="utf-8"))
            sis = {"basic_pitch": [[n[0], n[1], int(n[2])] for x in lb.values() for n in x["bp"]],
                   "propio": [[n[0], n[1], int(n[2])] for x in lb.values() for n in x["propio"]],
                   "hibrido": [x[:3] for x in ac]}
            r = {k: metricas(v, d) for k, v in sis.items()}
            bp_ok = set(r["basic_pitch"]["ref_emparejadas"])
            for k in r:
                mio = set(r[k]["ref_emparejadas"])
                r[k]["conserva_de_bp"] = len(bp_ok & mio) / max(1, len(bp_ok))
                r[k]["destruidas_de_bp"] = len(bp_ok - mio); r[k]["recuperadas_sobre_bp"] = len(mio - bp_ok)
                r[k].pop("ref_emparejadas")
            con = metricas([x[:3] for x in ac + pr], d)
            r["propuestas"] = {"n": len(pr), "aciertos_que_anaden": con["tp"] - r["hibrido"]["tp"],
                               "precision": (con["tp"] - r["hibrido"]["tp"]) / len(pr) if pr else None,
                               "recall_si_se_aceptaran_todas": con["recall"], "ejemplos": pr[:5]}
            r["latencia_s"] = {"lecturas_bp_y_propio": float(sum(tiempos.values())), "validador": t_val}
            res[f"{d.parent.name}/{d.name}"] = r
            print(d.parent.name, d.name, " · ".join(f"{k} F1 {v['f1']:.3f} R {v['recall']:.2f}" for k, v in r.items() if "f1" in v), flush=True)
        if a.json:
            Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
