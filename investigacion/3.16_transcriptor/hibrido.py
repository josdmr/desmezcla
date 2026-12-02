#!/usr/bin/env python3
"""
3.16 · Híbrido experimental «H316» (fuera de producción): Basic Pitch + transcriptor propio + validador.

1. Candidatas por stem: unión de Basic Pitch (como en la app) y del transcriptor propio con umbrales bajos
   (combinador.lecturas / combinador.candidatas).
2. Validador (gradient boosting) con las 28 medidas del combinador (quién la encontró, probabilidades de las dos redes,
   energía de la tecla, de su octava y su quinta, subida, duración, simultaneidad...) MÁS:
     - pico de energía frente a teclas vecinas
     - ¿coincide con un armónico (8.ª, 12.ª, 15.ª, 17.ª, 19.ª) de otra candidata que suena y es más fuerte?
     - ¿es la fundamental de otra candidata que suena?
     - ¿es capa de octava (±12/24) de otra candidata del mismo stem que empieza a la vez?
     - ¿la misma altura está en otro stem a ±50 ms? ¿cuál de las dos es más fuerte?
3. Salida en tres grupos (nada se incorpora a la fuerza):
     aceptadas   p >= u_alta   -> irían al MIDI
     propuestas  u_baja <= p < u_alta -> lista aparte, con su probabilidad y su motivo, para revisarlas en el editor
     descartadas el resto
   Las duplicadas (misma altura a ±50 ms en otro stem) se quedan solo una vez: la de mayor probabilidad.

  python hibrido.py rasgos  carpeta_banco [...]                  calcula y guarda salida/h316.npz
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
H = (12, 19, 24, 28, 31)
CATS = ("bass", "piano", "guitar", "vocals", "other")


def cat_de(st):
    b = st.split("_")[0]
    return b if b in CATS else "other"


def rasgos_cancion(d: Path):
    import combinador as CB
    import transcriptor as T
    dest = d / "salida" / "h316.npz"
    if dest.exists():
        return
    filas, cands, stems, tiempos = [], [], [], {}
    for st in sorted((d / "salida" / "stems").glob("*.wav")):
        if st.stem.startswith("drums"):
            continue
        import ia_a_midi
        if ia_a_midi.es_silencio(st):
            continue
        cat = cat_de(st.stem)
        t0 = time.time()
        bp, ia, X, on, fr = CB.lecturas(st, cat)
        tiempos[st.stem] = time.time() - t0
        c = CB.candidatas(bp, ia)
        if not c:
            continue
        F = CB.rasgos(c, X, on, fr, cat)
        en = X[5].astype(np.float32)
        Tn = en.shape[0]
        ext = []
        S = np.array([x[0] for x in c]); E = np.array([x[1] for x in c]); P = np.array([x[2] for x in c])
        energia = np.array([en[int(s * T.FPS):max(int(s * T.FPS) + 1, int(min(e, s + 0.12) * T.FPS)), p - T.P0].mean()
                            if 0 <= p - T.P0 < T.NP and int(s * T.FPS) < Tn else 0.0 for s, e, p in zip(S, E, P)])
        for i, (s, e, p) in enumerate(zip(S, E, P)):
            k = p - T.P0; a = int(s * T.FPS); b = min(Tn, max(a + 2, int(min(e, s + 0.12) * T.FPS)))
            vec = [en[a:b, j].mean() for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < T.NP and a < Tn]
            pico = float(energia[i] - max(vec)) if vec else 0.0
            son = (S <= s + 0.03) & (E > s + 0.03); son[i] = False
            mismo = np.abs(S - s) <= 0.05; mismo[i] = False
            d_ = p - P
            arm_mas_fuerte = bool(np.any(son & np.isin(d_, H) & (energia > energia[i])))
            fundamental_de = bool(np.any(son & np.isin(-d_, H)))
            capa_oct = bool(np.any(mismo & np.isin(np.abs(d_), (12, 24))))
            ext.append([pico, float(arm_mas_fuerte), float(fundamental_de), float(capa_oct)])
        filas.append(np.hstack([F, np.array(ext, np.float32)]))
        cands += [[x[0], x[1], x[2], x[4], x[5]] for x in c]; stems += [st.stem] * len(c)
    if not filas:
        np.savez_compressed(dest, X=np.zeros((0, 32)), cands=np.zeros((0, 5)), stems=np.array([]), tiempos=json.dumps(tiempos))
        return
    Xall = np.vstack(filas)
    C = np.array(cands, float); st_arr = np.array(stems)
    # duplicado en otro stem (misma altura a ±50 ms) y si esta es la más fuerte de las dos
    dup = np.zeros(len(C)); mas_fuerte = np.ones(len(C))
    ener_col = Xall[:, 9]
    for i in range(len(C)):
        m = (C[:, 2] == C[i, 2]) & (np.abs(C[:, 0] - C[i, 0]) <= 0.05) & (st_arr != st_arr[i])
        if m.any():
            dup[i] = 1; mas_fuerte[i] = float(ener_col[i] >= ener_col[m].max())
    Xall = np.hstack([Xall, dup[:, None], mas_fuerte[:, None]]).astype(np.float32)
    np.savez_compressed(dest, X=Xall, cands=C, stems=st_arr, tiempos=json.dumps(tiempos))


def etiquetas(d: Path, C):
    v = json.loads((d / "verdad.json").read_text())
    ref = {}
    for c, x in v["verdad"].items():
        if c == "drums":
            continue
        for n in x:
            ref.setdefault(int(n[2]), []).append(n[0])
    ref = {k: np.array(x) for k, x in ref.items()}
    return np.array([1 if int(p) in ref and np.min(np.abs(ref[int(p)] - s)) <= 0.05 else 0 for s, e, p, _, _ in C], np.int8)


def cargar(bancos):
    out = []
    for b in bancos:
        for d in sorted(Path(b).iterdir()):
            f = d / "salida" / "h316.npz"
            if f.exists():
                z = np.load(f, allow_pickle=True)
                out.append((d, z["X"], z["cands"], z["stems"], json.loads(str(z["tiempos"]))))
    return out


def decidir(C, st, p, u_alta, u_baja):
    """Devuelve (aceptadas, propuestas) sin duplicados entre stems (se queda la de mayor probabilidad)."""
    orden = np.argsort(-p); tomadas = []; ac, pr = [], []
    for i in orden:
        if p[i] < u_baja:
            break
        s, e, q = C[i, 0], C[i, 1], int(C[i, 2])
        if any(abs(s - t) <= 0.05 and q == r for t, r in tomadas):
            continue
        tomadas.append((s, q))
        (ac if p[i] >= u_alta else pr).append([float(s), float(e), q, str(st[i]), float(p[i])])
    return ac, pr


def metricas(est, d: Path):
    """P, R, F1, falsas, faltantes, errores de octava, duplicados (misma altura a ±50 ms dos veces)."""
    from metricas import emparejar
    v = json.loads((d / "verdad.json").read_text())
    ref = [[n[0], n[1], int(n[2])] for c, x in v["verdad"].items() if c != "drums" for n in x]
    par = emparejar([e[:3] for e in est], ref)
    tp = len(par); okj = {j for _, j in par}
    R = np.array(ref, float)
    octava = sum(1 for j, e in enumerate(est) if j not in okj and np.any((np.abs(R[:, 0] - e[0]) <= 0.05) & np.isin(np.abs(R[:, 2] - e[2]), (12, 24))))
    E = np.array([e[:3] for e in est], float) if est else np.zeros((0, 3))
    dup = 0
    for j in range(len(E)):
        dup += int(np.any((E[:j, 2] == E[j, 2]) & (np.abs(E[:j, 0] - E[j, 0]) <= 0.05)))
    p = tp / max(1, len(est)); r = tp / max(1, len(ref))
    return {"f1": 2 * p * r / max(1e-9, p + r), "precision": p, "recall": r, "falsas": len(est) - tp, "faltantes": len(ref) - tp,
            "errores_octava": octava, "duplicados": dup, "acertadas_idx": sorted(i for i, _ in par), "n_ref": len(ref)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden"); ap.add_argument("bancos", nargs="*")
    ap.add_argument("--entreno", nargs="*", default=[]); ap.add_argument("--validacion", nargs="*", default=[])
    ap.add_argument("--prueba", nargs="*", default=[]); ap.add_argument("--modelo"); ap.add_argument("--json")
    a = ap.parse_args()
    if a.orden == "rasgos":
        for b in a.bancos:
            for d in sorted(Path(b).iterdir()):
                if (d / "salida" / "stems").exists() and (d / "verdad.json").exists():
                    rasgos_cancion(d); print("rasgos", d.name, flush=True)
    elif a.orden == "entrenar":
        from sklearn.ensemble import HistGradientBoostingClassifier
        import joblib
        tr = cargar(a.entreno); va = cargar(a.validacion)
        X = np.vstack([x[1] for x in tr]); y = np.concatenate([etiquetas(x[0], x[2]) for x in tr])
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, y)
        # umbrales SOLO con validación: u_alta maximiza F1 medio; u_baja = la más baja cuyas propuestas aciertan >= 30 %
        mejores = []
        for u in np.arange(0.2, 0.81, 0.05):
            f = [metricas(decidir(x[2], x[3], m.predict_proba(x[1])[:, 1], u, u)[0], x[0])["f1"] for x in va]
            mejores.append((float(np.mean(f)), float(u)))
        u_alta = max(mejores)[1]
        u_baja = u_alta
        for u in np.arange(u_alta - 0.05, 0.04, -0.05):
            prop = [decidir(x[2], x[3], m.predict_proba(x[1])[:, 1], u_alta, u)[1] for x in va]
            ok = n = 0
            for x, pr in zip(va, prop):
                yy = etiquetas(x[0], np.array([[s, e, q, 0, 0] for s, e, q, *_ in pr])) if pr else []
                ok += int(np.sum(yy)); n += len(pr)
            if n and ok / n >= 0.30:
                u_baja = float(u)
            else:
                break
        joblib.dump({"modelo": m, "u_alta": u_alta, "u_baja": u_baja, "f1_validacion": mejores,
                     "entreno": [str(x[0]) for x in tr], "validacion": [str(x[0]) for x in va]}, a.modelo)
        print(f"u_alta {u_alta:.2f} · u_baja {u_baja:.2f} · F1 validación {max(mejores)[0]:.3f}")
    elif a.orden == "evaluar":
        import joblib
        M = joblib.load(a.modelo); m = M["modelo"]
        res = {}
        for d, X, C, st, tiempos in cargar(a.prueba):
            t0 = time.time(); p = m.predict_proba(X)[:, 1] if len(X) else np.zeros(0)
            ac, pr = decidir(C, st, p, M["u_alta"], M["u_baja"]); t_val = time.time() - t0
            lb = json.loads((d / "salida" / "linea_base.json").read_text())
            sis = {"basic_pitch": [[n[0], n[1], int(n[2])] for x in lb.values() for n in x["bp"]],
                   "propio": [[n[0], n[1], int(n[2])] for x in lb.values() for n in x["propio"]],
                   "hibrido_aceptadas": [x[:3] for x in ac], "hibrido_aceptadas+propuestas": [x[:3] for x in ac + pr]}
            try:
                import combinador as CB
                if CB.disponible():
                    sis["combinador_actual"] = [[n[0], n[1], int(n[2])] for st_ in sorted((d / "salida" / "stems").glob("*.wav"))
                                                if not st_.stem.startswith("drums") for n in CB.combinar(st_, cat_de(st_.stem))]
            except Exception as e:      # el combinador guardado es opcional
                print("combinador:", e)
            r = {k: metricas(v, d) for k, v in sis.items()}
            bp_ok = set(r["basic_pitch"]["acertadas_idx"])
            for k in r:
                r[k]["conserva_de_bp"] = len(bp_ok & set(r[k]["acertadas_idx"])) / max(1, len(bp_ok))
                r[k]["destruidas_de_bp"] = len(bp_ok - set(r[k]["acertadas_idx"]))
                r[k].pop("acertadas_idx")
            pr_y = etiquetas(d, np.array([[s, e, q, 0, 0] for s, e, q, *_ in pr])) if pr else np.zeros(0)
            r["propuestas"] = {"n": len(pr), "aciertan": int(np.sum(pr_y)), "precision": float(np.mean(pr_y)) if len(pr_y) else None}
            r["latencia_s"] = {"lecturas_bp_y_propio": float(sum(tiempos.values())), "validador": t_val}
            res[f"{d.parent.name}/{d.name}"] = r
            print(d.parent.name, d.name, " · ".join(f"{k} F1 {v['f1']:.3f} R {v['recall']:.2f}" for k, v in r.items() if "f1" in v), flush=True)
        if a.json:
            Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
