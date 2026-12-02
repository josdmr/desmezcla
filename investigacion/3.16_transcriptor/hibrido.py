#!/usr/bin/env python3
"""
3.16 · Híbrido experimental «H316» (fuera de producción): Basic Pitch + transcriptor propio + validador.

1. Candidatas por stem: unión de Basic Pitch (como en la app) y del transcriptor propio con umbrales bajos
   (combinador.lecturas y combinador.candidatas, sin cambios).
2. Rasgos: las 28 medidas de combinador.rasgos y además (EXTRA):
     pico_db_aprox            (energía de la tecla - la mayor de sus vecinas ±1, ±2) × 80 (ESCALA_DB). El canal 5 de las entradas del
                              transcriptor es (dB - dB_ref + 80) / 80 recortado a [0, 1,2]: la diferencia × 80 son dB
                              salvo donde hay recorte (por eso «aprox»).
     energia                  canal 5 (dB normalizados), primeros 120 ms
     fraccion_recortada       fracción de cuadros de la nota en el recorte (0 o 1,2): ahí las diferencias × 80 no son dB exactos
     dif_vs_fundamental_db    max(energía(q) - energía propia) × 80 entre candidatas q que suenan y p - q en ARMONICOS (si no, -200)
     dif_vs_armonico_db       max(energía propia - energía(q)) × 80 entre candidatas q que suenan y q - p en ARMONICOS (si no, -200)
     capa_octava              otra candidata del MISMO stem a ±12/±24, con inicio a ±50 ms y que sigue sonando (solape > 0)
     duplicada_otro_stem      misma altura y mismo evento (inicio a ±50 ms y solape >= 50 % de la más corta) en OTRO stem
     mas_fuerte_que_duplicada 1 si hay duplicada y esta es la más fuerte; 0 si no hay duplicada o es más débil
   La coincidencia de altura con un armónico es una pista, no una prueba.
   El esquema es una huella de combinador.py, transcriptor.py, ia_a_midi.py, este archivo, el modelo propio y la versión de
   Basic Pitch; cada h316.npz guarda además el MD5 de sus stems y de verdad.json. Si algo cambia, los rasgos se rechazan.
3. Etiqueta de entrenamiento: cada nota real se asigna al stem separado donde más suena (todos los stems de
   salida/stems salvo batería, tengan candidatas o no); las notas ambiguas o no medibles quedan sin asignar y las
   candidatas que coinciden con ellas se EXCLUYEN del entrenamiento (reparto_verdad). Dentro de cada stem, emparejamiento
   bipartito ÓPTIMO (máximo número de pares; a igualdad, menor error de inicio) entre candidatas y notas reales.
   Las propuestas se valoran por las referencias NUEVAS que recuperan (y las que se pierden), no restando TP.
4. Salida: aceptadas (p >= u_alta), propuestas (u_baja <= p < u_alta, con motivos; nunca se incorporan solas), descartadas.
   Entre stems distintos, el mismo evento se queda una sola vez.
5. Evaluación por canción: TP, FP, FN explícitos (mir_eval uno a uno, sin mirar el stem); errores de octava = emparejamiento
   óptimo entre estimaciones NO emparejadas y referencias NO emparejadas a ±12/±24 y ±50 ms; duplicados.

  python hibrido.py rasgos carpeta_banco [...] [--forzar]
  python hibrido.py entrenar --entreno b1 [...] --validacion b2 [...] --modelo ruta.joblib
  python hibrido.py evaluar --modelo ruta.joblib --prueba b3 [...] --json res.json
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(BASE)); sys.path.insert(0, str(BASE / "pruebas")); sys.path.insert(0, str(Path(__file__).resolve().parent))
ARMONICOS = (12, 19, 24, 28, 31)
CATS = ("bass", "piano", "guitar", "vocals", "other")
EXTRA = ("pico_db_aprox", "energia", "fraccion_recortada", "dif_vs_fundamental_db", "dif_vs_armonico_db", "capa_octava",
         "duplicada_otro_stem", "mas_fuerte_que_duplicada")
TOL = 0.05
SIN_RELACION_DB = -200.0          # valor de dif_vs_* cuando no hay ninguna candidata con esa relación
MARGEN_STEM_DB = 3.0              # si el 2.º stem está a menos de 3 dB del 1.º, la nota real es ambigua
ESCALA_DB = 80.0                  # canal 5 = (dB - dB_ref + 80) / 80  ->  diferencia × 80 = dB (si no hay recorte)
RECORTE = (0.0, 1.2)              # límites del recorte del canal 5 en transcriptor.entradas


def archivos_dependencias() -> list[Path]:
    """Todo lo que influye en los rasgos: los módulos completos (no solo tres funciones) y el modelo propio."""
    return [BASE / "combinador.py", BASE / "transcriptor.py", BASE / "ia_a_midi.py", Path(__file__).resolve(),
            BASE / "modelos" / "transcriptor.joblib", BASE / "modelos" / "transcriptor.json"]


def esquema(archivos=None) -> str:
    h = hashlib.md5()
    for f in (archivos if archivos is not None else archivos_dependencias()):
        h.update(Path(f).name.encode()); h.update(Path(f).read_bytes() if Path(f).exists() else b"<falta>")
    try:
        import importlib.metadata as md
        h.update(md.version("basic-pitch").encode())
    except Exception:
        h.update(b"basic-pitch-?")
    return f"h316-v4-{len(EXTRA)}-{h.hexdigest()[:12]}"


def n_comb():
    import combinador as CB
    return CB.N_RASGOS


def n_rasgos():
    return n_comb() + len(EXTRA)


def cat_de(st):
    b = st.split("_")[0]
    return b if b in CATS else "other"


def mismo_evento(s1, e1, s2, e2, tol=TOL):
    if abs(s1 - s2) > tol:
        return False
    solape = min(e1, e2) - max(s1, s2)
    return solape >= 0.5 * max(1e-3, min(e1 - s1, e2 - s2))


def sanear(X):
    return np.nan_to_num(np.asarray(X, np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def validar_entradas(X, c_entrada, n_teclas):
    """Contrato de transcriptor.entradas(): X tiene forma (C_ENTRADA, T, 88) y X[5] es (tiempo, tecla) en dB normalizados
    recortados a [0, 1,2]. Se comprueba antes de calcular nada."""
    X = np.asarray(X)
    if X.ndim != 3 or X.shape[0] != c_entrada or X.shape[2] != n_teclas or X.shape[1] < 1:
        raise ValueError(f"entradas con forma inesperada {X.shape}; se esperaba ({c_entrada}, T, {n_teclas})")
    en = X[5].astype(np.float32)
    if not np.all(np.isfinite(en)):
        raise ValueError("el canal de energía tiene valores no finitos")
    if en.min() < RECORTE[0] - 1e-3 or en.max() > RECORTE[1] + 1e-3:
        raise ValueError(f"el canal de energía sale de {RECORTE}: ¿cambió su escala?")
    return en


def segmento_energia(en, s, e, p, fps, p0, n_teclas):
    """Cuadros del canal de energía (tiempo, tecla) para la tecla p en los primeros 120 ms de la nota (vacío si no hay)."""
    k = int(p) - p0
    T = en.shape[0]
    a = int(np.floor(max(0.0, s) * fps))
    b = max(a + 1, int(np.ceil(min(e, s + 0.12) * fps)))
    if not 0 <= k < n_teclas or a >= T:
        return np.zeros(0, np.float32)
    seg = en[a:min(T, b), k]
    return seg[np.isfinite(seg)]


def energia_nota(en, s, e, p, fps, p0, n_teclas):
    """Media (canal 5, dB normalizados) en los primeros 120 ms; 0 si no hay datos. Nunca NaN."""
    seg = segmento_energia(en, s, e, p, fps, p0, n_teclas)
    return float(np.mean(seg)) if seg.size else 0.0


def fraccion_recortada(en, s, e, p, fps, p0, n_teclas):
    """Fracción de cuadros en el recorte (0 o 1,2): ahí la diferencia × 80 NO son dB exactos."""
    seg = segmento_energia(en, s, e, p, fps, p0, n_teclas)
    if not seg.size:
        return 1.0
    return float(np.mean((seg <= RECORTE[0] + 1e-4) | (seg >= RECORTE[1] - 1e-4)))


def relaciones(S, E, P, ener):
    """Columnas dif_vs_fundamental_db, dif_vs_armonico_db (× ESCALA_DB) y capa_octava para candidatas de UN stem."""
    S, E, P, ener = map(np.asarray, (S, E, P, ener))
    out = np.zeros((len(S), 3), np.float32)
    for i in range(len(S)):
        s = S[i]
        son = (S <= s + 0.03) & (E > s + 0.03); son[i] = False
        dif = P[i] - P
        fund = son & np.isin(dif, ARMONICOS)
        arm = son & np.isin(-dif, ARMONICOS)
        out[i, 0] = float(np.max(ener[fund] - ener[i])) * ESCALA_DB if fund.any() else SIN_RELACION_DB
        out[i, 1] = float(np.max(ener[i] - ener[arm])) * ESCALA_DB if arm.any() else SIN_RELACION_DB
        a_la_vez = (np.abs(S - s) <= TOL) & (np.minimum(E, E[i]) - np.maximum(S, s) > 0); a_la_vez[i] = False
        out[i, 2] = float(np.any(a_la_vez & np.isin(np.abs(dif), (12, 24))))
    return out


def duplicados_entre_stems(C, st, ener):
    """(duplicada_otro_stem, mas_fuerte_que_duplicada): 0/0 si no hay duplicada."""
    dup = np.zeros(len(C), np.float32); fuerte = np.zeros(len(C), np.float32)
    for i in range(len(C)):
        otros = [j for j in np.where((C[:, 2] == C[i, 2]) & (st != st[i]))[0] if mismo_evento(C[i, 0], C[i, 1], C[j, 0], C[j, 1])]
        if otros:
            dup[i] = 1.0; fuerte[i] = float(ener[i] >= np.max(ener[otros]))
    return dup, fuerte


def huellas_datos(d: Path) -> dict:
    """MD5 de cada stem y de verdad.json: si cambian, los rasgos guardados dejan de valer."""
    out = {}
    for f in sorted((d / "salida" / "stems").glob("*.wav")) + [d / "verdad.json"]:
        out[f.name] = hashlib.md5(f.read_bytes()).hexdigest() if f.exists() else None
    return out


def rasgos_vigentes(d: Path, esq=None) -> bool:
    f = d / "salida" / "h316.npz"
    if not f.exists():
        return False
    z = np.load(f, allow_pickle=False)
    return str(z["esquema"]) == (esq or esquema()) and json.loads(str(z["huellas"])) == huellas_datos(d)


def rasgos_cancion(d: Path, forzar=False):
    import combinador as CB
    import ia_a_midi
    import transcriptor as T
    dest = d / "salida" / "h316.npz"
    ESQ = esquema()
    if not forzar and rasgos_vigentes(d, ESQ):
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
        if F.shape[1] != n_comb():
            raise ValueError("combinador.rasgos cambió de tamaño")
        en = validar_entradas(X, T.C_ENTRADA, T.NP)
        S = np.array([x[0] for x in c], float); E = np.array([x[1] for x in c], float); P = np.array([x[2] for x in c], int)
        ener = np.array([energia_nota(en, s, e, p, T.FPS, T.P0, T.NP) for s, e, p in zip(S, E, P)])
        pico, recorte = [], []
        for i, (s, e, p) in enumerate(zip(S, E, P)):
            vec = [energia_nota(en, s, e, q, T.FPS, T.P0, T.NP) for q in (p - 2, p - 1, p + 1, p + 2) if 0 <= q - T.P0 < T.NP]
            pico.append((ener[i] - max(vec)) * ESCALA_DB if vec else 0.0)
            recorte.append(fraccion_recortada(en, s, e, p, T.FPS, T.P0, T.NP))
        ext = np.column_stack([pico, ener, recorte, relaciones(S, E, P, ener)])
        filas.append(np.hstack([F, ext]))
        cands += [[x[0], x[1], x[2], x[4], x[5]] for x in c]; stems += [st.stem] * len(c)
    if filas:
        Xall = sanear(np.vstack(filas)); C = np.array(cands, float); st_arr = np.asarray(stems, dtype=str)
        dup, fuerte = duplicados_entre_stems(C, st_arr, Xall[:, n_comb() + EXTRA.index("energia")])
        Xall = np.hstack([Xall, dup[:, None], fuerte[:, None]])
    else:
        Xall = np.zeros((0, n_rasgos()), np.float32); C = np.zeros((0, 5)); st_arr = np.asarray([], dtype=str)
    Xall = sanear(Xall)
    if Xall.shape[1] != n_rasgos():
        raise ValueError((Xall.shape, n_rasgos()))
    np.savez_compressed(dest, X=Xall, cands=C, stems=st_arr, tiempos=json.dumps(tiempos), esquema=ESQ,
                        huellas=json.dumps(huellas_datos(d)))


# ----------------------------------------------------------------------------- etiquetas
def stems_separados(d: Path) -> list[str]:
    return sorted(p.stem for p in (d / "salida" / "stems").glob("*.wav") if not p.stem.startswith("drums"))


def _nivel(db, k, s, e, fps, min_cuadros=2):
    T = db.shape[1]
    a = max(0, int(np.floor(s * fps))); b = min(T, int(np.ceil(min(e, s + 0.2) * fps)))
    if not 0 <= k < db.shape[0] or b - a < min_cuadros:
        return None
    v = float(np.mean(db[k, a:b]))
    return v if np.isfinite(v) else None


def reparto_verdad(d: Path, stems: list[str] | None = None) -> list:
    """Cada nota real -> stem separado donde suena (todos los stems salvo batería, tengan candidatas o no).
    Devuelve [s, e, p, stem o None, info]. Queda SIN asignar (None, con su razón en info) si:
      - ningún stem es medible (audio vacío o demasiado corto, nota fuera del audio o de rango, valores no finitos) o
        el mejor nivel está más de 60 dB por debajo del máximo de su stem (no suena);
      - el 2.º stem está a menos de MARGEN_STEM_DB del 1.º (ambigua);
      - en el mejor stem la tecla puede ser un armónico (alguna tecla k - 12/19/24/28/31 está >= 6 dB por encima) y en otro
        stem hay un pico no armónico en esa tecla a menos de 20 dB (contaminación armónica posible)."""
    import librosa
    stems = stems if stems is not None else stems_separados(d)
    v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
    ref = [[float(n[0]), float(n[1]), int(n[2])] for c, x in v["verdad"].items() if c != "drums" for n in x]
    fps = 22050 / 256
    dbs = {}
    for st in stems:
        y, _ = librosa.load(str(d / "salida" / "stems" / f"{st}.wav"), sr=22050, mono=True)
        if y.size < 2048 or not np.all(np.isfinite(y)) or float(np.max(np.abs(y))) <= 0:
            continue                                   # stem vacío, demasiado corto o silencioso: no es medible
        dbs[st] = 20 * np.log10(np.abs(librosa.cqt(y, sr=22050, hop_length=256, fmin=librosa.midi_to_hz(21), n_bins=88)) + 1e-6)
    out = []
    for s, e, p in ref:
        k = p - 21
        niv, armonico, pico = {}, {}, {}
        for st, db in dbs.items():
            x = _nivel(db, k, s, e, fps)
            if x is None or x < float(db.max()) - 60:
                continue
            niv[st] = x
            armonico[st] = any((y := _nivel(db, k - h, s, e, fps)) is not None and y >= x + 6 for h in ARMONICOS)
            vec = [y for j in (k - 2, k - 1, k + 1, k + 2) if (y := _nivel(db, j, s, e, fps)) is not None]
            pico[st] = (not vec) or x > max(vec)
        orden = sorted(niv, key=niv.get, reverse=True)
        info = {"niveles_db": {st: round(niv[st], 1) for st in orden}}
        if not orden:
            out.append([s, e, p, None, dict(info, razon="ningún stem medible")]); continue
        if len(orden) >= 2:
            info["margen_db"] = round(niv[orden[0]] - niv[orden[1]], 1)
            if info["margen_db"] < MARGEN_STEM_DB:
                out.append([s, e, p, None, dict(info, razon="ambigua: dos stems con nivel parecido")]); continue
        mejor = orden[0]
        if armonico[mejor] and any(not armonico[st] and pico[st] and niv[st] >= niv[mejor] - 20 for st in orden[1:]):
            out.append([s, e, p, None, dict(info, razon="posible armónico en el mejor stem y la nota en otro")]); continue
        out.append([s, e, p, mejor, info])
    return out


def emparejar_optimo(t_est, p_est, t_ref, p_ref, tol=TOL, relacion=lambda a, b: a == b):
    """Emparejamiento bipartito: máximo número de pares válidos (|Δt| <= tol y relacion(altura_est, altura_ref));
    a igualdad, menor suma de |Δt|. Devuelve lista de (i_est, j_ref)."""
    from scipy.optimize import linear_sum_assignment
    n, m = len(t_est), len(t_ref)
    if not n or not m:
        return []
    dt = np.abs(np.asarray(t_est, float)[:, None] - np.asarray(t_ref, float)[None, :])
    valido = (dt <= tol) & np.array([[relacion(int(a), int(b)) for b in p_ref] for a in p_est])
    if not valido.any():
        return []
    grande = (min(n, m) + 1) * (tol + 1.0)        # un par inválido cuesta más que todos los válidos juntos
    coste = np.where(valido, dt, grande)
    fi, co = linear_sum_assignment(coste)
    return [(int(i), int(j)) for i, j in zip(fi, co) if valido[i, j]]


def etiquetas(d: Path, C, stems_cand):
    """(y, ignorar). y: 1 si la candidata empareja (bipartito óptimo) con una nota real asignada a SU stem.
    ignorar: candidatas que coinciden (misma altura, ±50 ms) con una nota real que quedó SIN asignar (ambigua o no medible):
    no se usan para entrenar, porque no se sabe si son positivas."""
    ref = reparto_verdad(d)
    y = np.zeros(len(C), np.int8); ignorar = np.zeros(len(C), bool)
    sin_asignar = [r for r in ref if r[3] is None]
    for i in range(len(C)):
        ignorar[i] = any(int(C[i, 2]) == r[2] and abs(C[i, 0] - r[0]) <= TOL for r in sin_asignar)
    for st in sorted({str(x) for x in stems_cand}):
        ic = [i for i in range(len(C)) if str(stems_cand[i]) == st]
        ir = [j for j, r in enumerate(ref) if r[3] == st]
        pares = emparejar_optimo([C[i, 0] for i in ic], [C[i, 2] for i in ic], [ref[j][0] for j in ir], [ref[j][2] for j in ir])
        for a, _ in pares:
            y[ic[a]] = 1; ignorar[ic[a]] = False
    return y, ignorar


def aporte_propuestas(ac, pr, d: Path) -> dict:
    """Qué referencias recuperan las propuestas: por CONJUNTOS de referencias emparejadas, no restando TP (añadir notas
    puede cambiar qué referencia empareja cada estimación)."""
    a = set(metricas(ac, d)["ref_emparejadas"]); t = set(metricas(ac + pr, d)["ref_emparejadas"])
    nuevas, perdidas = t - a, a - t
    return {"n": len(pr), "referencias_nuevas": len(nuevas), "referencias_perdidas": len(perdidas),
            "precision": len(nuevas) / len(pr) if pr else None}


# ----------------------------------------------------------------------------- decisión
def motivo(x, nombres):
    f = dict(zip(nombres, x))
    m = ["la dan las dos redes" if f["c00"] and f["c01"] else "solo Basic Pitch" if f["c00"] else "solo el transcriptor propio"]
    if f["dif_vs_fundamental_db"] > SIN_RELACION_DB:
        m.append(f"coincide con un armónico de otra nota ({f['dif_vs_fundamental_db']:+.1f} dB aprox.)")
    if f["capa_octava"]:
        m.append("posible capa de octava de otra nota del mismo stem")
    if f["duplicada_otro_stem"]:
        m.append("también aparece en otro stem")
    m.append(f"pico {f['pico_db_aprox']:+.1f} dB aprox." + (" (con recorte)" if f["fraccion_recortada"] > 0.5 else ""))
    return "; ".join(m)


def decidir(C, st, p, u_alta, u_baja, X=None):
    """(aceptadas, propuestas). Entre stems DISTINTOS, el mismo evento se queda una vez (la de mayor probabilidad)."""
    C = np.asarray(C, float); p = np.asarray(p, float); st = np.asarray(st)
    if C.ndim != 2 or C.shape[1] < 3 or len(C) != len(st) or len(C) != len(p) or (X is not None and len(X) != len(C)):
        raise ValueError("dimensiones incompatibles en decidir()")
    if not np.all(np.isfinite(p)) or (len(p) and (p.min() < 0 or p.max() > 1)):
        raise ValueError("probabilidades fuera de [0, 1] o no finitas")
    if not (0.0 <= u_baja <= u_alta <= 1.0):
        raise ValueError(f"umbrales inválidos: u_baja={u_baja}, u_alta={u_alta}")
    nombres = [f"c{i:02d}" for i in range(n_comb())] + list(EXTRA) if X is not None else None
    orden = np.argsort(-p, kind="stable"); tomadas = []; ac, pr = [], []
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


# ----------------------------------------------------------------------------- métricas
def metricas(est, d: Path):
    """TP/FP/FN con mir_eval (pruebas/metricas.emparejar devuelve pares (índice_referencia, índice_estimación) aunque su
    docstring diga lo contrario; lo fija una prueba). Errores de octava: emparejamiento óptimo entre estimaciones y
    referencias NO emparejadas a ±12/±24 semitonos y ±50 ms."""
    from metricas import emparejar
    v = json.loads((d / "verdad.json").read_text(encoding="utf-8"))
    ref = [[n[0], n[1], int(n[2])] for c, x in v["verdad"].items() if c != "drums" for n in x]
    pares = emparejar([list(e[:3]) for e in est], ref)
    ref_emp = {int(i) for i, _ in pares}; est_emp = {int(j) for _, j in pares}
    tp = len(pares); fp = len(est) - tp; fn = len(ref) - tp
    ie = [j for j in range(len(est)) if j not in est_emp]; ir = [i for i in range(len(ref)) if i not in ref_emp]
    octava = len(emparejar_optimo([est[j][0] for j in ie], [est[j][2] for j in ie], [ref[i][0] for i in ir], [ref[i][2] for i in ir],
                                  relacion=lambda a, b: abs(a - b) in (12, 24)))
    dup = sum(1 for j in range(len(est)) for k in range(j) if int(est[j][2]) == int(est[k][2]) and
              mismo_evento(est[j][0], est[j][1], est[k][0], est[k][1]))
    p = tp / max(1, tp + fp); r = tp / max(1, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "n_ref": len(ref), "n_est": len(est), "precision": p, "recall": r,
            "f1": 2 * p * r / max(1e-9, p + r), "errores_octava": octava, "duplicados": dup, "ref_emparejadas": sorted(ref_emp)}


# ----------------------------------------------------------------------------- datos
def cargar(bancos):
    ESQ = esquema(); out = []
    for b in bancos:
        for d in sorted(Path(b).iterdir()):
            f = d / "salida" / "h316.npz"
            if f.exists():
                z = np.load(f, allow_pickle=False)
                if not rasgos_vigentes(d, ESQ) or z["X"].shape[1] != n_rasgos():
                    raise ValueError(f"{f}: rasgos obsoletos (código, modelo, stems o verdad cambiaron); recalcular con «rasgos»")
                out.append((d, sanear(z["X"]), z["cands"], z["stems"], json.loads(str(z["tiempos"]))))
    return out


def origen(d: Path):
    v = json.loads((Path(d) / "verdad.json").read_text(encoding="utf-8"))
    return str(v.get("semilla") or v.get("uid") or Path(d).resolve())


def comprobar_particiones(**grupos):
    vistos = {}
    for nombre, datos in grupos.items():
        for x in datos:
            o = origen(x[0])
            if o in vistos and vistos[o] != nombre:
                raise ValueError(f"la partitura {o} está en «{vistos[o]}» y en «{nombre}»: fuga de datos")
            vistos[o] = nombre


def congelar(ruta_modelo):
    """Manifiesto inmutable del modelo: MD5 del archivo, umbrales, esquema, huellas de dependencias y particiones."""
    import joblib
    import platform
    import sklearn
    M = joblib.load(ruta_modelo)
    man = {"modelo": Path(ruta_modelo).name, "md5_modelo": hashlib.md5(Path(ruta_modelo).read_bytes()).hexdigest(),
           "esquema": M["esquema"], "u_alta": M["u_alta"], "u_baja": M["u_baja"],
           "dependencias": {str(f.name): (hashlib.md5(f.read_bytes()).hexdigest() if f.exists() else None) for f in archivos_dependencias()},
           "entreno": M["entreno"], "validacion": M["validacion"], "cobertura_notas_reales": M.get("cobertura_notas_reales"),
           "candidatas_entreno": M.get("candidatas_entreno"), "candidatas_excluidas_por_ambiguedad": M.get("candidatas_excluidas_por_ambiguedad"),
           "f1_validacion_por_umbral": M["f1_validacion_por_umbral"], "precision_propuestas_validacion": M["precision_propuestas_validacion"],
           "referencias_perdidas_validacion": M.get("referencias_perdidas_validacion"),
           "sklearn": sklearn.__version__, "python": platform.python_version(), "creado": time.strftime("%Y-%m-%d %H:%M:%S")}
    Path(str(ruta_modelo) + ".manifiesto.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    return man


def comprobar_congelado(ruta_modelo):
    man = json.loads(Path(str(ruta_modelo) + ".manifiesto.json").read_text(encoding="utf-8"))
    if hashlib.md5(Path(ruta_modelo).read_bytes()).hexdigest() != man["md5_modelo"]:
        raise ValueError("el modelo no coincide con su manifiesto congelado")
    if man["esquema"] != esquema():
        raise ValueError("el código o las dependencias cambiaron desde que se congeló el modelo")
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("orden", choices=("rasgos", "entrenar", "evaluar")); ap.add_argument("bancos", nargs="*")
    ap.add_argument("--entreno", nargs="*", default=[]); ap.add_argument("--validacion", nargs="*", default=[])
    ap.add_argument("--prueba", nargs="*", default=[]); ap.add_argument("--modelo"); ap.add_argument("--json")
    ap.add_argument("--forzar", action="store_true")
    ap.add_argument("--notas", help="evaluar: carpeta donde guardar las notas de cada sistema por canción (para desgloses)")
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
        from collections import Counter
        cobertura = Counter()
        for x in tr + va:
            for r in reparto_verdad(x[0]):
                cobertura["asignadas" if r[3] is not None else r[4]["razon"]] += 1
        et = [etiquetas(x[0], x[2], x[3]) for x in tr]
        usar = np.concatenate([~ig for _, ig in et])
        X = np.vstack([x[1] for x in tr])[usar]; y = np.concatenate([yy for yy, _ in et])[usar]
        if len(np.unique(y)) < 2:
            raise ValueError("el entrenamiento solo tiene una clase")
        m = HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X, y)
        pv = [m.predict_proba(x[1])[:, 1] if len(x[1]) else np.zeros(0) for x in va]
        f1 = {float(u): float(np.mean([metricas(decidir(x[2], x[3], p, float(u), float(u))[0], x[0])["f1"] for x, p in zip(va, pv)]))
              for u in np.round(np.arange(0.2, 0.81, 0.05), 2)}
        u_alta = max(f1, key=f1.get)
        prec, perdidas = {}, {}
        for u in np.round(np.arange(0.05, u_alta, 0.05), 2):
            nuevas = n_pr = perd = 0
            for x, p in zip(va, pv):
                ac, pr = decidir(x[2], x[3], p, u_alta, float(u))
                a_ = aporte_propuestas(ac, pr, x[0]); nuevas += a_["referencias_nuevas"]; perd += a_["referencias_perdidas"]; n_pr += len(pr)
            prec[float(u)] = nuevas / n_pr if n_pr else None; perdidas[float(u)] = perd
        validos = [u for u, v in prec.items() if v is not None and v >= 0.30]
        u_baja = min(validos) if validos else u_alta
        joblib.dump({"modelo": m, "esquema": esquema(), "u_alta": u_alta, "u_baja": u_baja, "f1_validacion_por_umbral": f1,
                     "precision_propuestas_validacion": prec, "referencias_perdidas_validacion": perdidas, "entreno": [str(x[0]) for x in tr],
                     "validacion": [str(x[0]) for x in va], "cobertura_notas_reales": dict(cobertura),
                     "candidatas_entreno": int(len(usar)), "candidatas_excluidas_por_ambiguedad": int((~usar).sum())}, a.modelo)
        congelar(a.modelo)
        print(f"u_alta {u_alta:.2f} (F1 de AJUSTE en validación {f1[u_alta]:.3f}; no es una estimación de prueba) · u_baja {u_baja:.2f}")
    elif a.orden == "evaluar":
        import joblib
        comprobar_congelado(a.modelo)
        M = joblib.load(a.modelo); m = M["modelo"]
        if M["esquema"] != esquema():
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
            r["propuestas"] = dict(aporte_propuestas([x[:3] for x in ac], [x[:3] for x in pr], d),
                                   recall_si_se_aceptaran_todas=metricas([x[:3] for x in ac + pr], d)["recall"], ejemplos=pr[:5])
            r["latencia_s"] = {"lecturas_bp_y_propio": float(sum(tiempos.values())), "validador": t_val}
            res[f"{d.parent.name}/{d.name}"] = r
            if a.notas:
                dn = Path(a.notas) / d.parent.name; dn.mkdir(parents=True, exist_ok=True)
                (dn / f"{d.name}.json").write_text(json.dumps({"sistemas": sis, "aceptadas": ac, "propuestas": [x[:5] for x in pr]},
                                                              ensure_ascii=False), encoding="utf-8")
            print(d.parent.name, d.name, " · ".join(f"{k} F1 {v['f1']:.3f} R {v['recall']:.2f}" for k, v in r.items() if "f1" in v), flush=True)
        if a.json:
            Path(a.json).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
