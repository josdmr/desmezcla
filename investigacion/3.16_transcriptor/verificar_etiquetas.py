#!/usr/bin/env python3
"""
3.16 · Verifica que las etiquetas de un banco piloto coinciden con su audio. Las etiquetas salen de la partitura y del
preset; aquí el audio solo se usa para COMPROBARLAS, nunca para crearlas.

Para cada nota, en la tecla de su altura principal (CQT, 1 bin por semitono, 11,6 ms):
  presencia   la nota suena: nivel medio en su ventana >= (máximo del clip - 50 dB)
  pico        es un pico de verdad: supera a sus teclas vecinas (±1, ±2)
  ataque      la energía sube >= 6 dB entre antes del inicio y la ventana. Se omite si la misma altura ya sonaba
              por otra nota o por una capa de otra nota
  a tiempo    el primer cuadro de subida cae entre inicio - 20 ms e inicio + ataque del preset + 100 ms
Por clip: silencio antes de la primera nota (< máximo - 60 dB).
Además compara la tecla de la NOTA MIDI con la de la ALTURA PRINCIPAL, para medir cuánto se equivocaría
una etiqueta ingenua que tomara la nota MIDI como altura.

  python verificar_etiquetas.py /ruta/banco_piloto [--formato vital|fluidsynth]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

SR, HOP, P0, NP = 22050, 256, 21, 88
FPS = SR / HOP


def cqt_db(ruta, escala=1.0):
    import librosa
    y, _ = librosa.load(str(ruta), sr=SR, mono=True)
    C = np.abs(librosa.cqt(y, sr=SR, hop_length=HOP, fmin=librosa.midi_to_hz(P0), n_bins=NP, bins_per_octave=12,
                           filter_scale=escala))
    return 20 * np.log10(C + 1e-7), y


def verificar_clip(audio: Path, et: dict) -> dict:
    db, y = cqt_db(audio); T = db.shape[1]; tope = float(db.max())
    dbr, _ = cqt_db(audio, 0.3)          # ventanas cortas: para medir el instante del ataque
    ataque_preset = float(et.get("preset_capas", {}).get("ataque_s", 0.0))
    # alturas que suenan en cada instante según las etiquetas (principal + capas tonales)
    sonando = []
    for n in et["notas"]:
        alturas = {n["altura_principal"]} | {c["altura"] for c in n.get("capas", []) if c["clase"].startswith(("A", "C", "D"))}
        sonando.append((n["inicio"], n["fin"], alturas))
    filas = []
    for n in et["notas"]:
        s, e, p = n["inicio"], n["fin"], n["altura_principal"]; k = p - P0
        if not 0 <= k < NP:
            filas.append({"fuera_de_rango": True}); continue
        a = int((s + min(ataque_preset, 0.4) + 0.03) * FPS); z = max(a + 3, int(min(e, s + min(ataque_preset, 0.4) + 0.4) * FPS)); z = min(z, T)
        f0 = int(s * FPS)
        nivel = float(db[k, a:z].mean())
        a_la_vez = set().union(*[alt for s2, e2, alt in sonando if s2 < z / FPS and e2 > a / FPS])
        vecinas = [j for j in (k - 2, k - 1, k + 1, k + 2) if 0 <= j < NP and (j + P0) not in a_la_vez]
        vec = max((float(db[j, a:z].mean()) for j in vecinas), default=-200.0)
        ocupada = any(s2 < s - 0.02 and e2 > s - 0.05 and p in alt for s2, e2, alt in sonando)
        antes = float(db[k, max(0, f0 - 8):max(1, f0 - 1)].mean())
        subida = nivel - antes
        # primer cuadro en que la tecla sube 6 dB sobre el nivel previo
        antes_r = float(dbr[k, max(0, f0 - 8):max(1, f0 - 1)].mean())
        fila = dbr[k, max(0, f0 - 3):min(T, f0 + int((ataque_preset + 0.3) * FPS) + 3)]
        idx = np.where(fila >= antes_r + 6)[0]
        t_sube = (max(0, f0 - 3) + int(idx[0])) / FPS if idx.size else None
        km = n["nota_midi"] - P0
        nivel_midi = float(db[km, a:z].mean()) if 0 <= km < NP else -200.0
        filas.append({"presencia": nivel >= tope - 50, "pico": nivel > vec, "ataque": (subida >= 6) if not ocupada else None,
                      "a_tiempo": (t_sube is not None and s - 0.03 <= t_sube <= s + ataque_preset + 0.1) if (not ocupada and p >= 48) else None,
                      "midi_distinta": n["nota_midi"] != p, "midi_menos_que_principal_db": nivel - nivel_midi})
    primera = min(n["inicio"] for n in et["notas"])
    import soundfile as sf
    w, sr = sf.read(str(audio), always_2d=True); env = np.abs(w).max(1)
    silencio = bool(env[:int((primera - 0.002) * sr)].max(initial=0) < env.max() * 1e-3)   # < -60 dB, en el tiempo
    return {"notas": filas, "silencio_inicial": silencio}


def main():
    banco = Path(sys.argv[1])
    res = {}; por_esc = {}; por_fam = {}
    for f in sorted((banco / "etiquetas").glob("*.json")):
        et = json.loads(f.read_text())
        audio = banco / "audio" / f"{et['clip']}.wav"
        r = verificar_clip(audio, et); res[et["clip"]] = r
        for clave, d in ((et["escenario"], por_esc), (et.get("familia", "-"), por_fam)):
            d.setdefault(clave, []).extend(r["notas"])
    def resumen(filas):
        def tasa(c):
            v = [x[c] for x in filas if x.get(c) is not None]
            return (float(np.mean(v)) if v else None, len(v))
        return {c: tasa(c) for c in ("presencia", "pico", "ataque", "a_tiempo")}
    todas = [x for r in res.values() for x in r["notas"]]
    out = {"clips": len(res), "notas": len(todas), "global": resumen(todas),
           "silencio_inicial": float(np.mean([r["silencio_inicial"] for r in res.values()])),
           "por_escenario": {k: resumen(v) for k, v in por_esc.items()}, "por_familia": {k: resumen(v) for k, v in por_fam.items()}}
    dif = [x for x in todas if x.get("midi_distinta")]
    if dif:
        out["nota_midi_distinta_de_altura_principal"] = {"notas": len(dif),
            "mediana_db_principal_sobre_midi": float(np.median([x["midi_menos_que_principal_db"] for x in dif]))}
    fallos = {c: [x for x in res if any(n.get("presencia") is False for n in res[x]["notas"])] for c in ("sin_presencia",)}
    out["clips_con_alguna_nota_sin_presencia"] = fallos["sin_presencia"][:20]
    (banco / "verificacion.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(json.dumps({k: v for k, v in out.items() if k != "clips_con_alguna_nota_sin_presencia"}, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
