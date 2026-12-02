"""Por partes: trocear, repeticiones, acciones, montaje sin pérdidas y patterns repetidos en el .flp."""
import json
import struct
from pathlib import Path

import pytest

from musica import partes as P

BPM = 120.0
COMPAS = 240 / BPM          # 2 s por compás


def _cancion(tmp: Path) -> Path:
    """16 compases: Verso (1-8) = frase A dos veces; Coro (9-16) = frase B, y luego A otra vez con un error."""
    sal = tmp / "salida"
    sal.mkdir(parents=True)
    compases = [k * COMPAS for k in range(17)]
    secciones = [{"nombre": "Verso", "tipo": "Verso", "inicio": 0.0, "fin": 16.0, "compas_inicio": 1, "compas_fin": 8},
                 {"nombre": "Coro", "tipo": "Coro", "inicio": 16.0, "fin": 32.0, "compas_inicio": 9, "compas_fin": 16}]
    (sal / "secciones.json").write_text(json.dumps({"compases": compases, "secciones": secciones, "tempo": BPM}))
    sp = 60 / BPM

    def frase(t0, alturas, error=False):
        ns = [[round(t0 + k * sp, 4), round(t0 + (k + 0.9) * sp, 4), h, 90] for k, h in enumerate(alturas)]
        if error:
            ns[3][2] += 1                                  # una nota mal transcrita
            ns.append([t0 + 5.25 * sp, t0 + 5.5 * sp, 90, 40])   # y una nota fantasma
        return ns
    a = [60, 62, 64, 65, 67, 65, 64, 62] * 2          # 16 pulsos = 4 compases
    b = [69, 71, 72, 74, 72, 71, 69, 67] * 2
    mel = frase(0, a) + frase(8, a) + frase(16, b) + frase(24, a, error=True)
    bat = [[round(k * sp, 4), round(k * sp + 0.1, 4), 36 if k % 2 == 0 else 38, 100] for k in range(64)]
    datos = {"pistas": [{"nombre": "Melodía", "programa": 81, "bateria": False, "notas": mel},
                        {"nombre": "Batería", "programa": 0, "bateria": True, "notas": bat}],
             "tonalidad": {"tonica": 0, "modo": "mayor"}}
    (sal / "correccion.json").write_text(json.dumps(datos))
    (sal / "resumen.json").write_text(json.dumps({**datos, "tempo": BPM, "duracion": 32.0, "midi": "x.mid", "stems": {}}))
    return sal


def test_trocear_y_repeticiones(tmp_path):
    sal = _cancion(tmp_path)
    info = P.analizar(sal, largo=4)
    assert [(f["nombre"], f["c0"], f["c1"]) for f in info["frases"]] == [("Verso", 0, 4), ("Verso", 4, 8), ("Coro", 8, 12), ("Coro", 12, 16)]
    letras = [f["letra"].rstrip("′") for f in info["frases"]]
    assert letras == ["A", "A", "B", "A"] and info["repetidas"] == 2
    assert info["frases"][3]["parecido_pistas"][1] == 1.0   # la batería es idéntica
    assert info["frases"][3]["letra"] == "A′"          # se parece pero no es idéntica (tiene el error)
    assert len(P.analizar(sal, largo=2)["frases"]) == 8


def test_montar_sin_acciones_no_cambia_nada(tmp_path):
    sal = _cancion(tmp_path)
    P.analizar(sal)
    base = json.loads((sal / "correccion.json").read_text())
    m = P.montar(sal, {})
    for p, q in zip(m["pistas"], base["pistas"]):
        assert sorted(map(tuple, p["notas"])) == sorted(tuple(round(x, 4) if isinstance(x, float) else x for x in n) for n in q["notas"])
    assert m["cambios"]["frases_tocadas"] == 0


def test_acciones_copiar_consenso_silencio(tmp_path):
    sal = _cancion(tmp_path)
    P.analizar(sal)
    # copiar la primera A en la A′ del coro: desaparece el error y comparten pattern
    m = P.montar(sal, {"12-16": {"fuente": "igual", "de": "0-4"}})
    assert [a["letra"] for a in m["arreglo"]] == ["A", "A", "B", "A"] and m["patterns"] == 2
    mel = [n for n in m["pistas"][0]["notas"] if 24 <= n[0] < 32]
    assert len(mel) == 16 and all(n[3] == 90 for n in mel)
    # consenso: la nota fantasma (solo en 1 de 3) se va y la mal transcrita vuelve a su altura
    m = P.montar(sal, {"12-16": {"fuente": "consenso"}})
    mel = sorted(n for n in m["pistas"][0]["notas"] if 24 <= n[0] < 32)
    assert len(mel) == 16 and mel[3][2] == 65
    # silencio solo en la melodía: la batería sigue
    m = P.montar(sal, {"8-12": {"fuente": "silencio", "pistas": [0]}})
    assert not [n for n in m["pistas"][0]["notas"] if 16 <= n[0] < 24]
    assert len([n for n in m["pistas"][1]["notas"] if 16 <= n[0] < 24]) == 16


def test_pulir_y_variar(tmp_path):
    sal = _cancion(tmp_path)
    P.analizar(sal)
    m = P.montar(sal, {"12-16": {"retoque": "pulir"}, "8-12": {"retoque": "variar", "semilla": 3, "pistas": [0]}})
    assert m["cambios"]["pulidas"] == 1 and m["cambios"]["variadas"] == 1
    bat = json.loads((sal / "correccion.json").read_text())["pistas"][1]["notas"]
    assert len(m["pistas"][1]["notas"]) == len(bat)       # variar solo la melodía no toca la batería
    fuera = [n for n in m["pistas"][0]["notas"] if 16 <= n[0] < 24 and (n[2] % 12) not in (0, 2, 4, 5, 7, 9, 11)]
    assert not fuera                                      # la variación queda en la escala


def test_base_fija_y_reiniciar(tmp_path):
    sal = _cancion(tmp_path)
    P.analizar(sal)
    (sal / "edicion.json").write_text(json.dumps({"pistas": [{"nombre": "x", "bateria": False, "programa": 0, "notas": []}] * 2}))
    # la base de las partes no cambia al guardar ediciones (montar dos veces no acumula cambios)
    assert len(P.montar(sal, {})["pistas"][0]["notas"]) == 65     # 4 x 16 + la fantasma
    P.marcar_montado(sal, [], {})
    assert P.reiniciar(sal) == "correccion.json"         # la edición era un montaje: se parte de la corregida


def test_flp_repite_patterns(tmp_path):
    import flp
    import numpy as np
    import soundfile as sf
    sal = _cancion(tmp_path)
    (sal / "sonidos").mkdir()
    sf.write(sal / "sonidos" / "m.wav", (0.1 * np.sin(np.arange(4410) / 10)).astype("float32"), 44100)
    idx = {"pistas": [{"pista": 0, "bateria": False, "muestras": [{"archivo": "m.wav", "raiz": 60}]},
                      {"pista": 1, "bateria": True, "muestras": [{"archivo": "m.wav", "raiz": 36, "pieza": "bombo", "lo": 0, "hi": 127}]}]}
    (sal / "sonidos" / "sonidos.json").write_text(json.dumps(idx))
    P.analizar(sal)
    m = P.montar(sal, {"12-16": {"fuente": "igual", "de": "0-4"}})
    sj = json.loads((sal / "secciones.json").read_text())
    ruta = flp.escribir(sal, "Prueba", {"pistas": m["pistas"]}, sj["secciones"], BPM, arreglo=m["arreglo"])
    info = flp.verificar(ruta)
    assert info["clips_validos"] and info["clips"] == 8          # 4 frases x 2 instrumentos
    assert info["patterns"] == 3                                 # melodía A y B + batería (igual en todas)
    _, ev = flp.leer_eventos(ruta)
    pl = next(v for i, v in ev if i == 233 and v)
    pos = sorted({struct.unpack("<I", pl[k * 32:k * 32 + 4])[0] for k in range(len(pl) // 32)})
    assert pos == [k * 4 * flp.PPQ * 4 for k in range(4)]          # cada frase en su compás (1, 5, 9, 13)


def test_api_partes(tmp_path, monkeypatch):
    import importlib
    import os
    monkeypatch.setenv("DESMEZCLA_PROYECTOS", str(tmp_path / "proy"))
    carpeta = tmp_path / "proy" / "p1"
    sal = _cancion(carpeta)
    (carpeta / "proyecto.json").write_text(json.dumps({"id": "p1", "nombre": "Prueba", "audio": "no.wav", "estado": "listo"}))
    import app as A
    importlib.reload(A)
    c = A.app.test_client()
    j = c.get("/api/partes/p1?largo=4").get_json()
    assert len(j["frases"]) == 4 and j["repetidas"] == 2 and not j["con_audio"]
    v = c.post("/api/partes/p1/vista", json={"acciones": {"12-16": {"fuente": "igual", "de": "0-4"}}}).get_json()
    assert v["patterns"] == 2 and not (sal / "edicion.json").exists()      # la vista previa no guarda
    d = c.post("/api/partes/p1/montar", json={"acciones": {"12-16": {"fuente": "igual", "de": "0-4"}}}).get_json()
    assert d["edicion"]["pistas"] and [a["letra"] for a in d["partes"]["arreglo"]] == ["A", "A", "B", "A"]
    assert c.get("/api/proyecto/p1").get_json()["partes"]["arreglo"]
    cp = c.post("/api/partes/p1/compositor", json={"clave": "8-12"})
    assert cp.status_code == 200 and cp.get_json()["id"]                  # la frase B, abierta en el Compositor IA
    r = c.get("/api/partes/p1/midis")
    assert r.status_code == 200 and r.data[:2] == b"PK"
    j = c.post("/api/partes/p1/reiniciar", json={"largo": 4}).get_json()
    assert j["desde"] == "correccion.json" and j["acciones"] == {}
    os.environ.pop("DESMEZCLA_PROYECTOS", None)
