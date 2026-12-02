"""Pruebas de integración de la API (cliente de Flask, sin abrir el navegador)."""
import json
import os
import shutil
from pathlib import Path

import pytest

NEON = Path("/tmp/claude-0/-home-user/186086cb-cd46-57e5-8d31-a4af0c3be98f/scratchpad/esc/proy/20261126-neon")


@pytest.fixture(scope="module")
def cliente(tmp_path_factory):
    d = tmp_path_factory.mktemp("proy")
    os.environ["DESMEZCLA_PROYECTOS"] = str(d)
    if NEON.exists():
        shutil.copytree(NEON, d / "neon", ignore=shutil.ignore_patterns("edicion.json", "asistente", "exportar"))
    import importlib
    import app as A
    importlib.reload(A)
    return A.app.test_client(), d


def test_inicio_y_version(cliente):
    c, _ = cliente
    assert c.get("/").status_code == 200
    assert c.get("/api/version").get_json()["version"]


def test_sistema(cliente):
    j = cliente[0].get("/api/sistema").get_json()
    assert j["dispositivo"]["tipo"] in ("cpu", "cuda", "mps") and "disco_libre_gb" in j["uso"]


@pytest.mark.skipif(not NEON.exists(), reason="sin proyecto de ejemplo")
class TestProyecto:
    def test_abrir(self, cliente):
        j = cliente[0].get("/api/proyecto/neon").get_json()
        assert j["correccion"]["pistas"] and j["secciones"]["secciones"]

    def test_exportar_midi1(self, cliente):
        import exportar
        c, d = cliente
        r = c.get("/api/exportar/neon?tipo=midi1")
        assert r.status_code == 200
        f = d / "x.mid"; f.write_bytes(r.data)
        i = exportar.verificar(f)
        n = sum(len(p["notas"]) for p in json.loads((d / "neon/salida/correccion.json").read_text())["pistas"])
        assert i["formato"] == 1 and i["notas"] == n and i["marcadores"]

    def test_guardar_edicion_y_midi(self, cliente):
        import exportar
        c, d = cliente
        corr = json.loads((d / "neon/salida/correccion.json").read_text())
        pistas = [[n[:4] for n in p["notas"]] for p in corr["pistas"]]
        pistas[0] = pistas[0][:-1]
        assert c.post("/api/guardar/neon", json={"pistas": pistas}).status_code == 200
        ed = json.loads((d / "neon/salida/edicion.json").read_text())
        assert len(ed["pistas"][0]["notas"]) == len(corr["pistas"][0]["notas"]) - 1
        assert exportar.verificar(Path(ed["midi"]))["tempo"] > 0
        assert c.delete("/api/guardar/neon").status_code == 200

    def test_asistente_proponer_aplicar_deshacer(self, cliente):
        c, d = cliente
        p = c.post("/api/asistente/neon", json={"texto": "Sube el bajo una octava"}).get_json()
        assert p["entendido"] and p["pasos"][0]["op"] == "transponer"
        assert c.post("/api/asistente/neon/aplicar", json={"id": p["id"]}).status_code == 200
        assert (d / "neon/salida/edicion.json").exists()
        c.post("/api/asistente/neon/deshacer")
        assert not (d / "neon/salida/edicion.json").exists()

    def test_cancelar_trabajo_inexistente(self, cliente):
        assert cliente[0].post("/api/cancelar/nada").status_code == 400


@pytest.mark.skipif(not NEON.exists(), reason="sin proyecto de ejemplo")
@pytest.mark.skipif(not NEON.exists(), reason="sin proyecto de ejemplo")
def test_estilo_electronica(cliente):
    """Estilo «electrónica hecha en FL»: sin modelo ni borrado de armónicos, y queda guardado en la canción."""
    c, d = cliente
    j = c.post("/api/corregir/neon", json={"estilo": "electronica"}).get_json()
    op = j["correccion"]["opciones"]
    assert op["estilo"] == "electronica" and op["modelo"] is False and op["fantasmas"] is False
    assert json.loads((d / "neon/salida/resumen.json").read_text())["estilo"] == "electronica"
    j = c.post("/api/corregir/neon", json={}).get_json()                   # sin pedirlo, se respeta el guardado
    assert j["correccion"]["opciones"]["estilo"] == "electronica"
    j = c.post("/api/corregir/neon", json={"estilo": "general"}).get_json()
    assert j["correccion"]["opciones"]["modelo"] is True


def test_paquete_fl(cliente):
    import io
    import zipfile
    import exportar
    c, d = cliente
    r = c.get("/api/exportar-fl/neon?stems=0")
    assert r.status_code == 200
    z = zipfile.ZipFile(io.BytesIO(r.data))
    nombres = z.namelist()
    assert any("7 - Instrumentos completos/" in n and n.endswith(".mid") for n in nombres)
    assert any(n.endswith(".flp") for n in nombres)
    sf = next(n for n in nombres if n.endswith("(SoundFont).mid"))
    (d / "sf.mid").write_bytes(z.read(sf))
    i = exportar.verificar(d / "sf.mid")
    assert i["notas"] > 0 and i["tempo"] > 0 and i["marcadores"]
    vitales = [n for n in nombres if n.endswith("(Vital, sonido original).vital")]
    assert vitales, "cada instrumento con sonidos debe llevar su preset Vital con el audio original"
    import json as _j
    from synth import vital as _v
    pre = _j.loads(z.read(vitales[0]))
    a, sr_ = _v.leer_sample(pre)
    assert pre["settings"]["sample_on"] == 1.0 and a.size > 1000 and sr_ > 8000


@pytest.mark.skipif(not NEON.exists(), reason="sin proyecto de ejemplo")
def test_vital_studio(cliente, tmp_path):
    c, _ = cliente
    j = c.get("/api/vital/pistas/neon").get_json()
    con = [p for p in j["pistas"] if p["sample"]]
    assert con and "carpeta_vital" in j
    r = c.get(f"/api/vital/original/neon/{con[0]['pista']}")
    assert r.status_code == 200 and json.loads(r.data)["settings"]["sample_on"] == 1.0
    r = c.post("/api/vital/instalar/neon", json={"carpeta": str(tmp_path)}).get_json()
    vitals = list(tmp_path.glob("AI MIDI Studio/Presets/*/*.vital"))
    assert r["ok"] and len(vitals) == len(r["presets"]) >= len(con)


def test_aprendizaje_api(cliente):
    c, _ = cliente
    j = c.get("/api/aprendizaje").get_json()
    assert {"sonidos", "notas", "historial", "clases"} <= set(j)
    assert c.post("/api/aprendizaje/sonido", json={"clase": "pad"}).status_code == 400
    j = c.post("/api/aprendizaje/ajustes", json={"auto": False}).get_json()
    assert j["ajustes"]["auto"] is False


def _esperar(c, tid, limite=300):
    import time
    for _ in range(limite * 2):
        t = c.get(f"/api/musica/trabajo/{tid}").get_json()
        if t["estado"] != "procesando":
            return t
        time.sleep(0.5)
    raise AssertionError("trabajo sin terminar")


def test_compositor_api(cliente, tmp_path):
    import io
    import exportar
    c, d = cliente
    e = c.get("/api/musica/estado").get_json()
    assert "melodia" in e["instrumentos"] and "trap" in e["generos"]
    r = c.post("/api/musica/generar", json={"genero": "house", "bpm": 126, "tonica": "F", "escala": "menor", "compases": 4,
                                            "instrumentos": ["lead", "acordes", "bajo", "percusion"], "semilla": 4})
    t = _esperar(c, r.get_json()["trabajo"])
    assert t["estado"] == "listo", t
    sid = t["resultado"]["id"]
    s = c.get(f"/api/musica/sesion/{sid}").get_json()
    assert s["evaluacion"]["puntuacion"] > 0 and len(s["pieza"]["pistas"]) == 4
    m = c.get(f"/api/musica/sesion/{sid}/midi?v={s['k']}")
    assert m.status_code == 200
    (tmp_path / "c.mid").write_bytes(m.data)
    info = exportar.verificar(tmp_path / "c.mid")
    assert info["notas"] == sum(len(p["notas"]) for p in s["pieza"]["pistas"]) and info["tempo"] == 126.0
    # editar (borrar una nota) -> versión nueva
    pistas = [p["notas"] for p in s["pieza"]["pistas"]]
    pistas[0] = pistas[0][1:]
    g = c.post(f"/api/musica/sesion/{sid}/guardar", json={"desde": s["k"], "pistas": pistas}).get_json()
    assert g["versiones"][-1]["origen"] == "editado" and len(g["pieza"]["pistas"][0]["notas"]) == len(pistas[0])
    v = c.post(f"/api/musica/sesion/{sid}/variar", json={"pista": 0}).get_json()
    assert v["versiones"][-1]["origen"].startswith("variación")
    b = c.post(f"/api/musica/sesion/{sid}/bpm", json={"bpm": 63}).get_json()
    assert abs(b["pieza"]["tempo"] - 63) < 0.01
    assert c.get(f"/api/musica/sesion/{sid}/vital/0").status_code == 200
    a = c.get(f"/api/musica/sesion/{sid}/audio")
    assert a.status_code == 200 and a.data[:4] == b"RIFF"
    # analizar un MIDI subido
    r = c.post("/api/musica/analizar", data={"archivo": (io.BytesIO((tmp_path / "c.mid").read_bytes()), "c.mid")},
               content_type="multipart/form-data").get_json()
    assert r["analisis"]["tonalidad"]["nombre"] and r["analisis"]["compases"] >= 4


def test_dataset_api(cliente, tmp_path):
    import io
    c, _ = cliente
    from musica import generador as G, pieza as PZ
    pz, _ = G.generar(G.Peticion(compases=8, instrumentos=["melodia", "acordes", "bajo"], semilla=9), usar_modelo=False)
    PZ.guardar_midi(pz, tmp_path / "ej.mid")
    r = c.post("/api/musica/dataset/importar", data={"archivos": [(io.BytesIO((tmp_path / "ej.mid").read_bytes()), "ej.mid"),
                                                                 (io.BytesIO(b"x"), "malo.mid")], "genero": "lofi"},
               content_type="multipart/form-data")
    t = _esperar(c, r.get_json()["trabajo"])
    est = {x["nombre"]: x["estado"] for x in t["resultado"]["resultados"]}
    assert est["ej"] == "ok" and est["malo.mid"] == "descartado"
    j = c.get("/api/musica/dataset").get_json()
    assert j["estadisticas"]["ok"] >= 1 and j["items"][0]["genero"] == "lofi"


def test_objetivo_en_conversion_y_escucha():
    import inspect
    import ia_a_midi
    assert "objetivo" in inspect.signature(ia_a_midi.convertir).parameters
    assert ia_a_midi.OBJETIVO_SONIDO["cambiar_notas"] is True and ia_a_midi.OBJETIVO_SONIDO["sensibilidad"] < 1


@pytest.mark.skipif(not NEON.exists(), reason="sin proyecto de ejemplo")
def test_volver_a_escuchar_con_objetivo_sonido(cliente):
    c, d = cliente
    r = c.post("/api/escuchar/neon", json={"objetivo": "sonido"})
    assert r.status_code == 200 and r.get_json()["objetivo"] == "sonido"
    assert json.loads((d / "neon" / "proyecto.json").read_text())["objetivo"] == "sonido"


def test_espectro_png(cliente, tmp_path):
    """Espectrograma alineado al piano roll: PNG válido, 1 fila por semitono y 25 columnas por segundo."""
    import struct
    import numpy as np
    import soundfile as sf
    c, d = cliente
    carpeta = d / "esp"
    (carpeta / "salida").mkdir(parents=True, exist_ok=True)
    t = np.arange(22050 * 3) / 22050
    sf.write(carpeta / "a.wav", 0.3 * np.sin(2 * np.pi * 220 * t), 22050)
    (carpeta / "proyecto.json").write_text(json.dumps({"id": "esp", "nombre": "esp", "audio": "a.wav", "estado": "listo"}))
    r = c.get("/api/espectro/esp")
    assert r.status_code == 200 and r.data[:8] == b"\x89PNG\r\n\x1a\n"
    ancho, alto = struct.unpack(">II", r.data[16:24])
    info = json.loads(r.headers["X-Espectro"])
    assert alto == info["hi"] - info["lo"] + 1 and abs(ancho - 3 * info["fps"]) <= 1
    assert c.get("/api/espectro/esp?fuente=../x").status_code == 400
