"""Emula Windows (texto por defecto en cp1252) y comprueba que utf8_windows evita el UnicodeEncodeError del ♯
y sigue leyendo archivos antiguos guardados en cp1252."""
import json
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

EMULAR = textwrap.dedent('''
    import io, builtins, locale, sys
    sys.path.insert(0, {base!r})
    _abrir = io.open
    def abrir_como_windows(file, mode="r", buffering=-1, encoding=None, *a, **k):
        if "b" not in mode and encoding in (None, "locale"):
            encoding = "cp1252"
        return _abrir(file, mode, buffering, encoding, *a, **k)
    io.open = builtins.open = abrir_como_windows
    locale.getpreferredencoding = lambda *a: "cp1252"
''')


# la instalación de Windows usa Python 3.12 y las firmas de pathlib cambian entre versiones: se prueba con todas
PYTHONS = [p for p in dict.fromkeys([sys.executable] + [shutil.which(f"python3.{v}") for v in (11, 12, 13)]) if p]


def _correr(codigo, tmp, py=sys.executable):
    base = str(Path(__file__).resolve().parent.parent)
    r = subprocess.run([py, "-X", "utf8=0", "-c", EMULAR.format(base=base) + textwrap.dedent(codigo)],
                       capture_output=True, text=True, cwd=tmp)
    return r


def test_sin_arreglo_falla_como_en_windows(tmp_path):
    r = _correr('''
        from pathlib import Path
        Path("x.json").write_text("Do♯")
    ''', tmp_path)
    assert "UnicodeEncodeError" in r.stderr and "charmap" in r.stderr


@pytest.mark.parametrize("py", PYTHONS)
def test_con_arreglo_utf8_y_lee_archivos_antiguos(tmp_path, py):
    (tmp_path / "viejo.json").write_bytes(json.dumps({"nombre": "Batería"}, ensure_ascii=False).encode("cp1252"))
    r = _correr('''
        import utf8_windows, json
        utf8_windows.activar(forzar=True)
        from pathlib import Path
        Path("x.json").write_text(json.dumps({"tonalidad": "Do♯ menor", "nota": "Si♭"}, ensure_ascii=False))
        with open("y.txt", "w") as f:
            f.write("Fa♯")
        with Path("z.txt").open("w") as f:
            f.write("Mi♭")
        print(json.loads(Path("viejo.json").read_text())["nombre"])
        with open("viejo.json") as f:
            print(json.load(f)["nombre"])
        print(Path("x.json").read_text())
        # lo que hace werkzeug al arrancar (en 3.12 la firma de read_text no tiene newline)
        print(Path("x.json").read_text(encoding="utf-8")[:5])
        Path("w.txt").write_text("Sol♯", encoding="utf-8")
        import importlib.metadata
        for d in importlib.metadata.distributions():
            d.version
            break
    ''', tmp_path, py)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "x.json").read_bytes().decode("utf-8").count("♯") == 1
    assert (tmp_path / "y.txt").read_bytes().decode("utf-8") == "Fa♯"
    assert (tmp_path / "z.txt").read_bytes().decode("utf-8") == "Mi♭"
    lineas = r.stdout.splitlines()
    assert lineas[0] == "Batería" and lineas[1] == "Batería" and "Do♯" in lineas[2]


@pytest.mark.parametrize("py", PYTHONS)
def test_si_falla_se_desactiva_y_no_rompe(tmp_path, py):
    r = _correr('''
        import pathlib, utf8_windows
        utf8_windows._autocomprobar = lambda: (_ for _ in ()).throw(RuntimeError("simulado"))
        original = pathlib.Path.read_text
        utf8_windows.activar(forzar=True)
        assert pathlib.Path.read_text is original and not utf8_windows.ACTIVO
        print("arranca igual")
    ''', tmp_path, py)
    assert r.returncode == 0 and "arranca igual" in r.stdout and "desactivado" in r.stderr
