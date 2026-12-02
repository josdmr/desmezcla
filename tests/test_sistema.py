import sistema


def test_indice_cuda_por_driver():
    assert sistema.indice_cuda(12.9).endswith("cu128")
    assert sistema.indice_cuda(12.6).endswith("cu126")
    assert sistema.indice_cuda(11.8).endswith("cu118")
    assert sistema.indice_cuda(11.4) is None and sistema.indice_cuda(None) is None


def test_blackwell_rtx50_exige_cuda_128():
    assert sistema.indice_cuda(12.9, 12.0).endswith("cu128")
    assert sistema.indice_cuda(12.6, 12.0) is None          # driver viejo: no hay versión que funcione
    assert sistema.indice_cuda(12.6, 8.9).endswith("cu126")


def test_dispositivo_rtx5070_con_pytorch_cu124(monkeypatch):
    import torch
    monkeypatch.setattr(sistema, "nvidia", lambda: {"nombre": "NVIDIA GeForce RTX 5070", "memoria_gb": 12.0,
                                                    "cuda_driver": 12.9, "capacidad": 12.0, "exe": "x"})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i=0: (12, 0))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_80", "sm_86", "sm_90"])
    monkeypatch.setattr(torch, "__version__", "2.6.0+cu124")
    d = sistema.dispositivo()
    assert d["tipo"] == "cpu" and d["mejorable"] and "sm_120" in d["aviso"]


def test_app_mac(tmp_path):
    import os
    import plistlib
    import mac_app
    app = mac_app.escribir(tmp_path)
    info = plistlib.loads((app / "Contents" / "Info.plist").read_bytes())
    ej = app / "Contents" / "MacOS" / info["CFBundleExecutable"]
    assert ej.exists() and os.access(ej, os.X_OK) and "caffeinate" in ej.read_text()


def test_comprobar_librerias_detecta_modulo_roto():
    import sistema
    f = sistema.comprobar_librerias(modulos=["json", "modulo_inexistente_xyz"])
    assert list(f) == ["modulo_inexistente_xyz"] and "ModuleNotFoundError" in f["modulo_inexistente_xyz"]
    assert sistema._version_fijada("scikit-learn") == "1.9.1"
