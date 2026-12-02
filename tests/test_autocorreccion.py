"""AI Self-Correction Engine: con el mismo sonido, corrige finales y fuerza hacia las notas reales."""
import numpy as np

import autocorreccion as A
import escucha

SR = escucha.SR


class Muestras:
    """Un sample sintético (como los recortados del stem): sierra de 1 s a Do4 con caída suave."""
    def __init__(self):
        t = np.arange(SR) / SR
        f = 261.63
        x = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 8)) * np.exp(-t * 1.5)
        self.m = [{"audio": (0.2 * x).astype(np.float32), "raiz": 60, "cents": 0, "bucle": None, "lo": 0, "hi": 127}]

    def vacio(self):
        return False

    def elegir(self, p):
        return 0


def test_corrige_finales_y_fuerza():
    mu = Muestras()
    reales = [[0.2 + k * 0.6, 0.2 + k * 0.6 + (0.25 if k % 2 else 0.45), [60, 64, 67, 72][k % 4], 100 if k % 3 else 60]
              for k in range(8)]
    ref = escucha.tocar(mu, reales, int(5.5 * SR))
    malas = [[s, s + (e - s) * (1.6 if k % 2 else 0.6), p, 80] for k, (s, e, p, v) in enumerate(reales)]
    m = A.Motor(ref, mu, malas)
    antes = A.perdida(A._espectros(ref), m._render(m.notas, 0, 5.5))
    nuevas = m.corregir(vueltas=3, inicio=False)
    despues = A.perdida(A._espectros(ref), m._render(nuevas, 0, 5.5))
    assert despues < antes * 0.8
    err = lambda ns: np.mean([abs(n[1] - r[1]) for n, r in zip(ns, reales)])
    assert err(nuevas) < err(malas) * 0.6                       # los finales se acercan a los reales
    assert [n[:1] + n[2:3] for n in nuevas] == [n[:1] + n[2:3] for n in malas]   # sin mover inicios ni alturas
    assert len(m.historial) >= 2 and "mrstft" in m.historial[0]


# ------------------------------------------------------------------ motor 2.0
def _caso():
    mu = Muestras()
    reales = [[0.2 + k * 0.6, 0.2 + k * 0.6 + (0.25 if k % 2 else 0.45), [60, 64, 67, 72][k % 4], 100 if k % 3 else 60]
              for k in range(8)]
    ref = A.tocar_con(mu, reales, int(5.5 * SR), ataque=0.0, release=0.5)        # el «preset» tiene release 0,5 s
    malas = [[s, s + (e - s) * (1.5 if k % 2 else 0.7), p, 80] for k, (s, e, p, v) in enumerate(reales)]
    return mu, reales, ref, malas


def test_motor2_ajusta_el_release_del_reproductor():
    mu, reales, ref, _ = _caso()
    m = A.Motor2(ref, mu, reales, "sinte", "sonido")
    assert m.ajustar_sonido()["release"] == 0.4                   # el candidato más cercano a 0,5 s del perfil sinte


def test_motor2_notas_no_cambia_nada_pero_registra():
    mu, reales, ref, malas = _caso()
    m = A.Motor2(ref, mu, malas, "sinte", "notas")
    nuevas = m.corregir(vueltas=2)
    assert nuevas == [list(n) for n in malas]                     # «notas exactas»: nada sin evidencia demostrada
    assert m.registro and all(not r["aceptada"] for r in m.registro)
    campos = {"original", "propuesto", "diferencia", "perdida_antes", "perdida_despues", "confianza", "motivo"}
    assert campos <= set(m.registro[0])


def test_motor2_sonido_mejora_sin_tocar_alturas():
    mu, reales, ref, malas = _caso()
    m = A.Motor2(ref, mu, malas, "sinte", "sonido")
    nuevas = m.corregir(vueltas=2)
    assert m.historial[-1]["mrstft"] <= m.historial[0]["mrstft"]
    assert [n[2] for n in nuevas] == [n[2] for n in malas] and len(nuevas) == len(malas)
    assert any(r["aceptada"] for r in m.registro)


def test_perfiles_por_instrumento():
    assert A.perfil_de({"stem": "bass"}) == "bajo" and A.perfil_de({"stem": "other"}) == "sinte"
    assert A.perfil_de({"bateria": True}) == "percusion" and A.perfil_de({"stem": "guitar"}) == "guitarra"
    assert A.PERFILES["piano"]["releases"] != A.PERFILES["bajo"]["releases"]
