"""
3.16 · Reglas comunes de validación para verificar_bancos.py y analisis_final.py (una sola definición para todos).

Contratos:
  verdad.json        {"verdad": {categoria: [[inicio, fin, altura] o [inicio, fin, altura, velocity], ...]}, ...}
                     identidad (comprobado en los 520 verdad.json reales): pruebas/generar.py y generar2.py escriben
                     «semilla» (entero); experimentos_piloto.py escribe «uid» (cadena). Se exige AL MENOS UNA, con ese tipo
                     exacto (semilla: int no booleano; uid: str no vacía). Otros campos adicionales se permiten.
                     categorías permitidas: CATEGORIAS (la batería es exactamente «drums», como en hibrido.metricas)
  nota               lista de 3 o 4 números finitos (no booleanos); inicio >= 0; fin > inicio; altura entera 0..127;
                     velocity (si está) entera 0..127. Quién valida qué: la verdad admite 3 o 4 campos
                     (con_velocity=None); linea_base.json exige 4 (con_velocity=True); las notas guardadas por
                     «hibrido.py evaluar» tienen 3 (con_velocity=False).
  linea_base.json    {stem: {"cat": str, "bp": [nota4...], "propio": [nota4...], "silencio": bool opcional, ...}}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

CATEGORIAS = {"bass", "piano", "guitar", "vocals", "other", "drums"}
# pruebas/generar.py (línea 109) añade al piano un desplazamiento N(0, 3 ms) sin limitarlo a 0: una nota en el segundo 0
# puede quedar en -2,8 ms. Las métricas (pruebas/metricas._arr) tratan esos inicios como 0. En la VERDAD se aceptan
# inicios en [-TOLERANCIA_INICIO_S, 0) y se informan como aviso; nunca se modifica la verdad de los bancos.
TOLERANCIA_INICIO_S = 0.005
BATERIA = "drums"


def es_bateria(nombre: str) -> bool:
    """Categoría o stem de batería: exactamente «drums» (sin distinguir mayúsculas). Cualquier otra variante
    («drums_1», «Drums2») no es una categoría válida y se rechaza en la verificación, no se interpreta."""
    return isinstance(nombre, str) and nombre.lower() == BATERIA


def _sin_claves_repetidas(pares):
    d = {}
    for k, v in pares:
        if k in d:
            raise ValueError(f"clave JSON repetida: {k!r}")
        d[k] = v
    return d


def leer_json(p) -> object:
    return json.loads(Path(p).read_text(encoding="utf-8"), object_pairs_hook=_sin_claves_repetidas)


def numero(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def entero_en(x, lo, hi) -> bool:
    return numero(x) and float(x) == int(x) and lo <= int(x) <= hi


def error_nota(n, con_velocity=None, tolerancia_inicio=0.0) -> str | None:
    """None si la nota es válida; si no, el motivo. con_velocity: True exige 4 campos, False exige 3, None admite ambos.
    tolerancia_inicio: se admite un inicio en [-tolerancia_inicio, 0) (solo para la verdad, ver TOLERANCIA_INICIO_S)."""
    if not numero(tolerancia_inicio) or tolerancia_inicio < 0:
        return "tolerancia de inicio no válida"
    if con_velocity not in (None, True, False):
        return "modo con_velocity no válido"
    if not isinstance(n, (list, tuple)):
        return "no es una lista"
    if con_velocity is True and len(n) != 4 or con_velocity is False and len(n) != 3 or len(n) not in (3, 4):
        return f"tiene {len(n)} campos"
    if not all(numero(x) for x in n):
        return "campos no numéricos, booleanos o no finitos"
    if n[0] < -tolerancia_inicio or n[1] <= max(n[0], 0.0):
        return f"inicio/fin no válidos ({n[0]}, {n[1]})"
    if not entero_en(n[2], 0, 127):
        return f"altura no válida ({n[2]})"
    if len(n) == 4 and not entero_en(n[3], 0, 127):
        return f"velocity no válida ({n[3]})"
    return None


def inicios_negativos_tolerados(v) -> int:
    """Cuántas notas de la verdad empiezan en [-TOLERANCIA_INICIO_S, 0) (aviso, no error). Exige una verdad YA VÁLIDA:
    si no lo es, lanza ValueError en lugar de devolver 0."""
    errores = validar_verdad(v)
    if errores:
        raise ValueError("verdad no válida: " + "; ".join(errores[:3]))
    return sum(1 for c, x in v["verdad"].items() for n in x if -TOLERANCIA_INICIO_S <= n[0] < 0)


def categorias_vacias(v) -> list[str]:
    """Categorías presentes pero sin notas (información, no error: un instrumento puede no tocar)."""
    return sorted(c for c, x in v["verdad"].items() if isinstance(x, list) and not x)


def identidad(v) -> dict:
    """{"semilla": int} y/o {"uid": str} de una verdad válida."""
    return {c: v[c] for c in ("semilla", "uid") if c in v}


def validar_verdad(v) -> list[str]:
    """Errores del contenido de verdad.json (lista vacía si es válido)."""
    if not isinstance(v, dict) or not isinstance(v.get("verdad"), dict):
        return ["verdad.json no es un objeto con «verdad» de tipo objeto"]
    out = []
    n_notas = 0
    for c, x in v["verdad"].items():
        if not isinstance(c, str) or c not in CATEGORIAS:
            out.append(f"categoría no válida: {c!r}"); continue
        if not isinstance(x, list):
            out.append(f"la categoría {c} no es una lista"); continue
        for i, n in enumerate(x):
            e = error_nota(n, tolerancia_inicio=TOLERANCIA_INICIO_S)
            if e:
                out.append(f"{c}[{i}]: {e}")
        if not es_bateria(c):
            n_notas += len(x)
    if n_notas == 0:
        out.append("verdad sin notas melódicas")
    if "semilla" in v and (isinstance(v["semilla"], bool) or not isinstance(v["semilla"], int)):
        out.append(f"semilla no es un entero ({v['semilla']!r})")
    if "uid" in v and (not isinstance(v["uid"], str) or not v["uid"].strip()):
        out.append(f"uid no es una cadena no vacía ({v['uid']!r})")
    if "semilla" not in v and "uid" not in v:
        out.append("sin identidad: falta «semilla» (entero) y «uid» (cadena)")
    return out


def notas_referencia(v) -> list:
    """[[inicio, fin, altura, categoría]] sin batería. Exige verdad válida."""
    errores = validar_verdad(v)
    if errores:
        raise ValueError("; ".join(errores[:5]))
    return [[float(n[0]), float(n[1]), int(n[2]), c] for c, x in v["verdad"].items() if not es_bateria(c) for n in x]
