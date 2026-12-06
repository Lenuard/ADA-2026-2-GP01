"""
recocido.py — Variante 3 sobre el Algoritmo 3: recocido simulado.

El descenso por coordenadas solo acepta mejoras estrictas y se queda en el
primer óptimo local por coordenadas. El recocido simulado (Kirkpatrick et al.,
1983) usa el mismo vecindario, cambiar la opción de una ranura, pero elige el
vecino **al azar** y acepta también empeoramientos con probabilidad

    exp(Δ / T_t),   Δ = p(vecino) − p(actual) < 0,

donde T_t = t0·α^t es la temperatura de recocido en la iteración t (no es la
temperatura de generación del modelo). Al principio T es alta y el algoritmo
puede bajar a cruzar un valle; a medida que T baja, se comporta como un
descenso. Las mejoras y los empates se aceptan siempre. Se devuelve la mejor
config vista, no la última.

Por defecto recorre las ocho opciones de cada ranura, sin el recorte del
diagnóstico: es la segunda pasada sobre opciones descartadas dentro del ruido.

Costo: cada iteración evalúa un vecino con n instancias, más la evaluación
inicial: T ≤ n·(1 + I) con I iteraciones. Volver a una config ya vista no
cuesta, por el caché. La garantía de convergencia al óptimo global (Hajek,
1988) exige un enfriamiento logarítmico y tiempo no acotado; con un
enfriamiento geométrico y I fijo, el recocido es una heurística sin razón de
aproximación, igual que el descenso.
"""

import math
import random

from .espacio import N_OPCIONES, RANURAS
from .presupuesto import PresupuestoAgotado


def recocido_simulado(oraculo, instancias, inicio, opciones=None, t0=0.05, alfa=0.9,
                      max_iter=40, semilla_busqueda=0, semilla=1, ranuras=RANURAS):
    """Recocido simulado desde `inicio`, cambiando una ranura por paso.

    Parameters
    ----------
    opciones:
        Dict ranura → índices permitidos. Por defecto, los ocho de cada ranura.
    t0, alfa:
        Temperatura de recocido inicial y factor de enfriamiento geométrico.
        Con t0 = 0.05 una caída de 5 puntos de precisión se acepta al principio
        con probabilidad e⁻¹ ≈ 0.37.
    semilla_busqueda:
        Fija qué vecinos se proponen y qué empeoramientos se aceptan.
    semilla:
        La del oráculo, como en los otros algoritmos.
    ranuras:
        Coordenadas del vecindario; por defecto, las cinco del oráculo.

    Returns
    -------
    dict
        config y precision (la mejor vista), final (config en la que terminó),
        iteraciones, aceptados, mejoras, trayectoria (una fila por iteración)
        y agotado.
    """
    if opciones is None:
        opciones = {r: list(range(N_OPCIONES)) for r in ranuras}
    ranuras = [r for r in ranuras if len(opciones[r]) > 1]
    rng = random.Random(semilla_busqueda)

    actual = dict(inicio)
    salida = {"config": dict(actual), "precision": None, "final": dict(actual),
              "iteraciones": 0, "aceptados": 0, "mejoras": 0, "trayectoria": [],
              "agotado": False}
    try:
        p_actual = oraculo.evaluar(actual, instancias, semilla=semilla).precision
        salida["precision"] = p_actual
        for it in range(1, max_iter + 1):
            T = t0 * alfa ** (it - 1)
            ranura = rng.choice(ranuras)
            opcion = rng.choice([o for o in opciones[ranura] if o != actual[ranura]])
            cand = {**actual, ranura: int(opcion)}
            p_cand = oraculo.evaluar(cand, instancias, semilla=semilla).precision
            salida["iteraciones"] = it
            delta = p_cand - p_actual
            sorteo = rng.random()
            # T llega a 0.0 por subdesbordamiento tras miles de iteraciones:
            # desde ahí solo se aceptan mejoras y empates.
            acepta = delta >= 0 or (T > 0 and sorteo < math.exp(delta / T))
            if acepta:
                actual, p_actual = cand, p_cand
                salida["aceptados"] += 1
                if p_cand > salida["precision"]:
                    salida["config"], salida["precision"] = dict(cand), p_cand
                    salida["mejoras"] += 1
            salida["final"] = dict(actual)
            salida["trayectoria"].append({
                "iteracion": it, "T": T, "ranura": ranura, "opcion": int(opcion),
                "p_vecino": p_cand, "aceptado": acepta, "p_actual": p_actual,
                "p_mejor": salida["precision"],
            })
    except PresupuestoAgotado:
        salida["agotado"] = True
    return salida
