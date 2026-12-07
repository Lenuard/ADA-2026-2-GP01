"""
coordenadas.py — Algoritmo 3: descenso (ascenso) por coordenadas.

Se parte de una config completa y, ranura por ranura, se prueban todas sus
opciones con las otras cuatro fijas; se queda la mejor si mejora
**estrictamente**. Una iteración recorre las cinco ranuras. Para cuando una
iteración entera no cambia nada (óptimo local por coordenadas) o al llegar a
`max_iter`.

Costo: cada iteración evalúa a lo sumo Σ_r |opciones[r]| ≤ 5·k_max configs
con n0 instancias, es decir T = O(I·k_max·n0) con I iteraciones (el 5 es
constante). El caché hace que repetir la config actual no cueste.

Riesgo: el óptimo es local. Si dos ranuras solo mejoran cambiando **juntas**
(una opción de `formato` que solo deja de fallar con otro `estilo`), ningún
paso de una coordenada lo ve y el algoritmo se queda ahí. El backtracking no
tiene ese problema; por eso se comparan.
"""

from .espacio import RANURAS, TEMPERATURA, vecinos
from .presupuesto import PresupuestoAgotado


def descenso_coordenadas(oraculo, opciones, instancias, inicio=None, max_iter=10, semilla=1,
                         ranuras=RANURAS, regla1=True):
    """Mejora una ranura a la vez hasta converger o agotar `max_iter`.

    `inicio` por defecto es la primera opción conservada de cada ranura (la
    mejor del diagnóstico). `ranuras` fija las coordenadas y su orden; por
    defecto, las cinco del oráculo. Otro valor sirve para espacios de prueba,
    como el contraejemplo de `reglas.py`.

    Returns
    -------
    dict
        config, precision, iteraciones, convergio (True si paró por no haber
        cambios) y agotado.
    """
    if inicio is None:
        inicio = {r: int(opciones[r][0]) for r in ranuras}
        if ranuras == RANURAS:
            inicio["temperatura"] = TEMPERATURA
    actual = dict(inicio)
    salida = {"config": actual, "precision": None, "iteraciones": 0,
              "convergio": False, "agotado": False,
              "pasadas_regla1": 0, "evaluadas_regla1": 0, "cambios_regla1": []}
    try:
        mejor = oraculo.evaluar(actual, instancias, semilla=semilla).precision
        salida["precision"] = mejor
        for it in range(1, max_iter + 1):
            salida["iteraciones"] = it
            cambio = False
            for i, ranura in enumerate(ranuras):
                fin_de_pasada = regla1 and i == len(ranuras) - 1
                actual, mejor, cambio_r = elegir_indice(oraculo, actual, mejor, ranura, opciones,
                                                        instancias, semilla, ranuras,
                                                        fin_de_pasada, salida)
                if cambio_r:
                    cambio = True
                    salida["config"], salida["precision"] = actual, mejor
            if not cambio:
                salida["convergio"] = True
                break
    except PresupuestoAgotado:
        salida["agotado"] = True
    return salida


def elegir_indice(oraculo, actual, mejor, ranura, opciones, instancias, semilla, ranuras,
                  fin_de_pasada, salida):
    """Con las otras ranuras fijas, elige el índice de la ranura en turno.

    Prueba cada opción de `ranura` y se queda con la primera que mejore estrictamente.
    Regla 1 (sustentación individual): al terminar la pasada (`fin_de_pasada`, la última
    ranura del turno), se prueba además un índice nuevo en cualquier ranura, no solo en
    la del turno; de todos esos vecinos se toma el de mayor precisión y se acepta si sube.

    Returns
    -------
    tuple
        (config, precisión, True si hubo algún cambio).
    """
    cambio = False
    for cand in vecinos(actual, ranura, opciones):
        if cand[ranura] == actual[ranura]:
            continue
        p = oraculo.evaluar(cand, instancias, semilla=semilla).precision
        if p > mejor:
            actual, mejor, cambio = cand, p, True
    if not fin_de_pasada:
        return actual, mejor, cambio

    salida["pasadas_regla1"] += 1
    mejor_vecino, p_vecino = None, mejor
    for r in ranuras:
        for cand in vecinos(actual, r, opciones):
            if cand[r] == actual[r]:
                continue
            p = oraculo.evaluar(cand, instancias, semilla=semilla).precision
            salida["evaluadas_regla1"] += 1
            if p > p_vecino:
                mejor_vecino, p_vecino = cand, p
    if mejor_vecino is not None:
        r = next(k for k in ranuras if mejor_vecino[k] != actual[k])
        salida["cambios_regla1"].append({"ranura": r, "opcion": mejor_vecino[r],
                                         "precision": p_vecino})
        actual, mejor, cambio = mejor_vecino, p_vecino, True
    return actual, mejor, cambio
