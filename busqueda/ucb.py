"""
ucb.py — Variante 2 sobre el Algoritmo 4: reparto del presupuesto con UCB1.

Cada config es un brazo de un bandido; tirar del brazo c es evaluar c en la
siguiente instancia que todavía no vio (en el orden de `instancias`, así que
cada config se mide sobre un prefijo, como en Successive Halving). La
recompensa es el acierto todo-o-nada, 0 o 1.

UCB1 (Auer et al., 2002) tira del brazo con mayor índice

    p̂_c + sqrt(2·ln N / n_c)

donde p̂_c es la precisión observada de c, n_c sus instancias y N el total de
instancias evaluadas. El segundo término es el ancho de un intervalo de
confianza: un brazo poco medido recibe el beneficio de la duda, y uno muy
medido compite por su precisión. Así el presupuesto se va solo hacia las
configs que pueden ser la mejor, sin fijar rondas como Successive Halving.

Al final se recomienda el brazo **más tirado**: UCB1 concentra las tiradas en
el mejor, y ese número es menos ruidoso que la precisión de un brazo con pocas
instancias.

Costo: cada tirada es `paso` consultas, así que T = B exacto (menos lo que ya
estaba en caché). La CPU calcula |C| índices por tirada: O((B/paso)·|C|),
despreciable frente a una generación.

`paso` > 1 tira de un brazo con varias instancias a la vez. En la GPU conviene,
porque el oráculo genera en lotes; el análisis de UCB1 se aplica igual con la
recompensa promedio del lote, que sigue en [0, 1].
"""

import math

from .presupuesto import OraculoContado, PresupuestoAgotado


def ucb1(oraculo, configs, instancias, B, paso=1, semilla=1):
    """Reparte B consultas entre `configs` con UCB1 y recomienda la más tirada.

    `oraculo` ya debería ser un `OraculoContado`; el tope que manda es el suyo,
    y `B` acota además las tiradas de este algoritmo.

    Returns
    -------
    dict
        config, precision (observada en sus n instancias), n (de la
        recomendada), tiradas (instancias por config, en el orden de
        `configs`), consultas (instancias pedidas, contando las cacheadas) y
        agotado.
    """
    k = len(configs)
    n_inst = len(instancias)
    if k * paso > B:
        raise ValueError(f"B={B} no alcanza para medir una vez cada config (|C|={k}, paso={paso})")
    aciertos = [0.0] * k
    vistas = [0] * k
    salida = {"config": None, "precision": None, "n": 0, "tiradas": vistas,
              "consultas": 0, "agotado": False}

    def tirar(i):
        lote = instancias[vistas[i]: vistas[i] + paso]
        r = oraculo.evaluar(configs[i], lote, semilla=semilla)
        aciertos[i] += r.precision * len(lote)
        vistas[i] += len(lote)
        salida["consultas"] += len(lote)

    try:
        for i in range(k):
            tirar(i)
        while salida["consultas"] + paso <= B:
            N = sum(vistas)
            vivos = [i for i in range(k) if vistas[i] < n_inst]
            if not vivos:
                break
            i = max(vivos, key=lambda j: aciertos[j] / vistas[j]
                    + math.sqrt(2 * math.log(N) / vistas[j]))
            tirar(i)
    except PresupuestoAgotado:
        salida["agotado"] = True

    # Más tirado; a igual número de tiradas, mayor precisión; luego el orden.
    mejor = max(range(k), key=lambda j: (vistas[j], aciertos[j] / max(vistas[j], 1), -j))
    salida.update(config=dict(configs[mejor]), n=vistas[mejor],
                  precision=aciertos[mejor] / max(vistas[mejor], 1))
    return salida


def reparto_ucb1(oraculo, configs, instancias, B, semilla=1, paso=1):
    """UCB1 con su propio contador de B consultas, con la forma de los otros repartos."""
    contado = OraculoContado(oraculo, B, "ucb1")
    r = ucb1(contado, configs, instancias, B, paso=paso, semilla=semilla)
    return {"metodo": "ucb1", "config": r["config"], "precision": r["precision"],
            "n": r["n"], "consultas": contado.consultas, "contador": contado}
