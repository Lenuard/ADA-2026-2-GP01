"""
halving.py — Algoritmo 2: Successive Halving.

Ronda r = 0, 1, …, R−1 con R = ⌊log₂|C|⌋: cada sobreviviente se mide con
n_r = n0·2^r instancias, y pasa la mejor mitad, ⌊|S_r|/2⌋ (al menos una). En la
ronda r quedan entonces ⌊|C|/2^r⌋ configs, y la última ronda deja una sola. Las
configs malas se descartan con pocas instancias y el presupuesto se gasta en
distinguir a las buenas, que es donde el todo-o-nada necesita muestra.

Con |C| potencia de 2 la mitad es exacta y no importa cómo se redondee. Con
|C| = 98 304 (variante 1 sobre el catálogo completo) el piso es el que da las
841 428 consultas de la guía; con techo serían 17 rondas y 841 628.

Las instancias de cada ronda son un **prefijo** de las de la siguiente: los
sobrevivientes se comparan siempre sobre el mismo lote. Por eso hay dos cuentas:

- nominal: Σ_r |S_r|·n_r. Si |C| es potencia de 2, es exactamente
  |C|·n0·log₂|C|, porque cada ronda cuesta |S_r|·n_r = (|C|/2^r)·n0·2^r = |C|·n0.
- real: lo que cobra `OraculoContado`. Es menor, porque las primeras n_{r−1}
  instancias de un sobreviviente ya estaban pagadas.

Con `n_max` (usado en la variante 1, donde |C| = 96 no cabe en 100 instancias
con un n0 razonable) la muestra deja de duplicarse al llegar a n_max:
n_r = mín(n0·2^r, n_max). Las rondas topadas siguen descartando la mitad,
pero sobre instancias ya pagadas, así que su costo real es 0.
"""

import math

from .espacio import RANURAS
from .presupuesto import PresupuestoAgotado


def rondas(n_configs):
    """R = ⌊log₂|C|⌋: veces que se puede quedar con la mitad hasta dejar una."""
    return n_configs.bit_length() - 1 if n_configs > 1 else 0


def successive_halving(oraculo, configs, instancias, n0, semilla=1, n_max=None):
    """Devuelve la sobreviviente y las cuentas para contrastar con la fórmula.

    Sin `n_max`, lanza ValueError si la última ronda pide más instancias de las
    que hay. Con `n_max`, la muestra se topa en mín(n_max, len(instancias)).

    Returns
    -------
    dict
        config, precision (de la ganadora en su última ronda), rondas,
        consultas_nominales, consultas_formula (|C|·n0·log₂|C|, Ec. 7),
        consultas_formula_tope (Σ ⌊|C|/2^r⌋·n_r, Ec. 10), historia
        (evaluadas, n, mejor precisión y nominales acumuladas por ronda) y agotado.
    """
    vivos = [dict(c) for c in configs]
    R = rondas(len(vivos))
    if n_max is None:
        pide = n0 * 2 ** (R - 1) if R else n0
        if pide > len(instancias):
            raise ValueError(
                f"la última ronda pide {pide} instancias y hay {len(instancias)}: baje n0"
            )
        tope = pide
    else:
        tope = min(n_max, len(instancias))

    salida = {
        "config": vivos[0] if len(vivos) == 1 else None,
        "precision": None,
        "rondas": R,
        "consultas_nominales": 0,
        "consultas_formula": len(configs) * n0 * math.log2(len(configs)) if configs else 0,
        "consultas_formula_tope": sum((len(configs) >> r) * min(n0 * 2 ** r, tope)
                                      for r in range(R)),
        "historia": [],
        "agotado": False,
        "consultas_regla1": 0,
        "evaluadas_regla1": 0,
        "cambios_regla1": [],
    }
    # índices que aparecen en el espacio, por ranura: la regla 1 no sale de él.
    opciones = {k: sorted({c[k] for c in configs}) for k in RANURAS if configs and k in configs[0]}
    try:
        for r in range(R):
            n_r = min(n0 * 2 ** r, tope)
            lote = instancias[:n_r]
            puntajes = [
                (oraculo.evaluar(c, lote, semilla=semilla).precision, c) for c in vivos
            ]
            salida["consultas_nominales"] += len(vivos) * n_r
            evaluadas = len(puntajes)
            vivos, puntajes = pasan(oraculo, puntajes, len(vivos), r == R - 1, lote,
                                    opciones, semilla, salida)
            salida["historia"].append({"ronda": r, "n": n_r, "evaluadas": evaluadas,
                                       "mejor": puntajes[0][0],
                                       "nominales": salida["consultas_nominales"]})
            salida["config"], salida["precision"] = puntajes[0][1], puntajes[0][0]
    except PresupuestoAgotado:
        salida["agotado"] = True
    return salida


def pasan(oraculo, puntajes, n_vivos, ultima, lote, opciones, semilla, salida):
    """Decide qué configs pasan de una ronda a la siguiente.

    Pasa la mejor mitad, ⌊|S_r|/2⌋ (al menos una). Regla 1 (sustentación individual):
    al salir de la última ronda se prueba cambiar el índice de una sola ranura de la
    ganadora; si la precisión sobre el lote de esa ronda (las 100 instancias) sube, se
    acepta, y se sigue hasta que ningún cambio suba. Las consultas de este ajuste se
    cuentan aparte, en `consultas_regla1`, para no mezclarlas con las de la fórmula.
    """
    # sort estable: a igual precisión pasa la que venía antes.
    puntajes = sorted(puntajes, key=lambda par: -par[0])
    vivos = [c for _, c in puntajes[: max(1, n_vivos // 2)]]
    if not ultima:
        return vivos, puntajes

    p_mejor, mejor = puntajes[0]
    salida["precision_antes_regla1"], salida["config_antes_regla1"] = p_mejor, mejor
    cambio = True
    while cambio:
        cambio = False
        for ranura in opciones:
            for o in opciones[ranura]:
                if o == mejor[ranura]:
                    continue
                cand = {**mejor, ranura: o}
                p = oraculo.evaluar(cand, lote, semilla=semilla).precision
                salida["consultas_regla1"] += len(lote)
                salida["evaluadas_regla1"] += 1
                if p > p_mejor:
                    p_mejor, mejor, cambio = p, cand, True
                    salida["cambios_regla1"].append({"ranura": ranura, "opcion": o,
                                                     "precision": p})
    return [mejor], [(p_mejor, mejor)] + puntajes[1:]
