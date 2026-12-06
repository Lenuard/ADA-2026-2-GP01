"""
busqueda — algoritmos de búsqueda de configuraciones para el Proyecto Oráculo.

Python puro, sin torch: funciona con cualquier objeto que tenga
``evaluar(config, instancias, semilla)`` y devuelva algo con ``precision``,
``trazas`` y ``n``. En Colab es `oraculo.Oraculo`; en local, el
`OraculoSintetico` de `busqueda.sintetico`.

    from busqueda import diagnosticar, espacio_reducido, backtracking
    opciones, tabla = diagnosticar(oraculo, instancias, k=2)
    r = backtracking(OraculoContado(oraculo, B=2000), opciones, instancias)

Variantes de la entrega final (§4.5 del enunciado), una por algoritmo:
Successive Halving con la temperatura como decisión (`con_temperaturas`), el
reparto del presupuesto con UCB1 (`ucb1`) y el descenso por coordenadas
reemplazado por recocido simulado (`recocido_simulado`).
"""

from .backtracking import backtracking, fuerza_bruta
from .coordenadas import descenso_coordenadas
from .espacio import (
    N_OPCIONES,
    RANURAS,
    TEMPERATURA,
    TEMPERATURAS,
    completa,
    con_temperaturas,
    config_vacia,
    espacio_reducido,
    ordenar,
    validar_config,
    validar_entrega,
    vecinos,
)
from .halving import rondas, successive_halving
from .presupuesto import OraculoContado, PresupuestoAgotado
from .recocido import recocido_simulado
from .reglas import OraculoReglas, contraejemplo_coordenadas
from .reparto import comparar_repartos, n0_adaptativo, reparto_adaptativo, reparto_uniforme
from .trazas import diagnosticar
from .ucb import reparto_ucb1, ucb1
