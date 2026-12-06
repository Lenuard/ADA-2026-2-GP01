"""
reglas.py — el modelo de reglas del informe (Ec. 2) con conjuntos explícitos.

Cada opción o de cada ranura tiene un conjunto S(o) de familias que hace
**cumplir** y un conjunto D(o) de familias que hace **fallar**; el modelo sin
instrucciones cumple por sí solo S0. Para una config c,

    S(c) = S0 ∪ S(c_1) ∪ … ∪ S(c_k),   D(c) = D(c_1) ∪ … ∪ D(c_k),

y una instancia x acierta si y solo si R(x) ⊆ S(c) y R(x) ∩ D(c) = ∅.

`sintetico.py` implementa el caso en que las opciones solo rompen (S = ∅ y S0
lo cumple todo). Este módulo admite los dos efectos a la vez, que es lo que
hace falta para el contraejemplo de la búsqueda local: una opción que ayuda a
unas instancias y rompe otras.

`OraculoReglas` tiene la misma interfaz que los otros oráculos
(`evaluar(config, instancias, semilla)` → `Resultado`), así que los
algoritmos de `busqueda` corren sobre él sin cambios.
"""

from .sintetico import Resultado


class OraculoReglas:
    """Oráculo exacto del modelo de reglas, con S(o), D(o) y S0 dados.

    Parameters
    ----------
    ranuras:
        Nombres de las categorías, en orden.
    cumple, rompe:
        Dict ranura → lista (una entrada por opción) de conjuntos de familias:
        S(o) y D(o).
    instancias:
        Lista de dicts con `id` e `ids` (las familias que exige, R(x)).
    base:
        S0, lo que el modelo cumple sin instrucciones.
    nombres:
        Dict ranura → nombre legible de cada opción (p. ej. "A1"), para las trazas.
    """

    def __init__(self, ranuras, cumple, rompe, instancias, base=(), nombres=None):
        self.ranuras = list(ranuras)
        self.cumple = cumple
        self.rompe = rompe
        self.base = set(base)
        self.datos = list(instancias)
        self.validacion = []
        self.nombres = nombres or {r: [f"{r}{o + 1}" for o in range(len(cumple[r]))]
                                   for r in self.ranuras}

    def conjuntos(self, config):
        """(S(c), D(c)) de la Ecuación 2; las ranuras ausentes no aportan nada."""
        S, D = set(self.base), set()
        for r in self.ranuras:
            if r in config:
                S |= self.cumple[r][config[r]]
                D |= self.rompe[r][config[r]]
        return S, D

    def evaluar(self, config, instancias=None, semilla=1, **_):
        if instancias is None:
            instancias = self.datos
        S, D = self.conjuntos(config)
        trazas, aciertos = [], 0
        for x in instancias:
            # Primera familia que falla: rota por una opción o no cumplida.
            violo = next((f for f in x["ids"] if f in D or f not in S), None)
            if violo is None:
                aciertos += 1
            else:
                trazas.append({"id": x["id"], "violo": violo, "salida": ""})
        return Resultado(aciertos / len(instancias), trazas, len(instancias))

    def aciertos(self, config, instancias=None):
        """Número de instancias que acierta la config (precisión · n)."""
        r = self.evaluar(config, instancias)
        return round(r.precision * r.n)

    def nombre(self, config):
        """"(A1, B1)" para una config {"A": 0, "B": 0}."""
        return "(" + ", ".join(self.nombres[r][config[r]] for r in self.ranuras) + ")"


def contraejemplo_coordenadas(t=3):
    """Caso de control de la búsqueda local: parte de (A1, B1) y se queda en 1.

    Dos ranuras, A y B, con dos opciones cada una. Familias w, u1 y u2:

    - S(A1) = S(B1) = {w}: la opción 1 de cada ranura cumple w.
    - S(A2) = {u1}, D(A2) = {w}; S(B2) = {u2}, D(B2) = {w}: la opción 2 cumple
      su u y rompe w.
    - Instancias: x° exige {w}; t copias de x* exigen {u1, u2}. S0 = ∅.

    Aciertos (de t + 1 instancias):

        (A1, B1) = 1    (A2, B1) = 0    (A1, B2) = 0    (A2, B2) = t

    Desde (A1, B1), cambiar una sola ranura baja de 1 a 0, así que el descenso
    por coordenadas se detiene en 1. El óptimo (A2, B2) vale t y exige cambiar
    las dos ranuras **a la vez**, pasando por un valle de 0. La razón entre el
    óptimo local y el global es 1/t: no hay razón de aproximación constante.
    Es el argumento de "Óptimos locales" del informe con k = 2.

    Returns
    -------
    oraculo, opciones, inicio
        `OraculoReglas`, dict ranura → [0, 1] y la config (A1, B1).
    """
    ranuras = ["A", "B"]
    cumple = {"A": [{"w"}, {"u1"}], "B": [{"w"}, {"u2"}]}
    rompe = {"A": [set(), {"w"}], "B": [set(), {"w"}]}
    instancias = [{"id": 0, "ids": ["w"]}]
    instancias += [{"id": i, "ids": ["u1", "u2"]} for i in range(1, t + 1)]
    oraculo = OraculoReglas(ranuras, cumple, rompe, instancias)
    opciones = {r: [0, 1] for r in ranuras}
    inicio = {"A": 0, "B": 0}
    return oraculo, opciones, inicio
