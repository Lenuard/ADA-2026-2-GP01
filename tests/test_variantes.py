"""
Pruebas de la entrega final: presupuesto global y las tres variantes.

    python -m pytest tests/ -v
"""

import itertools
import math
import sys
from pathlib import Path

import pytest

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from busqueda import (  # noqa: E402
    RANURAS,
    OraculoContado,
    OraculoReglas,
    PresupuestoAgotado,
    backtracking,
    con_temperaturas,
    contraejemplo_coordenadas,
    descenso_coordenadas,
    espacio_reducido,
    fuerza_bruta,
    recocido_simulado,
    reparto_ucb1,
    successive_halving,
    ucb1,
    validar_config,
)
from busqueda.sintetico import OraculoSintetico, Resultado, generar_instancias  # noqa: E402


@pytest.fixture
def oraculo():
    return OraculoSintetico(semilla=0)


@pytest.fixture
def sin_limpia(oraculo):
    return {r: [o for o in range(8) if o != oraculo._limpia[r]][:2] for r in RANURAS}


CONFIG = {"rol": 1, "estrategia": 2, "formato": 3, "estilo": 4, "cierre": 5, "temperatura": 0.0}


# ---- presupuesto global ------------------------------------------------

def test_contador_anidado_cobra_en_los_dos(oraculo):
    campana = OraculoContado(oraculo, 1000, "campaña")
    a = OraculoContado(campana, 300, "a")
    b = OraculoContado(campana, 300, "b")
    a.evaluar(CONFIG, oraculo.datos[:50])
    b.evaluar(CONFIG, oraculo.datos[:80])   # 50 ya pagadas en la campaña
    assert (a.consultas, b.consultas, campana.consultas) == (50, 80, 80)
    assert campana.resumen()["por_etapa"] == {"a": 50, "b": 30}
    assert sum(campana.resumen()["por_etapa"].values()) == campana.consultas


def test_tope_global_corta_antes_de_generar(oraculo):
    campana = OraculoContado(oraculo, 60, "campaña")
    a = OraculoContado(campana, 1000, "a")
    a.evaluar(CONFIG, oraculo.datos[:50])
    antes = oraculo.generaciones
    with pytest.raises(PresupuestoAgotado):
        a.evaluar({**CONFIG, "rol": 0}, oraculo.datos[:20])
    assert oraculo.generaciones == antes
    assert (a.consultas, campana.consultas) == (50, 50)


def test_validar_se_cobra(oraculo):
    campana = OraculoContado(oraculo, 1000, "campaña")
    campana.validar(CONFIG, n=40)
    assert campana.consultas == 40
    assert campana.resumen()["por_etapa"] == {"validacion": 40}


def test_contador_persiste_en_disco(oraculo, tmp_path):
    ruta = str(tmp_path / "campana.json")
    c1 = OraculoContado(oraculo, 500, "campaña", ruta=ruta)
    c1.evaluar(CONFIG, oraculo.datos[:30])
    c2 = OraculoContado(oraculo, 500, "campaña", ruta=ruta)   # "Colab se reinició"
    assert c2.consultas == 30 and len(c2.registro) == 1
    c2.evaluar(CONFIG, oraculo.datos[:30])                   # ya pagado
    assert c2.consultas == 30


# ---- variante 1: temperatura -------------------------------------------

def test_con_temperaturas_triplica_el_espacio(sin_limpia):
    C = espacio_reducido(sin_limpia)
    Ct = con_temperaturas(C)
    assert len(Ct) == 3 * len(C) == 96
    for c in Ct:
        validar_config(c)
    assert {c["temperatura"] for c in Ct} == {0.0, 0.3, 0.7}


def test_halving_con_tope_acepta_96_configs(oraculo, sin_limpia):
    Ct = con_temperaturas(espacio_reducido(sin_limpia))
    with pytest.raises(ValueError):
        successive_halving(oraculo, Ct, oraculo.datos, n0=4)
    contado = OraculoContado(oraculo, 10**6)
    r = successive_halving(contado, Ct, oraculo.datos, n0=4, n_max=100)
    assert r["rondas"] == 6                      # ⌊log₂ 96⌋
    assert [h["evaluadas"] for h in r["historia"]] == [96, 48, 24, 12, 6, 3]
    assert max(h["n"] for h in r["historia"]) == 100
    assert contado.consultas <= r["consultas_nominales"]
    validar_config(r["config"])


def test_temperatura_sintetica_solo_empeora(oraculo, sin_limpia):
    """En el modelo sintético la temperatura agrega fallos; SH debe quedarse con 0.0."""
    for c in espacio_reducido(sin_limpia)[:5]:
        p0 = oraculo.evaluar(c).precision
        for t in (0.3, 0.7):
            assert oraculo.evaluar({**c, "temperatura": t}).precision <= p0
    r = successive_halving(oraculo, con_temperaturas(espacio_reducido(sin_limpia)),
                           oraculo.datos, n0=4, n_max=100)
    assert r["config"]["temperatura"] == 0.0


# ---- variante 2: UCB1 ----------------------------------------------------

def test_ucb1_no_pasa_de_B(oraculo, sin_limpia):
    C = espacio_reducido(sin_limpia)
    for B in (32, 100, 480, 1600):
        r = reparto_ucb1(oraculo, C, oraculo.datos, B)
        assert r["consultas"] <= B
        validar_config(r["config"])


def test_ucb1_reparte_exactamente_B(oraculo, sin_limpia):
    C = espacio_reducido(sin_limpia)
    r = ucb1(OraculoContado(oraculo, 10**6), C, oraculo.datos, B=500, paso=1)
    assert sum(r["tiradas"]) == r["consultas"] == 500
    assert r["n"] == max(r["tiradas"])


def test_ucb1_encuentra_la_limpia(oraculo):
    """Con un brazo claramente mejor y B suficiente, UCB1 lo recomienda."""
    limpia = {**oraculo._limpia, "temperatura": 0.0}
    otras = [{**limpia, "rol": o} for o in range(8) if o != limpia["rol"]]
    C = otras[:4] + [limpia] + otras[4:]
    r = ucb1(oraculo, C, oraculo.datos, B=400)
    assert r["config"] == limpia


def test_ucb1_pide_al_menos_una_tirada_por_brazo(oraculo, sin_limpia):
    with pytest.raises(ValueError):
        ucb1(oraculo, espacio_reducido(sin_limpia), oraculo.datos, B=31)


# ---- variante 3: recocido simulado ---------------------------------------

def test_recocido_respeta_su_cota_de_costo(oraculo):
    n, I = 40, 25
    contado = OraculoContado(oraculo, 10**6)
    r = recocido_simulado(contado, oraculo.datos[:n], CONFIG, max_iter=I)
    assert r["iteraciones"] == I == len(r["trayectoria"])
    assert contado.consultas <= n * (1 + I)
    validar_config(r["config"])


def test_recocido_es_reproducible_y_no_empeora_la_mejor():
    o = OraculoSintetico(semilla=2, ruido=0.1)
    a = recocido_simulado(o, o.datos, CONFIG, max_iter=30, semilla_busqueda=7)
    b = recocido_simulado(o, o.datos, CONFIG, max_iter=30, semilla_busqueda=7)
    assert a["config"] == b["config"] and a["trayectoria"] == b["trayectoria"]
    assert a["precision"] >= o.evaluar(CONFIG).precision
    assert a["precision"] == max(f["p_mejor"] for f in a["trayectoria"])


def test_recocido_no_pasa_de_B(oraculo):
    contado = OraculoContado(oraculo, 450)
    r = recocido_simulado(contado, oraculo.datos, CONFIG, max_iter=100)
    assert r["agotado"] and contado.consultas <= 450


# ---- fuerza bruta y crecimiento en k --------------------------------------

def test_fuerza_bruta_cuesta_C_por_n(oraculo, sin_limpia):
    C = espacio_reducido(sin_limpia)
    contado = OraculoContado(oraculo, 10**6)
    r = fuerza_bruta(contado, C, oraculo.datos)
    assert r["nodos"] == len(C)
    assert contado.consultas == len(C) * len(oraculo.datos)


@pytest.mark.parametrize("k", [2, 3, 6, 7])
def test_backtracking_igual_a_fuerza_bruta_con_k_ranuras(k):
    ranuras = [f"r{i}" for i in range(k)]
    o = OraculoSintetico(semilla=k, ranuras=ranuras, datos=generar_instancias(60, semilla=k))
    opciones = {r: [x for x in range(8) if x != o._limpia[r]][:3] for r in ranuras}
    configs = [dict(zip(ranuras, combo)) for combo in itertools.product(*opciones.values())]
    exacto = fuerza_bruta(o, configs, o.datos)["precision"]
    r = backtracking(OraculoContado(o, 10**7), opciones, o.datos, ranuras=ranuras)
    assert r["precision"] == pytest.approx(exacto)
    assert r["nodos"] <= sum(3 ** d for d in range(1, k + 1))
    assert math.isclose(o.evaluar(r["config"]).precision, exacto)


# ---- casos de control de la guía de la segunda entrega --------------------

class _Plano:
    """Oráculo que empata a todas: solo cuenta, para medir consultas sin costo."""

    def evaluar(self, config, instancias, semilla=1):
        return Resultado(0.5, [], len(instancias))


def _catalogo():
    return espacio_reducido({r: list(range(8)) for r in RANURAS})


def test_control_eliminacion_sucesiva_32768():
    C = _catalogo()
    r = successive_halving(_Plano(), C, generar_instancias(100), n0=1, n_max=100)
    assert len(C) == 32_768 and r["rondas"] == 15
    assert r["consultas_nominales"] == r["consultas_formula_tope"] == 280_376


def test_control_eliminacion_con_temperatura_98304():
    Ct = con_temperaturas(_catalogo())
    r = successive_halving(_Plano(), Ct, generar_instancias(100), n0=1, n_max=100)
    assert len(Ct) == 98_304 and r["rondas"] == 16
    assert r["consultas_nominales"] == r["consultas_formula_tope"] == 841_428


def test_contraejemplo_coordenadas_se_queda_en_1():
    o, opciones, inicio = contraejemplo_coordenadas(t=3)
    valores = {o.nombre({"A": a, "B": b}): o.aciertos({"A": a, "B": b})
               for a in (0, 1) for b in (0, 1)}
    assert valores == {"(A1, B1)": 1, "(A1, B2)": 0, "(A2, B1)": 0, "(A2, B2)": 3}
    r = descenso_coordenadas(o, opciones, o.datos, inicio=inicio, ranuras=["A", "B"])
    assert r["convergio"] and r["config"] == inicio and o.aciertos(r["config"]) == 1


def test_recocido_cruza_el_valle_del_contraejemplo():
    o, opciones, inicio = contraejemplo_coordenadas(t=3)
    r = recocido_simulado(o, o.datos, inicio, opciones=opciones, t0=0.25, max_iter=30,
                          semilla_busqueda=1, ranuras=["A", "B"])
    assert o.aciertos(r["config"]) == 3
    assert any(not f["aceptado"] or f["p_vecino"] < f["p_mejor"] for f in r["trayectoria"])


def test_modelo_de_reglas_ecuacion_2():
    o = OraculoReglas(["A"], {"A": [{"x"}, set()]}, {"A": [set(), {"y"}]},
                      [{"id": 0, "ids": ["x"]}, {"id": 1, "ids": ["y"]}], base={"y"})
    assert o.aciertos({"A": 0}) == 2      # cumple x; y viene de la base
    assert o.aciertos({"A": 1}) == 0      # no cumple x y rompe y
    assert o.aciertos({}) == 1            # config vacía: solo la base
