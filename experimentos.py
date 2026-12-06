"""
experimentos.py — validación experimental de las funciones de eficiencia.

    python experimentos.py            # todos los experimentos (≈ 1–2 min en CPU)
    python experimentos.py e1 e3      # solo algunos

Corre cada algoritmo sobre el oráculo sintético para tamaños crecientes de la
entrada y mide dos cosas:

- consultas: lo que cuenta `OraculoContado`, la unidad de costo del informe;
  se compara con la fórmula T(n) deducida, que debe coincidir o acotarla;
- tiempo: segundos de CPU (mediana de 3 corridas), que se ajusta a c·f(n) con
  f la función teórica, para contrastar el crecimiento observado con el predicho.

Con el LLM, cada consulta cuesta una generación (≈ 2 s en la T4 de Colab), así
que el tiempo real en GPU es proporcional a las consultas. En CPU el oráculo
sintético cuesta microsegundos por consulta y el tiempo medido incluye el de
los propios algoritmos.

Escribe un CSV y un PNG por experimento en `resultados/experimentos/`.
"""

import csv
import itertools
import math
import random
import statistics
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from busqueda import (  # noqa: E402
    RANURAS,
    OraculoContado,
    backtracking,
    con_temperaturas,
    descenso_coordenadas,
    diagnosticar,
    espacio_reducido,
    fuerza_bruta,
    reparto_adaptativo,
    reparto_ucb1,
    reparto_uniforme,
    recocido_simulado,
    rondas,
    successive_halving,
)
from busqueda.sintetico import OraculoSintetico, Resultado, generar_instancias  # noqa: E402

SALIDA = Path(__file__).resolve().parent / "resultados" / "experimentos"

# Paleta de referencia (validada: tres primeros cupos, todos los pares) y tinta.
AZUL, NARANJA, AQUA = "#257de0", "#f47230", "#00b894"
TINTA, TINTA_2, GRILLA, EJE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"


# ---- utilidades --------------------------------------------------------------

def cronometrar(fn, repeticiones=3):
    """Mediana de `repeticiones` corridas de fn(); devuelve (segundos, último resultado)."""
    tiempos, r = [], None
    for _ in range(repeticiones):
        t = time.perf_counter()
        r = fn()
        tiempos.append(time.perf_counter() - t)
    return statistics.median(tiempos), r


def ajustar(medido, teorico):
    """c de mínimos cuadrados para medido ≈ c·teorico, y R² del ajuste."""
    c = sum(m * t for m, t in zip(medido, teorico)) / sum(t * t for t in teorico)
    media = statistics.fmean(medido)
    ss_tot = sum((m - media) ** 2 for m in medido)
    ss_res = sum((m - c * t) ** 2 for m, t in zip(medido, teorico))
    return c, 1 - ss_res / ss_tot if ss_tot else 1.0


def pendiente_loglog(x, y):
    """Pendiente de log y contra log x: el exponente observado del crecimiento."""
    lx, ly = [math.log(v) for v in x], [math.log(v) for v in y]
    mx, my = statistics.fmean(lx), statistics.fmean(ly)
    return sum((a - mx) * (b - my) for a, b in zip(lx, ly)) / sum((a - mx) ** 2 for a in lx)


def guardar_csv(nombre, filas):
    SALIDA.mkdir(parents=True, exist_ok=True)
    with open(SALIDA / f"{nombre}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def lienzo(paneles=2, ancho=10.0, alto=4.0):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 10, "axes.edgecolor": EJE,
        "axes.labelcolor": TINTA_2, "xtick.color": TINTA_2, "ytick.color": TINTA_2,
        "axes.titlecolor": TINTA, "axes.titlesize": 11, "legend.frameon": False,
    })
    fig, ejes = plt.subplots(1, paneles, figsize=(ancho, alto))
    ejes = ejes if paneles > 1 else [ejes]
    for ax in ejes:
        ax.grid(True, color=GRILLA, linewidth=0.8)
        ax.set_axisbelow(True)
        for lado in ("top", "right"):
            ax.spines[lado].set_visible(False)
    return fig, ejes


def serie(ax, x, y, color, marcador, etiqueta, rotulo=None, linea=True):
    """Puntos medidos; `linea=False` deja solo los marcadores, para que la curva
    teórica que pasa por ellos se vea. `rotulo` pone el nombre al final."""
    ax.plot(x, y, color=color, linewidth=2 if linea else 0, marker=marcador, markersize=8,
            markeredgecolor="white", markeredgewidth=1.5, label=etiqueta, zorder=3,
            solid_capstyle="round", solid_joinstyle="round")
    if rotulo:
        ax.annotate(rotulo, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TINTA, fontsize=9)


def teorica(ax, x, y, etiqueta, rotulo=None):
    """Curva de la fórmula; `rotulo` la nombra en su extremo derecho."""
    ax.plot(x, y, color=TINTA_2, linewidth=1.5, label=etiqueta, zorder=4)
    if rotulo:
        ax.annotate(rotulo, (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TINTA_2, fontsize=8.5)
        ax.margins(x=0.12)


def cerrar(fig, nombre, titulo):
    fig.suptitle(titulo, color=TINTA, fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    SALIDA.mkdir(parents=True, exist_ok=True)
    fig.savefig(SALIDA / f"{nombre}.png", dpi=160)
    plt.close(fig)


class OraculoPeorCaso:
    """Oráculo adversario para el backtracking: la cota es válida pero no poda.

    Toda config parcial acierta todo (precisión 1) y toda config completa
    acierta la mitad. La precisión parcial sigue siendo una cota superior de
    sus completaciones, pero ninguna hoja la alcanza, así que nunca se cumple
    cota ≤ mejor y el árbol se recorre entero: es el peor caso de la Ecuación 6.
    """

    def __init__(self, ranuras):
        self.ranuras = ranuras

    def evaluar(self, config, instancias, semilla=1):
        completa = all(r in config for r in self.ranuras)
        p = 0.5 if completa else 1.0
        return Resultado(p, [], len(instancias))


def opciones_sin_limpia(o, ranuras, m):
    """m opciones por ranura, sin la limpia: el óptimo no es trivial."""
    return {r: [x for x in range(8) if x != o._limpia[r]][:m] for r in ranuras}


# ---- E1: backtracking y fuerza bruta cuando crece k ----------------------------

def e1():
    """|C| = m^k con m = 3 y k = 2..8, n = 100: crecimiento exponencial en k."""
    m, n = 3, 100
    filas = []
    for k in range(2, 9):
        ranuras = [f"r{i}" for i in range(k)]
        o = OraculoSintetico(semilla=k, ruido=0.1, ranuras=ranuras,
                             datos=generar_instancias(n, semilla=k))
        opciones = opciones_sin_limpia(o, ranuras, m)
        configs = [dict(zip(ranuras, c)) for c in itertools.product(*opciones.values())]
        C = len(configs)
        cota = n * sum(m ** d for d in range(1, k + 1))

        t_fb, (cont_fb, _) = cronometrar(
            lambda: (lambda c: (c, fuerza_bruta(c, configs, o.datos)))(OraculoContado(o, 10**9)))
        t_bt, (cont_bt, r_bt) = cronometrar(
            lambda: (lambda c: (c, backtracking(c, opciones, o.datos, ranuras=ranuras)))(
                OraculoContado(o, 10**9)))
        peor = OraculoPeorCaso(ranuras)
        t_pc, (cont_pc, r_pc) = cronometrar(
            lambda: (lambda c: (c, backtracking(c, opciones, generar_instancias(n), ranuras=ranuras)))(
                OraculoContado(peor, 10**9)))
        filas.append({
            "k": k, "m": m, "C": C, "n": n,
            "consultas_fuerza_bruta": cont_fb.consultas, "formula_fuerza_bruta": C * n,
            "consultas_backtracking": cont_bt.consultas, "nodos_backtracking": r_bt["nodos"],
            "consultas_peor_caso": cont_pc.consultas, "formula_peor_caso": cota,
            "segundos_fuerza_bruta": t_fb, "segundos_backtracking": t_bt,
            "segundos_peor_caso": t_pc,
        })
    guardar_csv("e1_backtracking_k", filas)

    C = [f["C"] for f in filas]
    fig, (a, b) = lienzo()
    teorica(a, C, [f["formula_peor_caso"] for f in filas], "Fórmulas (curvas grises)", "Ec. 6")
    teorica(a, C, [f["formula_fuerza_bruta"] for f in filas], None, "|C|·n")
    serie(a, C, [f["consultas_peor_caso"] for f in filas], NARANJA, "s", "Backtracking, oráculo adversario", linea=False)
    serie(a, C, [f["consultas_fuerza_bruta"] for f in filas], AZUL, "o", "Fuerza bruta (fórmula |C|·n)", linea=False)
    serie(a, C, [f["consultas_backtracking"] for f in filas], AQUA, "^", "Backtracking, oráculo sintético")
    a.set(xscale="log", yscale="log", xlabel="|C| = 3^k  (k = 2 … 8)", ylabel="consultas",
          title="Consultas")
    a.legend(loc="upper left", fontsize=8)

    for clave, color, marca, nombre, teo_clave in (
            ("fuerza_bruta", AZUL, "o", "Fuerza bruta", "formula_fuerza_bruta"),
            ("peor_caso", NARANJA, "s", "Backtracking adversario", "formula_peor_caso"),
            ("backtracking", AQUA, "^", "Backtracking sintético", None)):
        t = [f[f"segundos_{clave}"] for f in filas]
        if teo_clave:
            _, r2 = ajustar(t, [f[teo_clave] for f in filas])
            nombre += f" (R² = {r2:.3f} contra su fórmula)"
        serie(b, C, t, color, marca, nombre)
    teorica(b, C, [ajustar([f["segundos_fuerza_bruta"] for f in filas], [x * n for x in C])[0] * x * n
                   for x in C], "c·|C|·n ajustado a fuerza bruta")
    b.set(xscale="log", yscale="log", xlabel="|C|", ylabel="segundos (CPU)", title="Tiempo")
    b.legend(loc="upper left", fontsize=8)
    cerrar(fig, "e1_backtracking_k", "E1 · Backtracking y fuerza bruta con k categorías de 3 opciones (n = 100)")
    return filas


# ---- E2: backtracking y fuerza bruta cuando crece n ----------------------------

def e2():
    """|C| = 32 (k = 5, m = 2) y n = 50 … 3200: crecimiento lineal en n."""
    filas = []
    for n in (50, 100, 200, 400, 800, 1600, 3200):
        o = OraculoSintetico(semilla=1, ruido=0.1, datos=generar_instancias(n, semilla=1))
        opciones = opciones_sin_limpia(o, RANURAS, 2)
        C = espacio_reducido(opciones)
        t_fb, cont_fb = cronometrar(
            lambda: (lambda c: (fuerza_bruta(c, C, o.datos), c)[1])(OraculoContado(o, 10**9)))
        t_bt, cont_bt = cronometrar(
            lambda: (lambda c: (backtracking(c, opciones, o.datos), c)[1])(OraculoContado(o, 10**9)))
        filas.append({"n": n, "C": len(C), "consultas_fuerza_bruta": cont_fb.consultas,
                      "formula_fuerza_bruta": len(C) * n, "consultas_backtracking": cont_bt.consultas,
                      "segundos_fuerza_bruta": t_fb, "segundos_backtracking": t_bt})
    guardar_csv("e2_backtracking_n", filas)

    x = [f["n"] for f in filas]
    fig, (a, b) = lienzo()
    teorica(a, x, [f["formula_fuerza_bruta"] for f in filas], "Fórmulas (curvas grises)", "32·n")
    teorica(a, x, [62 * v for v in x], None, "Ec. 6: 62·n")
    serie(a, x, [f["consultas_fuerza_bruta"] for f in filas], AZUL, "o", "Fuerza bruta", linea=False)
    serie(a, x, [f["consultas_backtracking"] for f in filas], AQUA, "^", "Backtracking")
    a.set(xscale="log", yscale="log", xlabel="n (instancias)", ylabel="consultas", title="Consultas")
    a.legend(loc="upper left", fontsize=8)
    for clave, color, marca, nombre in (("fuerza_bruta", AZUL, "o", "Fuerza bruta"),
                                        ("backtracking", AQUA, "^", "Backtracking")):
        t = [f[f"segundos_{clave}"] for f in filas]
        _, r2 = ajustar(t, x)
        serie(b, x, t, color, marca, f"{nombre} (pendiente {pendiente_loglog(x, t):.2f}, R² = {r2:.3f})")
    c, _ = ajustar([f["segundos_fuerza_bruta"] for f in filas], x)
    teorica(b, x, [c * v for v in x], "c·n ajustado")
    b.set(xscale="log", yscale="log", xlabel="n (instancias)", ylabel="segundos (CPU)", title="Tiempo")
    b.legend(loc="upper left", fontsize=8)
    cerrar(fig, "e2_backtracking_n", "E2 · Backtracking y fuerza bruta con |C| = 32 fijo y n creciente")
    return filas


# ---- E3: Successive Halving cuando crece |C| ------------------------------------

def muestrear_configs(cantidad, semilla=0):
    rng = random.Random(semilla)
    vistos = set()
    while len(vistos) < cantidad:
        vistos.add(tuple(rng.randrange(8) for _ in RANURAS))
    return [dict(zip(RANURAS, c), temperatura=0.0) for c in sorted(vistos)]


def e3():
    """|C| = 2^5 … 2^12 configs del catálogo, n0 = 2: T = |C|·n0·log2|C|."""
    n0 = 2
    filas = []
    for e in range(5, 13):
        C = muestrear_configs(2 ** e, semilla=e)
        inst = generar_instancias(n0 * 2 ** (e - 1), semilla=e)
        o = OraculoSintetico(semilla=e, ruido=0.1, datos=inst)
        t, (cont, r) = cronometrar(
            lambda: (lambda c: (c, successive_halving(c, C, inst, n0)))(OraculoContado(o, 10**9)))
        filas.append({"C": len(C), "R": r["rondas"], "n0": n0, "n": len(inst),
                      "consultas_nominales": r["consultas_nominales"],
                      "formula_nominal": len(C) * n0 * math.log2(len(C)),
                      "consultas_reales": cont.consultas,
                      "formula_real": len(C) * n0 * (r["rondas"] + 1) / 2,
                      "segundos": t})
    guardar_csv("e3_halving", filas)

    x = [f["C"] for f in filas]
    fig, (a, b) = lienzo()
    teorica(a, x, [f["formula_nominal"] for f in filas], "Fórmulas (curvas grises)", "Ec. 7")
    teorica(a, x, [f["formula_real"] for f in filas], None, "Ec. 8")
    serie(a, x, [f["consultas_nominales"] for f in filas], AZUL, "o", "Nominales medidas", linea=False)
    serie(a, x, [f["consultas_reales"] for f in filas], NARANJA, "s", "Reales medidas", linea=False)
    a.set(xscale="log", yscale="log", xlabel="|C|", ylabel="consultas", title="Consultas")
    a.legend(loc="upper left", fontsize=8)
    t = [f["segundos"] for f in filas]
    teo = [f["formula_nominal"] for f in filas]
    c, r2 = ajustar(t, teo)
    serie(b, x, t, AZUL, "o", f"Medido (R² = {r2:.3f} contra |C|·log2|C|)")
    teorica(b, x, [c * v for v in teo], "c·|C|·n0·log2|C| ajustado")
    b.set(xscale="log", yscale="log", xlabel="|C|", ylabel="segundos (CPU)", title="Tiempo")
    b.legend(loc="upper left", fontsize=8)
    cerrar(fig, "e3_halving", "E3 · Successive Halving con |C| = 2^5 … 2^12 y n0 = 2")
    return filas


# ---- E4: variante 1, Successive Halving con temperatura -------------------------

def e4():
    """|C| = 2^5 … 2^10 con temperatura fija y con las tres temperaturas (|C|·3)."""
    n0 = 2
    filas = []
    for e in range(5, 11):
        base = muestrear_configs(2 ** e, semilla=e)
        for nombre, C in (("fija", base), ("tres", con_temperaturas(base))):
            R = rondas(len(C))  # ⌊log2|C|⌋
            inst = generar_instancias(n0 * 2 ** (R - 1), semilla=e)
            o = OraculoSintetico(semilla=e, ruido=0.1, datos=inst)
            t, (cont, r) = cronometrar(
                lambda: (lambda c: (c, successive_halving(c, C, inst, n0)))(OraculoContado(o, 10**9)))
            filas.append({"C_base": len(base), "temperaturas": nombre, "C": len(C), "R": R,
                          "consultas_nominales": r["consultas_nominales"],
                          "formula": n0 * sum((len(C) >> j) * 2 ** j for j in range(R)),
                          "formula_simple": len(C) * n0 * math.log2(len(C)),
                          "consultas_reales": cont.consultas, "segundos": t,
                          "ganadora_temperatura": r["config"]["temperatura"]})
    guardar_csv("e4_halving_temperatura", filas)

    fig, (a, b) = lienzo()
    for nombre, color, marca, etiqueta in (("fija", AZUL, "o", "Temperatura fija (|C|)"),
                                           ("tres", NARANJA, "s", "Tres temperaturas (3|C|)")):
        fs = [f for f in filas if f["temperaturas"] == nombre]
        x = [f["C_base"] for f in fs]
        teorica(a, x, [f["formula"] for f in fs], None, "3|C|" if nombre == "tres" else "|C|")
        serie(a, x, [f["consultas_nominales"] for f in fs], color, marca, etiqueta, linea=False)
    a.lines[0].set_label("n0·Σ ⌊|C|/2^r⌋·2^r (curvas grises)")
    a.set(xscale="log", yscale="log", xlabel="|C| sin temperatura", ylabel="consultas nominales",
          title="Consultas")
    a.legend(loc="upper left", fontsize=8)
    fs0 = [f for f in filas if f["temperaturas"] == "fija"]
    fs3 = [f for f in filas if f["temperaturas"] == "tres"]
    x = [f["C_base"] for f in fs0]
    razon = [f3["consultas_nominales"] / f0["consultas_nominales"] for f0, f3 in zip(fs0, fs3)]
    teo = [f3["formula"] / f0["formula"] for f0, f3 in zip(fs0, fs3)]
    teorica(b, x, teo, "Razón de las fórmulas exactas")
    b.plot(x, [3 * math.log2(3 * v) / math.log2(v) for v in x], color=EJE, linewidth=1.5,
           label="3·log2(3|C|)/log2|C| (aproximación continua)")
    serie(b, x, razon, NARANJA, "s", "Razón medida", linea=False)
    b.axhline(3, color=EJE, linewidth=1)
    b.set(xscale="log", xlabel="|C| sin temperatura", ylabel="consultas con / sin temperatura",
          title="Cuánto encarece la variante 1")
    b.legend(loc="upper right", fontsize=8)
    cerrar(fig, "e4_halving_temperatura", "E4 · Variante 1: la temperatura como decisión triplica |C|")
    return filas


# ---- E5: descenso por coordenadas cuando crecen las opciones ---------------------

def e5():
    """m = 2 … 8 opciones por ranura, n0 = 100: T ≤ n0·(1 + I·k·(m−1))."""
    filas = []
    for m in range(2, 9):
        for mundo in range(5):
            o = OraculoSintetico(semilla=100 + mundo, ruido=0.1)
            opciones = {r: list(range(m)) for r in RANURAS}
            t, (cont, r) = cronometrar(
                lambda: (lambda c: (c, descenso_coordenadas(c, opciones, o.datos)))(
                    OraculoContado(o, 10**9)))
            I = r["iteraciones"]
            filas.append({"m": m, "mundo": mundo, "n0": 100, "iteraciones": I,
                          "consultas": cont.consultas, "cota": 100 * (1 + I * 5 * (m - 1)),
                          "segundos": t})
    guardar_csv("e5_coordenadas", filas)

    ms = sorted({f["m"] for f in filas})
    prom = lambda clave: [statistics.fmean(f[clave] for f in filas if f["m"] == m) for m in ms]  # noqa: E731
    fig, (a, b) = lienzo()
    teorica(a, ms, prom("cota"), "Ec. 9 con las I medidas: n0·(1 + I·k·(m−1))")
    serie(a, ms, prom("consultas"), AZUL, "o", "Consultas medidas (promedio de 5 mundos)", linea=False)
    a.set(xlabel="m (opciones por categoría)", ylabel="consultas", title="Consultas")
    a.legend(loc="upper left", fontsize=8)
    t = prom("segundos")
    c, r2 = ajustar(t, prom("cota"))
    serie(b, ms, t, AZUL, "o", f"Medido (R² = {r2:.3f})")
    teorica(b, ms, [c * v for v in prom("cota")], "c·T_CD ajustado")
    b.set(xlabel="m (opciones por categoría)", ylabel="segundos (CPU)", title="Tiempo")
    b.legend(loc="upper left", fontsize=8)
    cerrar(fig, "e5_coordenadas", "E5 · Descenso por coordenadas con k = 5, n0 = 100 y m creciente")
    return filas


# ---- E6: variante 2, UCB1 frente a los otros repartos ----------------------------

MUNDOS_E6 = 100


def e6():
    """Arrepentimiento simple contra B en 100 mundos sintéticos con ruido 0.3 (la guía pide ≥ 100)."""
    Bs = (64, 160, 320, 640, 1280, 2560)
    filas = []
    for mundo in range(MUNDOS_E6):
        o = OraculoSintetico(semilla=200 + mundo, ruido=0.3)
        referencia = generar_instancias(3000, semilla=900 + mundo, inicio=10_000)
        opciones, _ = diagnosticar(o, o.datos[:20], k=2)
        C = espacio_reducido(opciones)
        verdad = {i: o.evaluar(c, referencia).precision for i, c in enumerate(C)}
        mejor = max(verdad.values())
        indice = {tuple(sorted(c.items())): i for i, c in enumerate(C)}
        for B in Bs:
            for correr in (reparto_uniforme, reparto_adaptativo, reparto_ucb1):
                try:
                    t, r = cronometrar(lambda: correr(o, C, o.datos, B), repeticiones=1)
                except ValueError:
                    continue
                p = verdad[indice[tuple(sorted(r["config"].items()))]]
                filas.append({"mundo": mundo, "B": B, "metodo": r["metodo"],
                              "consultas": r["consultas"], "arrepentimiento": mejor - p,
                              "acierta_la_mejor": int(p == mejor), "segundos": t})
    guardar_csv("e6_repartos", filas)

    fig, (a, b) = lienzo()
    for metodo, color, marca, nombre in (("uniforme", AZUL, "o", "Uniforme"),
                                         ("adaptativo", NARANJA, "s", "Adaptativo (SH)"),
                                         ("ucb1", AQUA, "^", "UCB1 (variante 2)")):
        xs = [B for B in Bs if any(f["B"] == B and f["metodo"] == metodo for f in filas)]
        ys = [100 * statistics.fmean(f["arrepentimiento"] for f in filas
                                     if f["B"] == B and f["metodo"] == metodo) for B in xs]
        serie(a, xs, ys, color, marca, nombre)
        cs = [statistics.fmean(f["consultas"] for f in filas if f["B"] == B and f["metodo"] == metodo)
              for B in xs]
        serie(b, xs, cs, color, marca, nombre)
    a.set(xscale="log", xlabel="presupuesto B (consultas)", ylabel="puntos de precisión perdidos",
          title=f"Arrepentimiento simple (promedio de {MUNDOS_E6} mundos)")
    a.legend(loc="upper right", fontsize=8)
    teorica(b, list(Bs), list(Bs), "B")
    b.set(xscale="log", yscale="log", xlabel="presupuesto B", ylabel="consultas usadas",
          title="Consultas usadas (uniforme y UCB1 = B)")
    b.legend(loc="upper left", fontsize=8)
    cerrar(fig, "e6_repartos", "E6 · Variante 2: UCB1 frente al reparto uniforme y al adaptativo (|C| = 32)")
    return filas


# ---- E7: variante 3, recocido simulado frente a coordenadas -----------------------

def mejor_hasta(contador):
    """Curva (consultas acumuladas, mejor precisión observada) a partir del registro."""
    xs, ys, acum, mejor = [], [], 0, 0.0
    for e in contador.registro:
        acum += e["nuevas"]
        mejor = max(mejor, e["precision"])
        xs.append(acum)
        ys.append(mejor)
    return xs, ys


def e7():
    """Costo del recocido contra I, y calidad a igual presupuesto contra coordenadas."""
    n = 50
    filas_costo = []
    for I in (10, 20, 40, 80, 160, 320):
        o = OraculoSintetico(semilla=7, ruido=0.1, datos=generar_instancias(n, semilla=7))
        inicio = {r: 0 for r in RANURAS} | {"temperatura": 0.0}
        t, (cont, r) = cronometrar(
            lambda: (lambda c: (c, recocido_simulado(c, o.datos, inicio, max_iter=I)))(
                OraculoContado(o, 10**9)))
        filas_costo.append({"I": I, "n": n, "consultas": cont.consultas, "cota": n * (1 + I),
                            "iteraciones": r["iteraciones"], "segundos": t})
    guardar_csv("e7_recocido_costo", filas_costo)

    B = 3000
    grilla = list(range(0, B + 1, 100))
    curvas = {"recocido": [], "coordenadas": []}
    filas_calidad = []
    for mundo in range(30):
        o = OraculoSintetico(semilla=300 + mundo, ruido=0.1, datos=generar_instancias(n, semilla=mundo))
        rng = random.Random(mundo)
        inicio = {r: rng.randrange(8) for r in RANURAS} | {"temperatura": 0.0}
        completo = {r: list(range(8)) for r in RANURAS}
        for nombre, correr in (
            ("recocido", lambda c: recocido_simulado(c, o.datos, inicio, max_iter=2000,
                                                     semilla_busqueda=mundo)),
            ("coordenadas", lambda c: descenso_coordenadas(c, completo, o.datos, inicio=inicio)),
        ):
            cont = OraculoContado(o, B, nombre)
            r = correr(cont)
            xs, ys = mejor_hasta(cont)
            curvas[nombre].append([max([y for x, y in zip(xs, ys) if x <= g] or [0]) for g in grilla])
            filas_calidad.append({"mundo": mundo, "metodo": nombre, "consultas": cont.consultas,
                                  "precision": r["precision"],
                                  "convergio": r.get("convergio", "")})
    guardar_csv("e7_recocido_calidad", filas_calidad)

    fig, (a, b) = lienzo()
    x = [f["I"] for f in filas_costo]
    teorica(a, x, [f["cota"] for f in filas_costo], "n·(1 + I)")
    serie(a, x, [f["consultas"] for f in filas_costo], AZUL, "o", "Consultas medidas", linea=False)
    a.set(xscale="log", yscale="log", xlabel="I (iteraciones)", ylabel="consultas",
          title="Costo del recocido (n = 50)")
    a.legend(loc="upper left", fontsize=8)
    for nombre, color, marca, etiqueta in (("coordenadas", AZUL, None, "Coordenadas (8 opciones)"),
                                           ("recocido", AQUA, None, "Recocido simulado (variante 3)")):
        prom = [100 * statistics.fmean(c[i] for c in curvas[nombre]) for i in range(len(grilla))]
        b.plot(grilla, prom, color=color, linewidth=2, label=etiqueta)
    b.set(xlabel="consultas gastadas", ylabel="mejor precisión observada (%)",
          title="Calidad a igual presupuesto (30 mundos)")
    b.legend(loc="lower right", fontsize=8)
    cerrar(fig, "e7_recocido", "E7 · Variante 3: recocido simulado sobre el catálogo completo")
    return filas_costo, filas_calidad


EXPERIMENTOS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5, "e6": e6, "e7": e7}


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    pedidos = sys.argv[1:] or list(EXPERIMENTOS)
    for nombre in pedidos:
        t = time.perf_counter()
        EXPERIMENTOS[nombre]()
        print(f"{nombre}: listo en {time.perf_counter() - t:.1f} s → {SALIDA / nombre}*")


if __name__ == "__main__":
    main()
