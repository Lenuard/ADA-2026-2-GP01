"""
controles.py — casos de control de la segunda entrega (G1 · Oráculo).

    python controles.py                          # los cinco casos, semilla 1
    python controles.py c1 c3                    # solo algunos
    python controles.py --semilla 7              # otra semilla del oráculo sintético
    python controles.py --datos otros.json       # con otras instancias
    python controles.py --salida carpeta/        # dónde dejar los logs

Corre en CPU, sin GPU ni red, sobre el oráculo sintético (o sobre el modelo de
reglas en el caso c3). Las consultas que se cuentan son las mismas que cobraría
el LLM; el oráculo solo cambia qué config gana, no cuánto cuesta buscarla.

| caso | qué comprueba | esperado |
|---|---|---|
| c1 | eliminación sucesiva sobre las 32 768 configs, n0 = 1, n = 100 | 280 376 consultas |
| c2 | la misma con la temperatura (variante 1): 98 304 configs | 841 428 consultas |
| c3 | contraejemplo de la búsqueda local desde (A1, B1) | coordenadas se queda en 1 |
| c4 | UCB1 (variante 2) frente al reparto uniforme, varios B, 100 repeticiones | tabla de arrepentimiento |
| c5 | backtracking = fuerza bruta (referencia exacta) | misma precisión |

Deja en `--salida` (por defecto `resultados/controles/`):

- `controles.log`: la traza completa de cada caso (rondas, iteraciones, tablas).
- `resumen.json`: por caso, resultado, esperado, ok, segundos y semilla.

`--datos` recibe un JSON con el formato de `datos_visibles.json`: una lista de
instancias con `id` e `ids` (familias que exige). Si trae `split`, se busca
con las de `busqueda` y se valida con las de `validacion`; si no, se usan
todas para buscar. Las familias del oráculo sintético salen de los `ids`.
"""

import argparse
import json
import logging
import statistics
import sys
import time
from pathlib import Path

from busqueda import (
    RANURAS,
    OraculoContado,
    backtracking,
    con_temperaturas,
    contraejemplo_coordenadas,
    descenso_coordenadas,
    diagnosticar,
    espacio_reducido,
    fuerza_bruta,
    recocido_simulado,
    reparto_ucb1,
    reparto_uniforme,
    successive_halving,
)
from busqueda.espacio import N_OPCIONES
from busqueda.sintetico import FAMILIAS, OraculoSintetico, generar_instancias

RAIZ = Path(__file__).resolve().parent
GUIA = {"c1": 280_376, "c2": 841_428}   # totales de la guía con n0 = 1 y n = 100
RUIDO = 0.1
log = logging.getLogger("controles")


# ---- datos y oráculo -----------------------------------------------------------

def cargar_instancias(ruta):
    """(busqueda, validacion, familias) desde un JSON con el formato de datos_visibles."""
    with open(ruta, encoding="utf-8") as f:
        datos = json.load(f)
    if isinstance(datos, dict):              # {"busqueda": [...], "validacion": [...]}
        busqueda, validacion = datos.get("busqueda", []), datos.get("validacion", [])
    elif any("split" in x for x in datos):
        busqueda = [x for x in datos if x.get("split") == "busqueda"]
        validacion = [x for x in datos if x.get("split") == "validacion"]
    else:
        busqueda, validacion = list(datos), []
    if not busqueda:
        raise ValueError(f"{ruta}: no hay instancias de búsqueda")
    for i, x in enumerate(busqueda + validacion):
        x.setdefault("id", f"i{i}")
        if not x.get("ids"):
            raise ValueError(f"{ruta}: la instancia {x['id']} no trae `ids`")
    familias = sorted({f for x in busqueda + validacion for f in x["ids"]})
    return busqueda, validacion, familias


def armar_oraculo(args, ruido=RUIDO, semilla=None):
    """Oráculo sintético con las instancias de `--datos` o con las generadas."""
    semilla = args.semilla if semilla is None else semilla
    if args.datos:
        busqueda, validacion, familias = args.instancias
        return OraculoSintetico(familias=familias, semilla=semilla, ruido=ruido,
                                datos=busqueda, validacion=validacion or None)
    return OraculoSintetico(semilla=semilla, ruido=ruido)


def catalogo_completo():
    """Las 8⁵ = 32 768 configs del catálogo, con temperatura 0.0."""
    return espacio_reducido({r: list(range(N_OPCIONES)) for r in RANURAS})


def nominal_guia(n_configs, n0, n):
    """Σ_r ⌊|C|/2^r⌋·mín(n0·2^r, n), r = 0..⌊log₂|C|⌋−1 (Ec. 10)."""
    total, r = 0, 0
    while n_configs >> r > 1:
        total += (n_configs >> r) * min(n0 * 2 ** r, n)
        r += 1
    return total


# ---- casos ---------------------------------------------------------------------

def _eliminacion(args, caso, configs, descripcion):
    o = armar_oraculo(args)
    inst = o.datos[:100]
    n = len(inst)
    log.info("%s · %s", caso, descripcion)
    log.info("  |C| = %d configs, n0 = 1, n = %d instancias de búsqueda, oráculo sintético "
             "semilla %d, ruido %.0f %%", len(configs), n, args.semilla, 100 * o.ruido)
    contado = OraculoContado(o, 10**12, caso)
    t = time.perf_counter()
    r = successive_halving(contado, configs, inst, n0=1, n_max=n)
    seg = time.perf_counter() - t
    log.info("  ronda  configs      n   mejor p̂   consultas acumuladas")
    for h in r["historia"]:
        log.info("  %5d %8d %6d   %6.1f %%   %12d",
                 h["ronda"], h["evaluadas"], h["n"], 100 * h["mejor"], h["nominales"])
    esperado = nominal_guia(len(configs), 1, n)
    log.info("  consultas (cada ronda paga sus n_r instancias): %d", r["consultas_nominales"])
    log.info("  fórmula Σ ⌊|C|/2^r⌋·mín(2^r, n):                 %d", esperado)
    if n == 100:
        log.info("  total de la guía:                                %d", GUIA[caso])
        esperado = GUIA[caso]
    log.info("  generaciones nuevas con caché (prefijos ya pagados): %d", contado.consultas)
    if "config_antes_regla1" in r:
        log.info("  regla 1 · ganadora de la última ronda: %s  p̂ = %.1f %%",
                 r["config_antes_regla1"], 100 * r["precision_antes_regla1"])
        for c in r["cambios_regla1"]:
            log.info("    acepta %s = %d → p̂ = %.1f %%", c["ranura"], c["opcion"],
                     100 * c["precision"])
        if not r["cambios_regla1"]:
            log.info("    ningún cambio de una ranura sube la precisión")
        log.info("    vecinos probados: %d · consultas de la regla 1: %d (aparte de las %d)",
                 r["evaluadas_regla1"], r["consultas_regla1"], r["consultas_nominales"])
    log.info("  ganadora: %s  p̂ = %.1f %% en %d inst · %.2f s",
             r["config"], 100 * r["precision"], r["historia"][-1]["n"], seg)
    return {"resultado": r["consultas_nominales"], "esperado": esperado,
            "ok": r["consultas_nominales"] == esperado, "segundos": seg,
            "detalles": {"rondas": r["rondas"], "configs": len(configs), "n": n,
                         "con_cache": contado.consultas, "ganadora": r["config"],
                         "precision": r["precision"]}}


def c1(args):
    return _eliminacion(args, "c1", catalogo_completo(),
                        "eliminación sucesiva sobre las 32 768 configs (temperatura 0.0)")


def c2(args):
    return _eliminacion(args, "c2", con_temperaturas(catalogo_completo()),
                        "variante 1: eliminación sucesiva con la temperatura (0.0, 0.3, 0.7)")


def c3(args):
    t = 3
    o, opciones, inicio = contraejemplo_coordenadas(t)
    n = len(o.datos)
    ranuras = o.ranuras
    log.info("c3 · contraejemplo de la búsqueda local (modelo de reglas, Ec. 2)")
    log.info("  ranuras A y B, opciones A1, A2, B1, B2; familias w, u1, u2")
    log.info("  S(A1) = S(B1) = {w};  S(A2) = {u1}, D(A2) = {w};  S(B2) = {u2}, D(B2) = {w}")
    log.info("  instancias: x° exige {w}; %d copias de x* exigen {u1, u2}  (n = %d)", t, n)
    tabla = {}
    for a in (0, 1):
        for b in (0, 1):
            c = {"A": a, "B": b}
            tabla[o.nombre(c)] = o.aciertos(c)
            log.info("    %s  aciertos %d", o.nombre(c), tabla[o.nombre(c)])
    optimo = max(tabla.values())

    t0 = time.perf_counter()
    cont = OraculoContado(o, 10**6, "coordenadas")
    rc = descenso_coordenadas(cont, opciones, o.datos, inicio=inicio, ranuras=ranuras)
    seg_cd = time.perf_counter() - t0
    log.info("  descenso por coordenadas desde (A1, B1):")
    for e in cont.registro:
        log.info("    evalúa %s → %d aciertos", o.nombre(e["config"]), round(e["precision"] * n))
    final_cd = o.aciertos(rc["config"])
    log.info("    termina en %s con %d acierto(s); convergió = %s tras %d iteración(es) · %.4f s",
             o.nombre(rc["config"]), final_cd, rc["convergio"], rc["iteraciones"], seg_cd)

    # Recocido sin tocar su lógica. t0 = 1/n: perder una instancia se acepta al
    # principio con probabilidad e⁻¹, la misma regla que t0 = 0.05 con n = 50 en
    # el notebook (una caída de 2,5 instancias).
    temp0, iters, reps = 1 / n, 30, 100
    log.info("  recocido simulado desde (A1, B1): t0 = 1/n = %.2f, α = 0.9, I = %d", temp0, iters)
    t0 = time.perf_counter()
    cont = OraculoContado(o, 10**6, "recocido")
    rs = recocido_simulado(cont, o.datos, inicio, opciones=opciones, t0=temp0, max_iter=iters,
                           semilla_busqueda=args.semilla, ranuras=ranuras)
    seg_sa = time.perf_counter() - t0
    log.info("    traza con semilla_busqueda = %d:", args.semilla)
    log.info("    it     T    vecino    aciertos  ¿acepta?  actual  mejor")
    for f in rs["trayectoria"]:
        vecino = o.nombre(_vecino(f, rs["trayectoria"], inicio))
        log.info("    %2d  %.3f  %s     %d       %-5s     %d      %d",
                 f["iteracion"], f["T"], vecino, round(f["p_vecino"] * n),
                 "sí" if f["aceptado"] else "no", round(f["p_actual"] * n),
                 round(f["p_mejor"] * n))
    final_sa = o.aciertos(rs["config"])
    log.info("    mejor vista: %s con %d aciertos · %d consultas · %.4f s",
             o.nombre(rs["config"]), final_sa, cont.consultas, seg_sa)

    log.info("  tasa de éxito en %d semillas de búsqueda (llega al óptimo %d):", reps, optimo)
    exitos = {}
    for temp in (0.05, 0.1, temp0):
        ok = sum(o.aciertos(recocido_simulado(o, o.datos, inicio, opciones=opciones, t0=temp,
                                              max_iter=iters, semilla_busqueda=s,
                                              ranuras=ranuras)["config"]) == optimo
                 for s in range(args.semilla, args.semilla + reps))
        exitos[f"{temp:.2f}"] = ok
        log.info("    t0 = %.2f: %3d / %d", temp, ok, reps)
    log.info("  coordenadas: 0 / %d (es determinista y siempre se queda en 1)", reps)
    return {"resultado": final_cd, "esperado": 1, "ok": final_cd == 1 and optimo == t,
            "segundos": seg_cd + seg_sa,
            "detalles": {"aciertos": tabla, "optimo": optimo, "coordenadas": final_cd,
                         "recocido": final_sa, "exitos_recocido_100": exitos}}


def _vecino(fila, trayectoria, inicio):
    """Config propuesta en la iteración `fila`: la actual anterior con una ranura cambiada."""
    actual = dict(inicio)
    for f in trayectoria:
        if f is fila:
            return {**actual, f["ranura"]: f["opcion"]}
        if f["aceptado"]:
            actual = {**actual, f["ranura"]: f["opcion"]}
    raise ValueError("fila fuera de la trayectoria")


def c4(args, Bs=(160, 320, 640, 1280, 2560), repeticiones=100):
    log.info("c4 · variante 2: UCB1 frente al reparto uniforme, %d repeticiones", repeticiones)
    log.info("  cada repetición es un mundo sintético distinto (ruido 30 %), |C| = 32 tras el "
             "diagnóstico con 20 instancias; la verdad se mide en 3 000 instancias aparte")
    t = time.perf_counter()
    filas = []
    for rep in range(repeticiones):
        o = armar_oraculo(args, ruido=0.3, semilla=args.semilla * 1000 + rep)
        referencia = generar_instancias(3000, o.familias, semilla=900_000 + rep, inicio=10**6)
        opciones, _ = diagnosticar(o, o.datos[:20], k=2)
        C = espacio_reducido(opciones)
        verdad = [o.evaluar(c, referencia).precision for c in C]
        mejor = max(verdad)
        indice = {tuple(sorted(c.items())): i for i, c in enumerate(C)}
        for B in Bs:
            for correr in (reparto_uniforme, reparto_ucb1):
                r = correr(o, C, o.datos, B)
                p = verdad[indice[tuple(sorted(r["config"].items()))]]
                filas.append({"rep": rep, "B": B, "metodo": r["metodo"],
                              "arrepentimiento": mejor - p, "acierta": p == mejor,
                              "consultas": r["consultas"]})
    seg = time.perf_counter() - t
    log.info("      B   arrep. uniforme   arrep. UCB1   acierta la mejor (unif. / UCB1)   "
             "UCB1 gana / empata / pierde")
    tabla = []
    for B in Bs:
        u = [f for f in filas if f["B"] == B and f["metodo"] == "uniforme"]
        b = [f for f in filas if f["B"] == B and f["metodo"] == "ucb1"]
        gana = sum(y["arrepentimiento"] < x["arrepentimiento"] for x, y in zip(u, b))
        pierde = sum(y["arrepentimiento"] > x["arrepentimiento"] for x, y in zip(u, b))
        fila = {"B": B,
                "uniforme": 100 * statistics.fmean(f["arrepentimiento"] for f in u),
                "ucb1": 100 * statistics.fmean(f["arrepentimiento"] for f in b),
                "acierta_uniforme": sum(f["acierta"] for f in u),
                "acierta_ucb1": sum(f["acierta"] for f in b),
                "gana": gana, "empata": len(u) - gana - pierde, "pierde": pierde}
        tabla.append(fila)
        log.info("  %5d   %8.2f pts     %8.2f pts        %3d / %3d                    "
                 "%3d / %3d / %3d", B, fila["uniforme"], fila["ucb1"], fila["acierta_uniforme"],
                 fila["acierta_ucb1"], gana, fila["empata"], pierde)
    log.info("  arrepentimiento = puntos de precisión verdadera perdidos frente a la mejor de C")
    log.info("  %.2f s", seg)
    mejor_en = sum(f["ucb1"] <= f["uniforme"] for f in tabla)
    log.info("  UCB1 pierde menos que el uniforme en %d de %d presupuestos", mejor_en, len(Bs))
    return {"resultado": f"UCB1 {mejor_en}/{len(Bs)} B",
            "esperado": "comparar", "ok": True, "segundos": seg,
            "detalles": {"repeticiones": repeticiones, "tabla": tabla}}


def c5(args):
    o = armar_oraculo(args, ruido=0.0)
    inst = o.datos[:100]
    log.info("c5 · backtracking como referencia exacta (oráculo sintético sin ruido)")
    opciones, _ = diagnosticar(o, inst[:50], k=2)
    C = espacio_reducido(opciones)
    t = time.perf_counter()
    bt_cont = OraculoContado(o, 10**9, "backtracking")
    bt = backtracking(bt_cont, opciones, inst)
    fb_cont = OraculoContado(o, 10**9, "fuerza_bruta")
    fb = fuerza_bruta(fb_cont, C, inst)
    seg = time.perf_counter() - t
    log.info("  |C| = %d, n = %d", len(C), len(inst))
    log.info("  fuerza bruta:  %.1f %%  %d nodos  %d consultas", 100 * fb["precision"],
             fb["nodos"], fb_cont.consultas)
    log.info("  backtracking:  %.1f %%  %d nodos (de %d posibles)  %d podas  %d consultas",
             100 * bt["precision"], bt["nodos"], sum(2 ** d for d in range(1, 6)),
             bt["podas"], bt_cont.consultas)
    log.info("  config del backtracking: %s · %.3f s", bt["config"], seg)
    return {"resultado": bt["precision"], "esperado": fb["precision"],
            "ok": abs(bt["precision"] - fb["precision"]) < 1e-12, "segundos": seg,
            "detalles": {"nodos": bt["nodos"], "podas": bt["podas"],
                         "consultas_bt": bt_cont.consultas, "consultas_fb": fb_cont.consultas}}


def c6(args):
    """Búsqueda local (descenso por coordenadas) sobre las 32 768 configs, con la regla 1."""
    o = armar_oraculo(args)
    inst = o.datos[:100]
    opciones = {r: list(range(N_OPCIONES)) for r in RANURAS}
    log.info("c6 · búsqueda local (descenso por coordenadas) sobre las 32 768 configs (temperatura 0.0)")
    log.info("  n = %d instancias de búsqueda, oráculo sintético semilla %d, ruido %.0f %%",
             len(inst), args.semilla, 100 * o.ruido)
    base = descenso_coordenadas(OraculoContado(o, 10**12, "sin_regla1"), opciones, inst,
                                regla1=False)
    log.info("  sin la regla 1 (entrega):  %s  p̂ = %.1f %%  · %d iteraciones",
             base["config"], 100 * base["precision"], base["iteraciones"])
    cont = OraculoContado(o, 10**12, "regla1")
    t = time.perf_counter()
    r = descenso_coordenadas(cont, opciones, inst)
    seg = time.perf_counter() - t
    log.info("  regla 1 · al terminar cada pasada se prueba un índice nuevo en cualquier ranura")
    for c in r["cambios_regla1"]:
        log.info("    acepta %s = %d → p̂ = %.1f %%", c["ranura"], c["opcion"],
                 100 * c["precision"])
    if not r["cambios_regla1"]:
        log.info("    al final de ninguna pasada sube la precisión")
    log.info("    pasadas: %d · vecinos probados por la regla 1: %d · consultas totales: %d",
             r["pasadas_regla1"], r["evaluadas_regla1"], cont.consultas)
    log.info("  elegida: %s  p̂ = %.1f %% en %d inst · %d iteraciones · %.2f s",
             r["config"], 100 * o.evaluar(r["config"], inst).precision, len(inst),
             r["iteraciones"], seg)
    # La regla 1 puede llevar a otro óptimo local (mejor o peor que el de la entrega):
    # el caso pide que converja y reporta las dos precisiones.
    return {"resultado": r["precision"], "esperado": "converge",
            "ok": r["convergio"], "segundos": seg,
            "detalles": {"config": r["config"], "sin_regla1": base["config"],
                         "cambios_regla1": r["cambios_regla1"], "consultas": cont.consultas}}


CASOS = {"c1": c1, "c2": c2, "c3": c3, "c4": c4, "c5": c5, "c6": c6}


# ---- principal -----------------------------------------------------------------

def configurar_log(salida):
    salida.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    archivo = logging.FileHandler(salida / "controles.log", mode="w", encoding="utf-8")
    archivo.setFormatter(logging.Formatter("%(asctime)s  %(message)s", "%H:%M:%S"))
    pantalla = logging.StreamHandler(sys.stdout)
    pantalla.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(archivo)
    log.addHandler(pantalla)


def main(argv=None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")  # consolas de Windows en cp1252
    p = argparse.ArgumentParser(description="Casos de control de la segunda entrega (G1).")
    p.add_argument("casos", nargs="*", metavar="caso", help="c1 c2 c3 c4 c5 c6 (por defecto, todos)")
    p.add_argument("--semilla", type=int, default=1, help="semilla del oráculo sintético")
    p.add_argument("--datos", help="JSON de instancias con el formato de datos_visibles.json")
    p.add_argument("--salida", default=str(RAIZ / "resultados" / "controles"),
                   help="carpeta para controles.log y resumen.json")
    args = p.parse_args(argv)
    casos = args.casos or list(CASOS)
    desconocidos = [c for c in casos if c not in CASOS]
    if desconocidos:
        p.error(f"casos desconocidos {desconocidos}; use {' '.join(CASOS)}")
    args.instancias = cargar_instancias(args.datos) if args.datos else None

    salida = Path(args.salida)
    configurar_log(salida)
    log.info("Casos de control · G1 Oráculo · semilla %d · datos: %s", args.semilla,
             args.datos or f"generadas ({len(FAMILIAS)} familias)")
    if args.instancias:
        b, v, fams = args.instancias
        log.info("  %d instancias de búsqueda, %d de validación, %d familias", len(b), len(v),
                 len(fams))
    resumen = []
    for nombre in casos:
        log.info("")
        r = CASOS[nombre](args)
        resumen.append({"caso": nombre, "semilla": args.semilla, "datos": args.datos, **r})

    log.info("")
    log.info("caso  esperado      obtenido      ok   segundos")
    for r in resumen:
        log.info("%-4s  %-12s  %-12s  %-3s  %7.2f", r["caso"], _corto(r["esperado"]),
                 _corto(r["resultado"]), "sí" if r["ok"] else "NO", r["segundos"])
    with open(salida / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=1, default=str)
    print(f"logs en {salida}")
    return 0 if all(r["ok"] for r in resumen) else 1


def _corto(v):
    if isinstance(v, float):
        return f"{100 * v:.1f} %"
    if isinstance(v, int):
        return f"{v:,}".replace(",", " ")
    return str(v)[:12]


if __name__ == "__main__":
    sys.exit(main())
