# Proyecto Oráculo · ADAG1 · Grupo 1

| | |
|---|---|
| Integrante | Lenuard |
| Curso | Análisis y Diseño de Algoritmos 2026-B |
| Subproyecto | ADAG1 · Proyecto Oráculo (búsqueda de configuraciones de prompt) |
| Versión | **entrega final**, rama `main`, tag `v1.0-final` (la primera entrega es el tag `v0.1-entrega1`) |
| Código | https://github.com/Lenuard/ADA-2026-2-GP01 |
| Python | 3.12 en Colab (notebooks), ≥ 3.10 en local (demo, pruebas y experimentos) |

Tiene cuatro algoritmos de búsqueda sobre el oráculo y, para la entrega final, una variante del §4.5 sobre cada uno de los tres heurísticos. Toda la búsqueda corre bajo un **presupuesto global persistente** de consultas. También incluye experimentos que comparan el costo medido con el T(n) de cada algoritmo, un oráculo sintético para correr todo en CPU, los **casos de control** de la guía de la segunda entrega (`controles.py`) y 44 pruebas. El detalle técnico está en [docs/manual_tecnico.md](docs/manual_tecnico.md).

| Notebook | Para qué | Colab |
|---|---|---|
| `notebooks/variantes.ipynb` | **Entrega final**: las tres variantes con el LLM, selección, validación y `entrega.json` | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lenuard/ADA-2026-2-GP01/blob/main/notebooks/variantes.ipynb) |
| `notebooks/busqueda.ipynb` | Primera entrega: diagnóstico por trazas, los 4 algoritmos y la validación | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lenuard/ADA-2026-2-GP01/blob/main/notebooks/busqueda.ipynb) |
| `notebooks/evaluacion.ipynb` | Carga `entrega.json` y la evalúa sobre los datos de prueba, sin editar nada | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lenuard/ADA-2026-2-GP01/blob/main/notebooks/evaluacion.ipynb) |
| `proyecto_oraculo.ipynb` | Notebook original del curso, sin cambios, como referencia | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lenuard/ADA-2026-2-GP01/blob/main/proyecto_oraculo.ipynb) |

## Casos de control (guía de la segunda entrega)

Emparejamiento declarado: cada algoritmo heurístico recibe exactamente una variante.

| Algoritmo | Variante |
|---|---|
| Eliminación sucesiva (Successive Halving, Alg. 2) | temperatura (V1) |
| Búsqueda local por coordenadas (Alg. 3) | metaheurística: recocido simulado (V3) |
| Reparto uniforme del presupuesto (Alg. 4) | UCB1 (V2) |
| Backtracking (Alg. 1) | ninguna: referencia exacta |

Un solo comando corre los cinco casos en CPU (≈ 1 min), con semilla fija:

```
python controles.py              # todos
python controles.py c1           # uno solo: c1, c2, c3, c4 o c5
```

| Caso | Comando | Qué comprueba | Esperado | Obtenido |
|---|---|---|---|---|
| c1 | `python controles.py c1` | eliminación sucesiva sobre las 32 768 configs, n0 = 1, n = 100 | 280 376 consultas | **280 376** (15 rondas, 1,5 s) |
| c2 | `python controles.py c2` | la misma con temperatura 0.0, 0.3 y 0.7: 98 304 configs | 841 428 consultas | **841 428** (16 rondas, 5 s) |
| c3 | `python controles.py c3` | búsqueda local desde (A1, B1) en el contraejemplo del modelo de reglas | se queda en 1 | coordenadas **1**; óptimo (A2, B2) = 3; recocido llega a 3 en 67 de 100 semillas |
| c4 | `python controles.py c4` | UCB1 frente al reparto uniforme, B = 160 … 2 560, 100 repeticiones | comparación | UCB1 pierde menos en los 5 presupuestos (B = 1 280: 2,7 frente a 3,4 puntos) |
| c5 | `python controles.py c5` | backtracking frente a fuerza bruta | misma precisión | igual, con 10 de 62 nodos |

- **Consultas.** En c1 y c2 son las que paga cada ronda, Σ ⌊|C|/2ʳ⌋·mín(2ʳ, 100). El log muestra además las generaciones nuevas con caché (140 288 y 420 864), porque los prefijos de una ronda ya están pagados.
- **La mitad se redondea hacia abajo.** La eliminación sucesiva se queda con ⌊|S|/2⌋ y hace ⌊log₂|C|⌋ rondas. Con techo, 98 304 configs darían 17 rondas y 841 628 consultas.
- **Evidencia.** Cada corrida deja la traza completa en `resultados/controles/controles.log` (rondas, iteraciones, tablas, tiempos) y un resumen por caso en `resultados/controles/resumen.json` (resultado, esperado, ok, segundos, semilla). Los del repo son los de `python controles.py` con semilla 1.

**Con otros datos.** `--datos` recibe un JSON con el formato de `datos_visibles.json`: una lista de instancias con `id` e `ids`, y opcionalmente `split`. Si trae `split`, se busca con las de `busqueda` y se valida con las de `validacion`. Las familias del oráculo sintético salen de los `ids`.

```
python controles.py --datos otros.json --semilla 7 --salida resultados/controles_otros
```

El contraejemplo de c3 no depende de los datos: sus cuatro configs y sus aciertos están fijos en `busqueda/reglas.py`.

## Resultado de la entrega final

| | |
|---|---|
| Config entregada | `rol 1, estrategia 4, formato 0, estilo 6, cierre 3, temperatura 0.0` ([entrega.json](entrega.json), semana 11) |
| Modelo | `qwen17b` (Qwen/Qwen3-1.7B) en Colab T4 |
| Precisión en búsqueda | **18,0 %** ± 3,8 (100 instancias) |
| Precisión en validación (`oraculo.validar`) | **20,7 %** ± 4,3 (87 instancias) |
| Método que la encontró | variante 3, recocido simulado sobre las 8 opciones de cada ranura |
| Presupuesto de la campaña | 4 706 consultas de `B_TOTAL` = 6 000, contando selección y validación |

Las candidatas, todas medidas sobre las mismas 100 instancias de búsqueda:

| Candidata | Config (rol, estr., formato, estilo, cierre, temp.) | Búsqueda |
|---|---|---|
| Primera entrega | 5, 6, 0, 6, 3, 0.0 | 17 % |
| V1 · Successive Halving + temperatura | 2, 6, 0, 6, 3, **0.7** | 17 % |
| V2 · reparto con UCB1, B = 1 600 | 5, 6, 0, 6, 3, 0.0 | 17 % |
| V3 · recocido simulado | **1, 4**, 0, 6, 3, 0.0 | **18 %** |

La regla de selección se fijó antes de correr: se entrega la de mayor precisión en búsqueda, y un empate conserva la de la primera entrega. Gana V3 por **una instancia**. En validación, la nueva y la de la primera entrega dan lo mismo, 20,7 %. La diferencia entre las cuatro está dentro del error de muestreo, así que el resultado honesto es que **no hay una mejora demostrable**: con este modelo, la precisión todo-o-nada se queda cerca del 20 %, el máximo teórico que dio la profesora para la primera entrega (20,1 %).

Lo que sí mostraron las variantes, con detalle en `notebooks/variantes.ipynb`:

- **V1.** La temperatura no se puede distinguir con 100 instancias. Las tres sobreviven parejas hasta la ronda de 96 instancias. Que gane T = 0.7 no es evidencia a su favor: elegir el máximo entre mediciones ruidosas favorece a las más ruidosas.
- **V2.** Con B = 1 600, UCB1 elige la config de la primera entrega (17 %), y el uniforme y el adaptativo una de 14 %. Coincide con el experimento E6.
- **V3.** Acepta empeoramientos al principio (de 18 % baja a 8 %) y sube por otra ruta hasta `rol 1, estrategia 4`, dos opciones que el diagnóstico por trazas había descartado. Un descenso por coordenadas no podía llegar ahí.

El registro de las 2 760 evaluaciones de la campaña está en [resultados/variantes/registro_variantes.csv](resultados/variantes/registro_variantes.csv), y el contador global en `campana_final.json`. La primera entrega sigue en `notebooks/busqueda.ipynb` y [resultados/registro_busqueda.csv](resultados/registro_busqueda.csv).

`entrega.json` va en la raíz del repo. Lo genera la sección 10 de `notebooks/variantes.ipynb` y lo lee `notebooks/evaluacion.ipynb`.

## Variantes (§4.5)

| Algoritmo base | Variante | Módulo | T(n) en consultas | Garantía |
|---|---|---|---|---|
| Alg. 2 · Successive Halving | V1 · la temperatura como decisión (3 niveles): 32 → 96 configs, muestra topada en `n_max` | `halving.py`, `espacio.con_temperaturas` | Σ ⌊\|C\|/2ʳ⌋·mín(n0·2ʳ, n_max) (Ec. 10); \|C\|·n0·log₂\|C\| si \|C\| es potencia de 2 | ninguna sobre el óptimo; R = ⌊log₂\|C\|⌋ rondas |
| Alg. 4 · reparto del presupuesto | V2 · bandidos con UCB1 (Auer et al., 2002) | `ucb.py` | exactamente B | pesar esperado O(√(\|C\|·B·ln B)) |
| Alg. 3 · descenso por coordenadas | V3 · recocido simulado (Kirkpatrick et al., 1983) | `recocido.py` | ≤ n·(1 + I) | convergencia solo asintótica (Hajek, 1988) |

El backtracking (Alg. 1) queda como algoritmo exacto de referencia.

**Presupuesto global.** `OraculoContado` se puede anidar: cada algoritmo lleva su contador con tope propio dentro del contador de la campaña. El de la campaña se guarda en un JSON en Drive y también cobra `validar`. Así responde a la retroalimentación de la primera entrega, que señaló que el diagnóstico y la validación quedaban fuera del conteo.

## Experimentos de T(n)

`python experimentos.py` corre siete experimentos sobre el oráculo sintético en unos 30 s. Deja un CSV y una gráfica por experimento en [resultados/experimentos/](resultados/experimentos/).

| | Qué mide | Resultado |
|---|---|---|
| E1 | backtracking con k = 2..8 ranuras, m = 3 | fuerza bruta = \|C\|·n exacto; peor caso adversarial = n·Σ mᵈ (Ec. 6) exacto |
| E2 | backtracking con n = 50..3 200 instancias | lineal en n, siempre bajo la cota del peor caso |
| E3 | Successive Halving con \|C\| = 2⁵..2¹² | nominal \|C\|·n0·log₂\|C\| (Ec. 7) y real \|C\|·n0·(R+1)/2 (Ec. 8) exactos |
| E4 | V1, Successive Halving con temperatura | fórmula exacta para \|C\| que no es potencia de 2: n0·Σ⌊\|C\|/2ʳ⌋·2ʳ; la simple \|C\|·n0·log₂\|C\| sobreestima entre 5 y 10 % |
| E5 | descenso por coordenadas con m = 2..8 | siempre bajo n0·(1 + I·k·(m−1)) (Ec. 9) |
| E6 | pesar de los tres repartos, 100 mundos | UCB1 pierde menos que el uniforme en los 6 presupuestos; con B = 1 280: UCB1 2,1 puntos, uniforme 3,6, adaptativo 3,8; tiempo lineal en B (R² 1,000) |
| E7 | V3: costo frente a I, y calidad con igual presupuesto | costo ≤ n·(1 + I); recocido 80,7 % frente a coordenadas 79,9 % (gana en 11 mundos, pierde en 12) |

## Estructura

```
oraculo.py, ayudas.py, datos_visibles.json   base del curso, sin modificar
busqueda/        paquete de búsqueda, Python puro (sin torch)
  espacio.py       ranuras, espacio reducido, temperaturas, validar_config / validar_entrega
  presupuesto.py   OraculoContado: anidable, persistente, corta en B
  trazas.py        diagnóstico por ranura con las trazas de fallo
  backtracking.py  Alg. 1 · backtracking con poda por cota superior, y fuerza bruta
  halving.py       Alg. 2 · Successive Halving (y V1 con n_max)
  coordenadas.py   Alg. 3 · descenso por coordenadas
  reparto.py       Alg. 4 · reparto uniforme, adaptativo y UCB1
  ucb.py           V2 · UCB1
  recocido.py      V3 · recocido simulado
  reglas.py        modelo de reglas (Ec. 2) y el contraejemplo (A1, B1) de la búsqueda local
  sintetico.py     oráculo sintético con la misma interfaz (CPU)
notebooks/       variantes.ipynb, busqueda.ipynb y evaluacion.ipynb (Colab, T4)
tests/           44 pruebas con pytest sobre el oráculo sintético
docs/            manual técnico
resultados/      corridas en Colab (registro_busqueda.csv, variantes/), experimentos/ y controles/
entrega.json     config entregada
demo.py          los 4 algoritmos y las variantes en CPU
experimentos.py  E1–E7: costo medido frente a T(n)
controles.py     casos de control de la guía (c1–c5), con logs
```

## Ejemplo pequeño en local

`oraculo.py` necesita GPU, torch y open-instruct, así que en local se usa el oráculo sintético:

```
python -m pip install -r requirements.txt
python demo.py
python -m pytest tests/ -v
python experimentos.py
python controles.py
```

Salida esperada de `python demo.py` (es determinista: semilla 3, 10 % de ruido):

```
oráculo sintético: semilla 3, ruido 10%, 100 instancias de búsqueda, 87 de validación

(a) diagnóstico con 50 instancias, k=2
    rol        conserva [5, 2]
    estrategia conserva [4, 0]
    formato    conserva [6, 3]
    estilo     conserva [1, 5]
    cierre     conserva [2, 0]
    30 opciones descartadas; ejemplo: rol 0 → descartada: precisión 50.0% < corte 84.0%; rompe startend:end_checker (+14), detectable_content:postscript (+6), first_word:first_word_answer (+2)
    espacio: 32768 → 32 configs

(b) algoritmos sobre C' con 100 instancias, B=3200 por algoritmo
    Alg. 1 backtracking         79.0%  consultas  1600  nodos 16, podas 8
    Alg. 2 successive halving   85.4%  consultas   288  (precisión en 48 inst) nominales 480 = |C|·n0·log2|C| = 480
    Alg. 3 coordenadas          81.0%  consultas   800  iteraciones 2, convergió True
    Alg. 4 reparto (precisión de la ganadora en las 100 instancias; UCB1 es la variante 2)
        B     uniforme  adaptativo   ucb1
       160     79.0%      79.0%      79.0%
       480     70.0%      79.0%      74.0%
       960     79.0%      80.0%      79.0%
      1600     79.0%      80.0%      81.0%

    Variantes
    V1 SH + temperatura (96 configs)   80.0%  consultas  1740  temperatura ganadora 0.0
    V3 recocido (8 opciones/ranura)   86.0%  consultas  1200  (en 50 inst) aceptados 0/30

(c) mejor observada (coordenadas): {'rol': 2, 'estrategia': 4, 'formato': 3, 'estilo': 1, 'cierre': 2, 'temperatura': 0.0}  búsqueda 81.0%
(d) validación: 75.9%  (87 inst)
   13  first_word:first_word_answer
    2  punctuation:no_comma
    2  change_case:english_lowercase
```

En este mundo sintético la config limpia vale 90 %. Con ruido, el diagnóstico de 50 instancias descartó la opción limpia de `rol`, y los algoritmos encontraron lo mejor **dentro** del espacio reducido (81 %). Por eso los notebooks hablan de *mejor observada* y no de óptimo. En el oráculo sintético la temperatura solo empeora, y V1 lo detecta (gana 0.0). Las pruebas comprueban varias cosas:
- las configs de salida respetan la interfaz;
- ningún algoritmo pasa de B, ni el suyo ni el global;
- el backtracking da el mismo óptimo que la fuerza bruta;
- Successive Halving gasta exactamente |C|·n0·log₂|C| consultas nominales, y 280 376 y 841 428 en los casos de control;
- el descenso por coordenadas se queda en 1 en el contraejemplo (A1, B1) y el recocido lo cruza;
- UCB1 gasta exactamente B;
- el recocido respeta n·(1 + I).

## En Colab

`notebooks/variantes.ipynb` corre solo:

1. Abrirlo con el badge y elegir *Entorno de ejecución ▸ Cambiar tipo de entorno ▸ **T4 GPU***.
2. **Ctrl+F9**. La celda 1 instala y reinicia la sesión sola. Colab puede avisar que la sesión falló; es lo esperado.
3. **Ctrl+F9** otra vez y aceptar el permiso de Google Drive. Ahí se guardan el caché del oráculo (`MyDrive/oraculo_cache.json`) y el contador de la campaña.
4. Si Colab se desconecta, repetir desde el paso 2. Lo ya generado no se vuelve a generar ni se cobra dos veces.
5. Al final se descargan `entrega.json`, `registro_variantes.csv` y `campana_final.json`. `entrega.json` se sube a la raíz del repo.

Los notebooks del repo son **las corridas reales, con sus salidas**. Al abrirlos con el badge se ven los resultados sin volver a ejecutar nada. `notebooks/busqueda.ipynb` (primera entrega) se corre con *Reiniciar sesión* después de la celda 1 y *Ejecutar celdas posteriores* desde la 2.

`notebooks/evaluacion.ipynb` no necesita pasos manuales: con **Ctrl+F9** la celda 1 instala y reinicia la sesión sola, y con un segundo **Ctrl+F9** evalúa.

---

# Enunciado del curso (README original)

Curso de Análisis y Diseño de Algoritmos. El trabajo es encontrar una buena configuración de prompt consultando un oráculo. Busquen y validen cuantas veces quieran: el caché guarda lo ya generado y las trazas de fallos vienen con cada resultado.

| Notebook | Colab |
|---|---|
| Proyecto | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Lenuard/ADA-2026-2-GP01/blob/main/proyecto_oraculo.ipynb) |

## Cómo se juega

1. Abran el notebook del curso en Colab.
2. Corran las celdas 1–3. En la 1, **reinicien el entorno** cuando lo pida.
3. Escriban su heurística **solo en la celda 4**.
4. Exporten `entrega.json` en la celda 5.

```
r = oraculo.evaluar(config, instancias, semilla)
r_val = oraculo.validar(config, n)

r.precision        # 0.55
r.trazas           # [{id, violo, salida}, ...]
```

Hay **32 768** configuraciones (`espacio()`, temperatura 0.0): un índice de 0 a 7 por ranura entre `rol`, `estrategia`, `formato`, `estilo` y `cierre`, más la temperatura. Cada ranura es un consejo de prompting; algunos combinan mal con las restricciones que mide el verificador, y las trazas dicen cuál falló. El lote de búsqueda del notebook son las 100 instancias de `busqueda`. Medir con cuántas instancias buscar es parte del problema.

**Es un problema de optimización de verdad.** Cada ranura ataca una parte distinta de la respuesta —el prefijo, el largo, la estructura, los caracteres, el sufijo— y los efectos se componen. Una configuración al azar se queda **debajo del 5%**; el techo está cerca del **24%**. Sortear no alcanza: hay **una sola opción limpia entre ocho** en cada ranura, así que acertar cuatro de cinco ranuras al azar pasa 1 vez cada 900. Para pasar de ahí hay que usar la estructura — leer las trazas, ver qué familia rompe cada opción, y buscar con eso (backtracking con poda, ascenso por coordenadas, haz, recocido). Reparar una ranura a la vez sube de a escalones; ninguna opción buena está en el mismo índice en todas las ranuras.

Las particiones vienen **curadas**. `datos_visibles.json` marca como `descartada` a la instancia que pide más texto del que cabe en `max_new_tokens`, a la que ninguna opción puede romper, y a las de una o de cuatro-cinco restricciones. Las primeras son imposibles de acertar; las segundas son puntos que nadie puede perder, y con un tercio del lote así el puntaje casi no dependía de la configuración elegida. Búsqueda y validación quedan con la misma dificultad (2.5 restricciones por instancia), para que validar mida generalización y no un lote más duro.

## Modelos

`cargar_modelo` acepta un alias o un id de Hugging Face:

| Alias | Checkpoint | Notas |
|---|---|---|
| `qwen17b` | `Qwen/Qwen3-1.7B` | el de por defecto; el más rápido |
| `qwen17b4bit` | `unsloth/Qwen3-1.7B-unsloth-bnb-4bit` | el mismo 1.7B en 4-bit |
| `ministral3b` | `mistralai/Ministral-3-3B-Instruct-2512-BF16` | 3.8B en fp16 (~7.7 GB), T4 |
| `llama3b` | `unsloth/Llama-3.2-3B-Instruct` | 3.2B en fp16 (~6.4 GB), T4 |
| `qwen8b` | `unsloth/Qwen3-8B-unsloth-bnb-4bit` | 4-bit, T4 |
| `mistral7b` | `unsloth/mistral-7b-instruct-v0.3-bnb-4bit` | 4-bit, T4 |

```
modelo = cargar_modelo("qwen8b")
```

Los 7-8B son lentos en T4: tengan paciencia con las primeras corridas.

## Búsqueda y validación

`datos_visibles.json` tiene 450 instancias, de las que se usan **100 de búsqueda y 87 de validación** (el resto va marcado `descartada`, ver `dividir`). Son el mismo split que usan [GEPA](https://arxiv.org/abs/2507.19457) y NPO [1] sobre IF-RLVR Train, de donde salen estos datos. No son las filas exactas de los papers —no publican los índices—, sí la fuente, los tamaños y la disyunción.

```
datos = cargar_datos()
busqueda, validacion = dividir(datos)
oraculo = Oraculo(modelo, busqueda, validacion)
```

Las dos particiones salen del mismo pool y comparten distribución: validar mide si la config aguanta **instancias** nuevas, no restricciones de un tipo nuevo. Ese otro salto se mide al calificar, con familias que no están en este archivo.

Busquen solo sobre `busqueda`. `oraculo.validar` mide la config elegida con una muestra fija de `n` instancias (las 300 tardan) e imprime qué restricciones se cayeron más.

```
r_val = oraculo.validar(mejor[1], n=30)
```

### Ojo con el todo-o-nada

Una instancia trae **hasta 5 restricciones** (2.3 en promedio) y se puntúa todo-o-nada: basta que falle una para que valga 0. En las instancias más duras el modelo acierta poco, así que **con pocas instancias muchas configuraciones van a marcar `0.0` y parecer iguales**. Si su búsqueda no logra distinguir nada, suban el número de instancias antes de cambiar de heurística — decidir cuántas medir es parte del problema.

## Archivos

| Archivo | Qué es |
|---|---|
| `proyecto_oraculo.ipynb` | El notebook del curso |
| `oraculo.py` | La caja negra. Se consulta, no se abre |
| `ayudas.py` | Cargar modelo, datos, dividir, ver un prompt, curva, entrega |
| `datos_visibles.json` | 450 instancias: 100 de búsqueda, 87 de validación, 263 descartadas |

## Entrega

Un `entrega.json` con grupo, configuración y semana:

```json
{
 "grupo": "G07",
 "config": {"rol": 2, "estrategia": 7, "formato": 4, "estilo": 1, "cierre": 6, "temperatura": 0.0},
 "semana": 3
}
```

## Referencias

[1] Yuan Chang y Xiaoqi Chen, *Naive Prompt Optimization: Rethinking the Need for Complex Prompt Search*, arXiv:2608.27266, 2026. https://arxiv.org/abs/2608.27266
