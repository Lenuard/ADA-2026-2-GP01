# Manual técnico · Proyecto Oráculo (ADAG1, Grupo 1)

Lenuard · Análisis y Diseño de Algoritmos 2026-B · entrega final (`v1.0-final`); la primera entrega es `v0.1-entrega1`

Este manual explica cómo está construida la solución base y cómo reproducir su ejecución. Las secciones 1 a 6 siguen la guía de la primera entrega (§6) y están actualizadas a la entrega final. La sección 7 describe las variantes, el presupuesto global y los experimentos de T(n). La sección 8 presenta los resultados de la corrida final en Colab.

---

## 1. Entorno

| | Local (demo y pruebas) | Colab (notebooks) |
|---|---|---|
| Lenguaje | Python ≥ 3.10 (probado con 3.14.4) | Python 3.12 (el de Colab) |
| Sistema | Windows, Linux o macOS; solo CPU | Google Colab con GPU **T4** |
| Dependencias | `pytest` y `matplotlib` (`requirements.txt`) | `bitsandbytes>=0.46.1`, `transformers`, `accelerate`, `nltk`, `spacy` + `en_core_web_sm`, `emoji`, `langdetect`, `immutabledict`; `torch`, `pandas` y `matplotlib` ya vienen en Colab |
| Datos externos | ninguno | `allenai/open-instruct` clonado en `/content/open-instruct` (verificadores IFEvalG) y datos de nltk |
| Modelo | — | `qwen17b` → `Qwen/Qwen3-1.7B`, desde Hugging Face, sin login |

La celda 1 de cada notebook instala todo eso y clona este repo en `/content/ADA-2026-2-GP01`.

`oraculo.py` importa `torch` y open-instruct al cargarse, así que **no se puede importar en local**. `ayudas.py` tampoco, porque importa `oraculo`. Por eso el paquete `busqueda/` es Python puro y no los importa: trabaja con cualquier objeto que tenga el método `evaluar`.

## 2. Arquitectura

```
ADA-2026-2-GP01/
├── oraculo.py            caja negra del curso (no se modifica)
├── ayudas.py             cargar_modelo, cargar_datos, dividir, curva, entrega (no se modifica)
├── datos_visibles.json   450 instancias: 100 búsqueda, 87 validación, 263 descartadas
├── proyecto_oraculo.ipynb  notebook original del curso, como referencia
├── busqueda/             solución base (Python puro)
│   ├── espacio.py        RANURAS, config_vacia, espacio_reducido, vecinos, ordenar,
│   │                     validar_config, validar_entrega
│   │                     con_temperaturas
│   ├── presupuesto.py    OraculoContado (contador con tope B, anidable y persistente),
│   │                     PresupuestoAgotado
│   ├── trazas.py         diagnosticar: efecto aislado de cada opción, k mejores por ranura
│   ├── backtracking.py   Alg. 1 y fuerza_bruta
│   ├── halving.py        Alg. 2 (y V1 con n_max)
│   ├── coordenadas.py    Alg. 3
│   ├── reparto.py        Alg. 4: uniforme, adaptativo y UCB1
│   ├── ucb.py            V2 · UCB1
│   ├── recocido.py       V3 · recocido simulado
│   ├── sintetico.py      OraculoSintetico y generar_instancias
│   └── reglas.py         OraculoReglas (Ec. 2) y contraejemplo_coordenadas (caso c3)
├── notebooks/
│   ├── variantes.ipynb   entrega final: variantes con el LLM → entrega.json
│   ├── busqueda.ipynb    primera entrega: proceso de búsqueda documentado
│   └── evaluacion.ipynb  evalúa entrega.json sobre los datos de prueba
├── tests/                test_busqueda.py (1.ª entrega), test_variantes.py (final)
├── resultados/           registro_busqueda.csv, variantes/, experimentos/, controles/
├── demo.py               los 4 algoritmos y las variantes sobre el sintético, en CPU
├── experimentos.py       E1–E7: costo medido frente a T(n)
├── controles.py          casos de control c1–c5 de la guía, con log y resumen
├── entrega.json          config entregada (la genera variantes.ipynb)
└── docs/manual_tecnico.md
```

**Interfaz común (duck typing).** Todo el paquete usa un único método:

```
oraculo.evaluar(config, instancias, semilla) → objeto con .precision, .trazas, .n
```

Lo cumplen `oraculo.Oraculo` (el LLM real), `busqueda.sintetico.OraculoSintetico` (CPU), `busqueda.reglas.OraculoReglas` (el modelo de reglas, para el contraejemplo) y `busqueda.presupuesto.OraculoContado` (el envoltorio que cuenta consultas). Por eso el mismo código de los algoritmos corre en las pruebas, en la demo y en Colab.

## 3. Funcionamiento

### 3.1 Problema y unidad de costo

Una **config** es un dict `{rol, estrategia, formato, estilo, cierre, temperatura}`, con un índice de 0 a 7 por ranura. El espacio completo tiene |C| = 8⁵ = 32 768 configs con temperatura 0.0. La precisión de una config es la fracción de instancias en las que el modelo cumple **todas** las restricciones (todo-o-nada).

La unidad de costo es la **consulta**: un par (config, instancia, semilla) que el LLM tiene que generar. `OraculoContado` cuenta solo los pares nuevos, porque los repetidos salen del caché del oráculo.

### 3.2 Flujo del notebook de búsqueda

1. **Diagnóstico por trazas** (`trazas.diagnosticar`). Mide la config vacía y cada una de las 40 opciones **sola**. Para cada opción calcula la precisión, el delta frente a la base y las familias `violo` que aparecen de más. Conserva las `k` mejores por ranura y deja registrado el motivo de cada descarte. Costo: (1 + 5·8)·n_diag consultas. Resultado: un espacio reducido C' con k⁵ configs (32 con k = 2).
2. **Búsqueda en C'** con los cuatro algoritmos. Cada uno tiene su propio `OraculoContado(oraculo, B)`.
3. **Selección.** La ganadora de cada algoritmo se vuelve a medir sobre las mismas 100 instancias y se queda la de mayor precisión: la *mejor observada*.
4. **Validación.** `oraculo.validar(mejor, n=87)` mide sobre la partición de validación.
5. **Entrega.** `ayudas.entrega("G01", mejor, 8)` escribe `entrega.json`.

### 3.3 Algoritmos

| Alg. | Archivo | Idea | Parada | T(n) |
|---|---|---|---|---|
| 1 · Backtracking con poda | `backtracking.py` | DFS que fija una ranura por nivel. La cota de un nodo es la precisión de la config parcial (las ranuras sin fijar quedan vacías). Poda si cota ≤ mejor. Los hijos se visitan de mayor a menor cota. | árbol agotado o B | O(\|C\|·n) en el peor caso, porque hay Σ_{d=1..5} k^d = O(k⁵) nodos, cada uno con n consultas |
| 2 · Successive Halving | `halving.py` | R = ⌊log₂\|C\|⌋ rondas con n_r = n0·2^r instancias (prefijos anidados); pasa la mejor mitad, ⌊\|S_r\|/2⌋. | queda 1 config | nominal \|C\|·n0·log₂\|C\| (exacto si \|C\| es potencia de 2); el real es menor por el caché |
| 3 · Descenso por coordenadas | `coordenadas.py` | Desde la mejor opción de cada ranura, prueba las opciones de una ranura con las demás fijas y cambia solo si mejora estrictamente. | una iteración sin cambios o `max_iter` | O(I·k_max·n0) |
| 4 · Reparto de presupuesto | `reparto.py` | Uniforme: m = ⌊B/\|C\|⌋ instancias por config. Adaptativo: Successive Halving con el mayor n0 que cabe en B. Se compara la calidad de la ganadora con el mismo B. | fin de cada método | B consultas como máximo |

**Exactitud de la cota del backtracking.** En el oráculo sintético sin ruido, agregar una ranura solo puede romper más familias, así que la cota es exacta y el backtracking devuelve el óptimo de C'. La prueba `test_backtracking_igual_a_fuerza_bruta` lo verifica. Con el LLM la cota es **heurística**: una ranura puede arreglar fallos de otra (la opción de `cierre` que repite las restricciones), y la poda puede cortar ramas buenas.

**Óptimos locales del descenso por coordenadas.** Si dos ranuras solo mejoran cambiando juntas, ningún paso de una sola coordenada lo ve. La demo lo muestra: con ruido, el backtracking y el descenso por coordenadas terminan en configs distintas.

### 3.4 Estructuras de datos

- **Instancia**: dict con `id`, `prompt`, `ids` (familias de restricción), `kwargs` (argumentos de cada verificador), `restriccion` y `split`. Es el formato de `datos_visibles.json`. El sintético usa el mismo, sin `restriccion`.
- **Resultado**: `precision` (float), `trazas` (lista de `{id, violo, salida}`, solo de los fallos) y `n`.
- **Opciones conservadas**: dict ranura → lista de índices, del mejor al peor.
- **Contador**: `OraculoContado.pagados` es un set de `(md5 de la config, id, semilla)`. `registro` es una lista de `{algoritmo, config, n, precision, nuevas}` (`nuevas` son los pares que esa evaluación pagó por primera vez) y `historial` una lista de precisiones (para `ayudas.curva`). Con `ruta`, `pagados` y `registro` se guardan en un JSON después de cada evaluación (escritura atómica: archivo temporal y `os.replace`).
- **Oráculo sintético**: `rompe[ranura][opcion]` es el set de familias que esa opción rompe. Hay una opción limpia por ranura (set vacío), en índices distintos por ranura.

### 3.5 Condiciones de parada y presupuesto

Los tres algoritmos de búsqueda capturan `PresupuestoAgotado`, devuelven la mejor config vista hasta ese momento y marcan `agotado = True`. `OraculoContado` lanza la excepción **antes** de consultar, así que ningún algoritmo gasta más de B (lo verifica `test_ningun_algoritmo_pasa_de_B`). En la entrega final los contadores se anidan (§7.1): una evaluación se cobra en el contador del algoritmo y en el global, y la corta el primero que se quede sin presupuesto.

## 4. Uso

### 4.1 Local

```
python -m pip install -r requirements.txt
python demo.py              # los 4 algoritmos y las variantes sobre el oráculo sintético
python -m pytest tests/ -v  # pruebas
python experimentos.py      # E1–E7, unos 30 s; o: python experimentos.py e3 e6
```

La salida esperada de `demo.py` está en el README. Cómo leerla:

- **(a)**: las opciones conservadas por ranura y el motivo de un descarte (precisión frente al corte y familias que rompe).
- **(b)**: la precisión de la ganadora de cada algoritmo y las consultas que gastó. En Successive Halving, las nominales coinciden con la fórmula. La tabla del Alg. 4 compara qué tan buena es la ganadora de cada reparto con el mismo B; la columna `ucb1` es la variante 2. Debajo van las variantes 1 y 3.
- **(c)**: la mejor observada.
- **(d)**: su validación, con las familias que más fallan.

Uso programático:

```python
from busqueda import diagnosticar, espacio_reducido, OraculoContado, backtracking
from busqueda.sintetico import OraculoSintetico

o = OraculoSintetico(semilla=0)
opciones, tabla = diagnosticar(o, o.datos[:50], k=2)
r = backtracking(OraculoContado(o, B=3200), opciones, o.datos)
print(r["config"], r["precision"])
```

### 4.2 Colab

**Entrega final (`notebooks/variantes.ipynb`).** Corre sin intervención: elegir T4, **Ctrl+F9** (la celda 1 instala y reinicia sola), **Ctrl+F9** otra vez y aceptar el permiso de Drive. Tarda unas 2–2,5 h. Si Colab se desconecta, se repite desde el segundo Ctrl+F9: el caché del oráculo y el contador de la campaña (`MyDrive/oraculo_campana_final.json`) están en Drive, así que nada se genera ni se cobra dos veces. Al final descarga `entrega.json`, `registro_variantes.csv` y `campana_final.json`, y los deja también en `MyDrive/oraculo_final/`.

**Primera entrega (`notebooks/busqueda.ipynb`):**

1. Abrir `notebooks/busqueda.ipynb` desde el badge del README y elegir *Entorno de ejecución ▸ T4 GPU*.
2. Correr la celda 1 (instalación) y luego *Entorno de ejecución ▸ Reiniciar sesión*, porque `transformers` queda a medias si no se reinicia. Después, con el cursor en la celda 2, *Entorno de ejecución ▸ Ejecutar celdas posteriores* (Ctrl+F10). Hay que aceptar el permiso de Google Drive, y desde ahí todo corre sin intervención.
   - Si Colab se desconecta (inactividad, límite de la sesión gratuita), se repite el paso 2. El caché del oráculo está en `MyDrive/oraculo_cache.json`, así que lo ya generado no se vuelve a pagar.
   - El notebook del repo guarda las salidas de la corrida real: se puede revisar sin ejecutarlo.
3. Los parámetros (`K`, `N_DIAG`, `N0`, `B`, `MAX_ITER`) están en la sección 3 del notebook, con su justificación. En el peor caso, la unión de consultas al LLM es de unas 2 050 (diagnóstico) + 3 200 (C' completo con 100 instancias) + 87 (validación).
4. La sección (e) descarga `entrega.json` y `registro_busqueda.csv`. `entrega.json` va a la raíz del repo y el registro a `resultados/`.
5. `notebooks/evaluacion.ipynb` no necesita pasos manuales ni Drive: con **Ctrl+F9** la celda 1 instala y reinicia la sesión sola (Colab puede avisar que la sesión falló; es lo esperado), y con un segundo **Ctrl+F9** evalúa. No hay que editar nada. Lee `entrega.json` del repo y los datos de `/content/datos_prueba.json`; si no están, los pide con `files.upload()`. Imprime la precisión en prueba.

**Formato de `entrega.json`**:

```json
{"grupo": "G01", "config": {"rol": 0, "estrategia": 0, "formato": 0, "estilo": 0, "cierre": 0, "temperatura": 0.0}, "semana": 8}
```

Los índices van de 0 a 7 y la temperatura es uno de 0.0, 0.3 o 0.7. `busqueda.validar_entrega` lo comprueba.

## 5. Validación y límites

### 5.1 Pruebas disponibles

`tests/test_busqueda.py` (primera entrega):

| Prueba | Qué verifica |
|---|---|
| `test_configs_de_los_algoritmos_son_validas` | Las salidas de los 4 algoritmos traen exactamente las 6 llaves, con índices en rango y temperatura 0.0. |
| `test_validar_config_rechaza_configs_mal_formadas` | Rechaza llaves faltantes o sobrantes, índices fuera de rango, tipos incorrectos y temperaturas inválidas. |
| `test_ningun_algoritmo_pasa_de_B` | Con B = 50, 250 y 700, ningún contador pasa de B. |
| `test_presupuesto_agotado_no_consulta` | La excepción salta antes de generar, y lo ya pagado no se vuelve a cobrar. |
| `test_backtracking_igual_a_fuerza_bruta` | Con 4 semillas, en \|C'\| = 32, el backtracking da el mismo óptimo que la fuerza bruta. |
| `test_backtracking_encuentra_la_limpia_tras_el_diagnostico` | Diagnóstico + backtracking recuperan la config limpia del sintético sin ruido. |
| `test_successive_halving_consume_la_formula` | Con \|C\| = 32 y n0 = 2, las consultas nominales son exactamente \|C\|·n0·log₂\|C\| = 320, y las reales son ≤. |
| `test_coordenadas_termina_dentro_de_max_iter` | El descenso por coordenadas respeta `max_iter`. |
| `test_formato_de_entrega_es_valido` / `test_entrega_json_del_repo` | El formato de `ayudas.entrega` es válido. `entrega.json` del repo se valida si existe; si no, la prueba se omite. |

`tests/test_variantes.py` (entrega final):

| Prueba | Qué verifica |
|---|---|
| `test_contador_anidado_cobra_en_los_dos` | Una evaluación se cobra en el contador del algoritmo y en el global, y lo ya pagado no se cobra otra vez. |
| `test_tope_global_corta_antes_de_generar` | Si el global se queda sin presupuesto, corta aunque el del algoritmo tenga saldo. |
| `test_validar_se_cobra` | `validar` también cuenta en el presupuesto. |
| `test_contador_persiste_en_disco` | Un contador nuevo con la misma `ruta` recupera lo pagado y el registro. |
| `test_con_temperaturas_triplica_el_espacio` | 32 configs → 96. |
| `test_halving_con_tope_acepta_96_configs` | Con `n_max`, Successive Halving corre 6 rondas sobre 96 configs (96, 48, 24, 12, 6, 3) sin pasarse de las instancias. |
| `test_temperatura_sintetica_solo_empeora` | En el sintético la temperatura solo agrega fallos, y V1 elige 0.0. |
| `test_ucb1_no_pasa_de_B` / `test_ucb1_reparte_exactamente_B` | UCB1 gasta exactamente B. |
| `test_ucb1_encuentra_la_limpia` | Sin ruido, UCB1 recomienda la config limpia. |
| `test_ucb1_pide_al_menos_una_tirada_por_brazo` | Si B < \|C\|·paso, UCB1 lanza `ValueError`. |
| `test_recocido_respeta_su_cota_de_costo` | Consultas ≤ n·(1 + I). |
| `test_recocido_es_reproducible_y_no_empeora_la_mejor` | Con la misma semilla da la misma trayectoria, y la mejor vista nunca baja. |
| `test_recocido_no_pasa_de_B` | El recocido se detiene en B y devuelve la mejor vista. |
| `test_fuerza_bruta_cuesta_C_por_n` | La fuerza bruta gasta exactamente \|C\|·n. |
| `test_backtracking_igual_a_fuerza_bruta_con_k_ranuras` | Con k = 2, 3, 6 y 7 ranuras, el backtracking da el mismo óptimo que la fuerza bruta. |
| `test_control_eliminacion_sucesiva_32768` | Caso c1: sobre las 32 768 configs, con n0 = 1 y n = 100, 15 rondas y 280 376 consultas. |
| `test_control_eliminacion_con_temperatura_98304` | Caso c2: sobre las 98 304 configs con temperatura, 16 rondas y 841 428 consultas. |
| `test_contraejemplo_coordenadas_se_queda_en_1` | Caso c3: los aciertos de las cuatro configs son 1, 0, 0 y 3, y el descenso desde (A1, B1) se queda en 1. |
| `test_recocido_cruza_el_valle_del_contraejemplo` | Con t0 = 1/n y semilla 1, el recocido llega a (A2, B2) pasando por un vecino peor. |
| `test_modelo_de_reglas_ecuacion_2` | `OraculoReglas` aplica la Ec. 2: cumple S(c), no toca D(c), y la base S0 cuenta. |

Resultado actual: las 44 pruebas pasan, incluida la validación de `entrega.json`.

### 5.2 Supuestos

- Fuera de la variante 1, la temperatura queda fija en 0.0, con decodificación greedy. Así cada consulta es determinista y el caché la reusa. En V1, con temperatura > 0, cada consulta usa una semilla fija: es reproducible, pero mide una sola muestra.
- La cota del backtracking supone que agregar ranuras no mejora la precisión. Es exacto en el sintético y heurístico en el LLM.
- El diagnóstico supone que el efecto aislado de una opción predice su efecto en combinación. No ve interacciones, y por eso se conservan k = 2 opciones por ranura y no 1.
- Las particiones de búsqueda y validación tienen la misma distribución (`ayudas.dividir`).

### 5.3 Errores y limitaciones conocidos

- **La config entregada es la mejor observada, no un óptimo garantizado.** Hay tres fuentes de error:
  - el diagnóstico: en la demo descarta la opción limpia de `rol` por ruido y deja la búsqueda en 81 % cuando el óptimo es 90 %; en la corrida real, con 50 instancias, muchas opciones se descartaron por diferencias de 2–4 puntos, dentro del ruido;
  - la cota heurística: en la corrida real podó una rama que contenía una config mejor (ver §6);
  - el error de muestreo: con 100 instancias todo-o-nada, el error estándar de la precisión es de unos ±4 puntos.
- Si los datos privados traen familias de restricción que no están en IFEvalG, `Oraculo` lanza `KeyError` ("ningún registro conoce …"). Para esos casos el oráculo acepta registros extra (`registros=`), pero el notebook de evaluación no los carga porque no conoce esas familias.
- En Colab, si la sesión no se reinicia después de instalar, `cargar_modelo` puede fallar con un error opaco. En `evaluacion.ipynb` la celda 1 reinicia sola matando el proceso; si una versión futura de Colab no reinicia así, hay que usar *Entorno de ejecución ▸ Reiniciar sesión* a mano.
- Colab gratis corta las sesiones por inactividad y tiene un tope de horas y de cuota de GPU. El caché en Drive hace que reanudar no repita generaciones, pero no evita el corte. Si la VRAM se queda corta, el oráculo reintenta de a un prompt (más lento).
- Cada contador de algoritmo cuenta sus propias consultas. El costo real en la GPU es la unión, que es la que cuenta el contador global. Es menor que la suma porque el caché es compartido.

### 5.4 Componentes no desarrollados

Lo que la primera entrega dejó pendiente quedó hecho en la final: mediciones de costo y tiempo contra T(n) (§7.3), una variante del §4.5 por cada algoritmo heurístico (§7.2), búsqueda sobre la temperatura (V1) y segunda pasada sobre las opciones descartadas (V3). Queda fuera:

- **Algoritmo genético**, la cuarta variante del §4.5. No se implementó porque ya hay una variante por algoritmo.
- **Mediciones con el LLM para varios n.** Los experimentos de T(n) usan el oráculo sintético, porque con el LLM cada consulta cuesta ≈ 2 s de GPU. La corrida real sí reporta sus consultas por etapa (§8).
- **Más semillas con el LLM.** Cada variante se corrió una vez. Con una semilla no se puede separar una diferencia de 1–3 puntos del ruido.

### 5.5 Diferencias entre documentos

El enunciado (docx), la guía y el repo base no coinciden en algunos datos. Esta solución sigue al **repo y al oráculo**, porque la calificación corre `entrega.json` sobre ese oráculo, y trata \|C\| y n como parámetros generales.

| Tema | Enunciado (docx) | Guía | Repo / oráculo (lo que se usa) |
|---|---|---|---|
| Reducción NP-dura | desde Cobertura Máxima | desde 3-SAT | — |
| Categorías | rol, estrategia, formato, verificación, recordatorio | rol, estrategia, formato, estilo, cierre + temperatura | igual que la guía; `cierre` funde verificación y recordatorio |
| \|C\| | 3 840 (en otro lugar 144; 432 con temperatura) | — | 8⁵ = 32 768 (×3 con temperaturas) |
| n de búsqueda | 150 | — | 100 de búsqueda + 87 de validación |
| k_max | 4 | — | 8 opciones por ranura |

## 6. Resultados de la corrida en Colab

Corrida de `notebooks/busqueda.ipynb` con `qwen17b` en T4 y los parámetros de la sección 3 del notebook (K = 2, N_DIAG = 50, N0 = 3, B = 3 200, semilla 1). Las salidas completas están en el notebook; el registro de evaluaciones está en `resultados/registro_busqueda.csv`.

**Diagnóstico.** La config vacía acierta el 12 % (50 instancias). Se conservaron rol {2, 5}, estrategia {6, 3}, formato {0, 2}, estilo {0, 6} y cierre {3, 6}, con lo que \|C'\| = 32. Las opciones claramente dañinas fueron las que agregan estructura o texto obligatorio: formato 4, 5 y 7 y cierre 4, 5 y 7, con 4–8 % frente al 12 % de la base.

| Algoritmo | Config (rol, estrategia, formato, estilo, cierre) | Precisión (100 inst) | Consultas propias |
|---|---|---|---|
| Backtracking | 2, 6, 0, 6, 3 | 15 % | 1 000 (10 nodos, 5 podas) |
| Successive Halving | 2, 6, 0, 6, 3 | 15 % | 288 reales; 480 nominales = \|C\|·n0·log₂\|C\| |
| Descenso por coordenadas | **5, 6, 0, 6, 3** | **17 %** | 900 (2 iteraciones, convergió) |

- **La cota del backtracking no es válida con el LLM.** El backtracking podó la rama `rol` 5 porque `{rol: 5}` sola daba 14 %, menos que su mejor hoja (15 %). Pero la config completa `5, 6, 0, 6, 3` da 17 %: agregar ranuras subió la precisión, cosa que el oráculo sintético no permite.
- **Successive Halving** coincidió con la fórmula de costo nominal y gastó realmente 288 consultas gracias a los prefijos anidados.
- **Reparto (Alg. 4).** Con B = 160, el reparto uniforme (5 instancias por config) empató todas las configs en 0 %. Con B = 480 sobreestimó a su ganadora (20 % en 15 instancias frente a 14 % en 100). El adaptativo obtuvo una ganadora igual o mejor (12–15 %) con 576 consultas como máximo.

**Selección y validación.** La config entregada es `5, 6, 0, 6, 3` con temperatura 0.0. Tiene 17,0 % ± 3,8 en búsqueda y 20,7 % ± 4,3 con `oraculo.validar` sobre las 87 instancias de validación. La diferencia está dentro del error de muestreo, así que no hay señal de sobreajuste. Las familias que más fallan (`last_word:last_word_sent`, `punctuation:punctuation_dot`, las de copia literal) también fallan con la config vacía, y apuntan a límites del modelo de 1,7B más que a la configuración.

## 7. Entrega final: variantes, presupuesto global y experimentos

### 7.1 Presupuesto global persistente

La retroalimentación de la primera entrega señaló que el diagnóstico y la validación quedaban fuera del conteo de consultas. En la entrega final, `OraculoContado` envuelve a cualquier objeto con `evaluar`, **incluido otro `OraculoContado`**:

```python
campana = OraculoContado(oraculo, 6000, "campaña", ruta=".../oraculo_campana_final.json")
cont_v1 = OraculoContado(campana, 2500, "v1_halving_temperatura")
```

- `_cobrar` calcula los pares nuevos para cada nivel y lanza `PresupuestoAgotado` **antes** de consultar si cualquiera de los dos se pasa.
- `evaluar(..., etapa=)` propaga la etiqueta hacia el global, así el registro de la campaña sabe qué etapa pagó cada consulta.
- `validar` también se cobra (etapa `validacion`).
- `resumen()` devuelve `{B, consultas, restantes, por_etapa}`.

### 7.2 Variantes (§4.5)

| Base | Variante | Función | Idea | T(n) en consultas | Garantía |
|---|---|---|---|---|---|
| Alg. 2 | V1 · temperatura como decisión | `successive_halving(..., n_max=)` sobre `con_temperaturas(C')` | El espacio pasa de 32 a 32 × 3 = 96 configs. R = ⌊log₂ 96⌋ = 6 rondas; como n0·2^R supera las 100 instancias, n_r = min(n0·2^r, n_max). | nominal Σ_r ⌊\|C\|/2^r⌋·min(n0·2^r, n_max) (Ec. 10); con caché, el prefijo ya pagado no se cobra (1 740 reales frente a 3 180 nominales) | ninguna sobre el óptimo: con el tope, las últimas rondas descartan sobre las mismas instancias |
| Alg. 4 | V2 · bandidos UCB1 (Auer et al., 2002) | `ucb1`, `reparto_ucb1` | Cada config es un brazo. Primero una tirada por brazo; luego tira el de mayor p̂ + √(2 ln N / n_c). Una tirada = `paso` instancias nuevas del prefijo de esa config. Recomienda la más tirada. | exactamente B (requiere B ≥ \|C\|·paso) | pesar esperado O(Σ ln B / Δ_c), es decir O(√(\|C\|·B·ln B)) en el peor caso |
| Alg. 3 | V3 · recocido simulado (Kirkpatrick et al., 1983) | `recocido_simulado` | Mismo vecindario que el descenso (cambiar una ranura), pero con un vecino al azar. Acepta Δ ≥ 0 siempre y Δ < 0 con probabilidad exp(Δ/T_t), con T_t = t0·α^t. Recorre las 8 opciones por ranura. Devuelve la mejor vista. | ≤ n·(1 + I) | convergencia al óptimo global solo con enfriamiento logarítmico y tiempo no acotado (Hajek, 1988); con α geométrico e I fijo es una heurística |

### 7.3 Experimentos de T(n) (`experimentos.py`)

Corren sobre el oráculo sintético (CPU, unos 30 s). Cada uno escribe `resultados/experimentos/eN_*.csv` y una gráfica `.png` con el costo medido como puntos y la fórmula teórica como curva gris.

| | Barrido | Resultado |
|---|---|---|
| E1 | backtracking, k = 2..8 ranuras con m = 3 | Fuerza bruta = \|C\|·n exacto. Con un oráculo adversarial en el que las parciales dan 1.0 y las completas 0.5 (no se poda nada), el costo es exactamente n·Σ_{d=1..k} m^d (Ec. 6). |
| E2 | backtracking, n = 50..3 200 con \|C\| = 32 | Lineal en n y bajo la cota 62·n. A veces cuesta más que la fuerza bruta (115 200 frente a 102 400 con n = 3 200), porque paga los nodos internos. |
| E3 | Successive Halving, \|C\| = 2⁵..2¹², n0 = 2 | Nominal \|C\|·n0·log₂\|C\| (Ec. 7) y real con caché \|C\|·n0·(R+1)/2 (Ec. 8), los dos exactos. |
| E4 | V1, \|C\| base 32..1 024, con y sin 3 temperaturas | Para \|C\| que no es potencia de 2, la fórmula exacta es n0·Σ⌊\|C\|/2^r⌋·2^r; la simple \|C\|·n0·log₂\|C\| sobreestima entre 5 y 10 %. |
| E5 | descenso por coordenadas, m = 2..8 | Siempre bajo n0·(1 + I·k·(m−1)) (Ec. 9). |
| E6 | uniforme, adaptativo y UCB1; B = 64..2 560; **100 mundos** con 30 % de ruido | UCB1 pierde menos que el uniforme en los seis presupuestos. Pesar medio con B = 1 280: UCB1 2,1 puntos, uniforme 3,6, adaptativo 3,8; con B = 2 560: 1,8, 2,2 y 3,8. El adaptativo solo le gana a UCB1 con B = 640 (5,0 frente a 5,7). Tiempo lineal en B (R² 1,000 para UCB1 y 0,992 para el uniforme). |
| E7 | V3: costo frente a I = 10..320; calidad con igual presupuesto frente al descenso con 8 opciones, 30 mundos | Costo ≤ n·(1 + I), y se aplana cuando el caché cubre los vecinos. Calidad media 80,7 % frente a 79,9 %: gana en 11 mundos, pierde en 12 y empata en 7. |

El tiempo de pared crece igual que las consultas (R² ≥ 0,98 en los casos que siguen la fórmula), porque cada consulta al sintético cuesta lo mismo. Con el LLM, el tiempo es ≈ 2 s por consulta nueva.

## 8. Resultados de la corrida final en Colab

Corrida de `notebooks/variantes.ipynb` con `qwen17b` en T4 y semilla 1. La primera sesión se cortó a mitad de la variante 1. Se retomó con el mismo caché y el mismo contador en Drive: la segunda sesión arrancó con 3 050 consultas ya registradas y generó 1 507 nuevas. Las salidas completas están en el notebook. Los archivos están en `resultados/variantes/`: el registro de las 2 760 evaluaciones (`registro_variantes.csv`), el contador final (`campana_final.json`) y las gráficas de V2 y V3.

| Etapa | Consultas |
|---|---|
| V1 · Successive Halving + temperatura | 1 740 |
| V2 · uniforme / adaptativo / UCB1 / medición de referencia | 1 048 / 48 / 124 / 172 |
| V3 · recocido simulado | 1 350 |
| Selección | 50 |
| Validación (elegida y entregada) | 174 |
| **Total de la campaña** | **4 706 de B_TOTAL = 6 000** |

El global solo cobra los pares nuevos. Por eso, dentro de V2, el adaptativo y UCB1 cuestan poco: corren después del uniforme con el mismo B y reusan casi todo lo que él ya pagó.

| Candidata | Config (rol, estr., formato, estilo, cierre, temp.) | Búsqueda (100 inst) |
|---|---|---|
| Primera entrega | 5, 6, 0, 6, 3, 0.0 | 17 % |
| V1 | 2, 6, 0, 6, 3, 0.7 | 17 % |
| V2 (UCB1, B = 1 600) | 5, 6, 0, 6, 3, 0.0 | 17 % |
| V3 | **1, 4, 0, 6, 3, 0.0** | **18 %** |

- **V1.** Las tres temperaturas sobreviven parejas hasta la ronda de 96 instancias. El notebook corrió con la versión anterior de `halving.py`, que redondeaba la mitad hacia arriba: hizo 7 rondas y reportó 3 380 consultas nominales. Con el redondeo hacia abajo de la versión final (el que exige la guía para el caso c2), la misma corrida tiene 6 rondas y 3 180 nominales. Lo demás no cambia: la ronda 6 medía a las 2 finalistas sobre las mismas 100 instancias ya pagadas (costo real 0) y la ganadora era la primera de la ronda 5, así que el costo real (1 740) y la config ganadora son los mismos. Gana T = 0.7 empatada con la primera entrega. Con T > 0 cada medición trae el ruido del muestreo, y elegir el máximo entre candidatas ruidosas favorece a las de mayor varianza. No hay evidencia de que la temperatura ayude.
- **V2.** Con B = 1 600, UCB1 elige la config de la primera entrega (17 %), y el uniforme y el adaptativo `2, 3, 0, 0, 3` (14 %). Con B chico los tres empatan. Coincide con E6.
- **V3.** En 30 iteraciones acepta 8 vecinos, 3 de ellos peores (de 18 % baja a 8 %), y sube por otra ruta hasta `rol 1, estrategia 4`, con 20 % en 50 instancias. Esas dos opciones las había descartado el diagnóstico de la primera entrega. Costó 1 450 consultas propias, bajo la cota 50·31 = 1 550.

**Selección y validación.** La regla fijada antes de correr elige V3 por una instancia (18 % contra 17 %). En validación, la elegida y la de la primera entrega dan **20,7 %** las dos (18 de 87). La config entregada cambia a `1, 4, 0, 6, 3` con temperatura 0.0, pero la diferencia con la anterior está dentro del error de muestreo (≈ ±4 puntos). No es una mejora demostrada. La prueba privada de la primera entrega dio 16,3 % frente a un máximo teórico de 20,1 %. Todo indica que, con este modelo de 1,7B y este catálogo, la precisión todo-o-nada tiene un techo cercano al 20 %, y que lo que limita son las familias que el modelo no cumple con ninguna configuración (`last_word`, `punctuation_dot`, copia literal).

## 9. Casos de control de la guía (`controles.py`)

La guía de la segunda entrega pide casos de control con resultado, tiempo y traza, y un comando para cada uno. `controles.py` los corre en CPU con semilla fija:

```
python controles.py                      # c1 … c5 (≈ 1 min)
python controles.py c2 c3                # algunos
python controles.py --semilla 7 --datos otros.json --salida resultados/controles_otros
```

| Caso | Pieza | Comprueba | Resultado (semilla 1) |
|---|---|---|---|
| c1 | eliminación sucesiva (Alg. 2) | 32 768 configs, n0 = 1, n = 100 → 280 376 consultas | 280 376; 15 rondas; 140 288 generaciones con caché; 1,5 s |
| c2 | V1 sobre la eliminación sucesiva | 98 304 configs → 841 428 consultas | 841 428; 16 rondas; 420 864 con caché; 5 s |
| c3 | V3 sobre la búsqueda local | contraejemplo (A1, B1) | coordenadas se queda en 1; óptimo 3; recocido llega a 3 en 67/100 semillas con t0 = 1/n |
| c4 | V2 sobre el reparto uniforme | B = 160 … 2 560, 100 repeticiones | UCB1 pierde menos en los 5 B (de 11,9 a 2,5 puntos el uniforme; de 10,7 a 1,8 UCB1) |
| c5 | backtracking (referencia) | igual a la fuerza bruta | misma precisión con 10 de 62 nodos |

**Formatos de salida.**

- `controles.log` (texto, UTF-8). Una línea por evento con la hora; por caso, los parámetros, la traza (rondas con configs, n_r, mejor p̂ y consultas acumuladas; o iteraciones del descenso y del recocido), los totales frente a lo esperado y el tiempo. Al final, la tabla esperado / obtenido / ok / segundos.
- `resumen.json`. Lista con un objeto por caso: `caso`, `semilla`, `datos`, `resultado`, `esperado`, `ok`, `segundos` y `detalles` (rondas, generaciones con caché, ganadora; tabla de aciertos y tasa de éxito; tabla de arrepentimiento por B).
- El código de salida es 0 si todos los casos dan `ok`, y 1 si alguno no.

**Datos externos (`--datos`).** JSON con el formato de `datos_visibles.json`: lista de instancias con `id` e `ids`, opcionalmente `split`; también se acepta `{"busqueda": [...], "validacion": [...]}`. El oráculo sintético toma sus familias de los `ids`. c1 y c2 usan las primeras 100 de búsqueda; si hay menos, el esperado se recalcula con Σ ⌊|C|/2^r⌋·mín(2^r, n) y el log lo dice. c3 no depende de los datos.

**Redondeo de la mitad.** `halving.py` se queda con ⌊|S_r|/2⌋ sobrevivientes y hace R = ⌊log₂|C|⌋ rondas, así que en la ronda r quedan ⌊|C|/2^r⌋. Es lo que da las 841 428 consultas de la guía para 98 304 configs; con ⌈·⌉ serían 17 rondas y 841 628. Para |C| potencia de 2 (32 y 32 768) los dos redondeos coinciden, así que la primera entrega no cambia.

### 9.1 Modelo de reglas y contraejemplo (`busqueda/reglas.py`)

`OraculoReglas` implementa la Ecuación 2 con conjuntos explícitos: S(o) (familias que la opción hace cumplir), D(o) (familias que rompe) y S0 (las que el modelo cumple solo). Una instancia acierta si R(x) ⊆ S(c) y R(x) ∩ D(c) = ∅. Tiene la interfaz de los otros oráculos, así que `descenso_coordenadas` y `recocido_simulado` corren sobre él con `ranuras=["A", "B"]`.

`contraejemplo_coordenadas(t)` arma el caso c3. Hay dos ranuras, A y B, cada una con dos opciones:

- S(A1) = S(B1) = {w}.
- S(A2) = {u1} y D(A2) = {w}.
- S(B2) = {u2} y D(B2) = {w}.

Hay una instancia x° que exige {w} y t copias de x* que exigen {u1, u2}.

| | B1 | B2 |
|---|---|---|
| **A1** | 1 | 0 |
| **A2** | 0 | t |

Desde (A1, B1) cualquier cambio de una ranura baja a 0, así que el descenso para en 1. El óptimo (A2, B2) exige cambiar las dos ranuras a la vez, y la razón local/global es 1/t. El recocido usa su lógica sin cambios, con t0 = 1/n: perder una instancia se acepta al principio con probabilidad e⁻¹, la misma regla que t0 = 0,05 con n = 50 en el notebook. Con t = 3 e I = 30 llega al óptimo en 67 de 100 semillas; con t0 = 0,05, en 1; con 0,10, en 13. La tasa sale de 100 semillas seguidas, no de una semilla elegida.

