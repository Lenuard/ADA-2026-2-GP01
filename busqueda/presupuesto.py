"""
presupuesto.py — contador de consultas con tope B.

La unidad de costo es lo que cobra la GPU: una generación por cada par
(config, instancia, semilla) que no se había pedido antes. El oráculo real
ya no regenera lo cacheado, pero su caché es compartido entre algoritmos;
para compararlos en igualdad de condiciones cada uno lleva su propio contador.

Los contadores se pueden **anidar**. La campaña completa (diagnóstico, cada
algoritmo y la validación) lleva un contador global con su propio tope, y el
de cada algoritmo envuelve al global:

    campana = OraculoContado(oraculo, B_TOTAL, "campaña", ruta="campana.json")
    cont_sh = OraculoContado(campana, B, "successive_halving")

Una consulta se cobra en los dos. Si no cabe en cualquiera de ellos se lanza
`PresupuestoAgotado` antes de generar. Con `ruta`, el global se guarda en disco
después de cada evaluación y se recupera al crearlo de nuevo, así que una
desconexión de Colab no vuelve la cuenta a cero.
"""

import hashlib
import json
import os


class PresupuestoAgotado(Exception):
    """La consulta pedida haría pasar el contador de B. No se hizo."""


def huella(config):
    """md5 de la config con `sort_keys`, igual que `oraculo._id_config`.

    Dos dicts con las mismas llaves en otro orden cuentan como la misma
    config, como en el caché del oráculo.
    """
    return hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()


class OraculoContado:
    """Envoltorio de cualquier objeto con `evaluar(config, instancias, semilla)`.

    `consultas` cuenta los pares nuevos pagados hasta ahora. Antes de consultar
    se calculan los pares nuevos y, si no caben en `B`, se lanza
    `PresupuestoAgotado` **sin** consultar: así B nunca se pasa.

    `registro` guarda cada evaluación (algoritmo, config, n, precisión) para la
    tabla del notebook; `historial` solo las precisiones, para `ayudas.curva`.

    `oraculo` puede ser otro `OraculoContado`: así se anida un contador por
    algoritmo dentro del contador global de la campaña. `ruta` hace persistente
    el contador (pares pagados y registro) en un JSON.
    """

    def __init__(self, oraculo, B, algoritmo="", ruta=None):
        self.oraculo = oraculo
        self.B = B
        self.algoritmo = algoritmo
        self.ruta = ruta
        self.pagados = set()
        self.registro = []
        self.historial = []
        if ruta and os.path.exists(ruta):
            with open(ruta, encoding="utf-8") as f:
                guardado = json.load(f)
            self.pagados = {tuple(p) for p in guardado["pagados"]}
            self.registro = guardado["registro"]
            self.historial = [e["precision"] for e in self.registro]

    # Las particiones del oráculo envuelto, para que un contador anidado
    # se use igual que el oráculo.
    @property
    def datos(self):
        return self.oraculo.datos

    @property
    def validacion(self):
        return self.oraculo.validacion

    @property
    def consultas(self):
        return len(self.pagados)

    @property
    def restantes(self):
        return self.B - self.consultas

    def costo(self, config, instancias, semilla=1):
        """Pares nuevos que costaría esta evaluación, sin hacerla."""
        h = huella(config)
        return len({(h, x["id"], semilla) for x in instancias} - self.pagados)

    def _cobrar(self, config, instancias, semilla):
        """Pares nuevos de esta evaluación; lanza si no caben en B."""
        h = huella(config)
        nuevos = {(h, x["id"], semilla) for x in instancias} - self.pagados
        if self.consultas + len(nuevos) > self.B:
            raise PresupuestoAgotado(
                f"{self.algoritmo or 'búsqueda'}: {self.consultas} usadas + "
                f"{len(nuevos)} nuevas > B={self.B}"
            )
        return nuevos

    def _anotar(self, nuevos, config, r, etapa=None):
        self.pagados |= nuevos
        self.registro.append({
            "algoritmo": etapa or self.algoritmo,
            "config": dict(config),
            "n": r.n,
            "precision": r.precision,
            "nuevas": len(nuevos),
        })
        self.historial.append(r.precision)
        self.guardar()

    def evaluar(self, config, instancias=None, semilla=1, etapa=None, **kw):
        """Como `oraculo.evaluar`, cobrando solo los pares nuevos.

        `etapa` etiqueta la evaluación en el registro de un contador global
        (si no se da, se usa el nombre del contador que la pidió).
        """
        if instancias is None:
            instancias = self.oraculo.datos
        nuevos = self._cobrar(config, instancias, semilla)
        if isinstance(self.oraculo, OraculoContado):
            r = self.oraculo.evaluar(config, instancias, semilla=semilla,
                                     etapa=etapa or self.algoritmo, **kw)
        else:
            r = self.oraculo.evaluar(config, instancias, semilla=semilla, **kw)
        self._anotar(nuevos, config, r, etapa)
        return r

    def validar(self, config, n=None, semilla=1, top=8):
        """`oraculo.validar` cobrando las instancias de validación que use."""
        conjunto = self.oraculo.validacion if n is None else self.oraculo.validacion[:n]
        nuevos = self._cobrar(config, conjunto, semilla)
        r = self.oraculo.validar(config, n=n, semilla=semilla, top=top)
        self._anotar(nuevos, config, r, "validacion")
        return r

    def guardar(self):
        """Escribe el contador en `ruta` (si tiene). Se llama solo tras cada evaluación."""
        if not self.ruta:
            return
        tmp = self.ruta + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"algoritmo": self.algoritmo, "B": self.B,
                       "pagados": sorted(self.pagados), "registro": self.registro}, f)
        os.replace(tmp, self.ruta)

    def resumen(self):
        """Consultas pagadas por etapa, en el orden en que aparecen; suman `consultas`."""
        etapas = {}
        for e in self.registro:
            etapas[e["algoritmo"]] = etapas.get(e["algoritmo"], 0) + e.get("nuevas", 0)
        return {"B": self.B, "consultas": self.consultas, "restantes": self.restantes,
                "por_etapa": etapas}
