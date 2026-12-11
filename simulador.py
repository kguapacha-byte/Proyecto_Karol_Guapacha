# -*- coding: utf-8 -*-
"""
simulador.py
Proyecto ADA 2026-2 - Busqueda del prompt optimo bajo presupuesto

Como no tenemos GPU ni un LLM real, este archivo SIMULA el modelo.
La idea es:
  - Hay 5 categorias de instrucciones (Rol, Estrategia, Formato,
    Verificacion, Recordatorio). Una configuracion es una tupla con
    la opcion elegida en cada categoria, por ejemplo (0, 2, 1, 0, 1).
  - Cada instancia (pregunta de prueba) exige cumplir entre 1 y 3
    reglas de formato. La respuesta cuenta como acierto SOLO si
    cumple todas sus reglas (evaluacion todo-o-nada).
  - Cada opcion de instruccion "ayuda" a cumplir algunas reglas
    (como los subconjuntos de Cobertura Maxima).
  - Hay una sinergia y un conflicto entre instrucciones, para que
    las categorias NO sean independientes (esto es lo que hace caer
    a la busqueda local en optimos locales).

Lo importante: cada vez que un algoritmo llama a consultar() se
cuenta UNA consulta al modelo (lo que en la vida real gasta GPU).
"""

import random
import itertools

NOMBRES_CATEGORIAS = ["Rol", "Estrategia", "Formato", "Verificacion", "Recordatorio"]

# Opciones del caso base: 4 * 3 * 3 * 2 * 2 = 144 configuraciones
OPCIONES_BASE = [4, 3, 3, 2, 2]

NUM_REGLAS = 6  # reglas de formato posibles (longitud, idioma, JSON, tono, ...)


class Problema:
    """Un problema sintetico: configuraciones C, instancias I y el 'LLM' simulado."""

    def __init__(self, opciones=OPCIONES_BASE, n=150, semilla=1):
        self.opciones = list(opciones)      # numero de opciones por categoria
        self.K = len(self.opciones)         # numero de categorias
        self.n = n                          # numero de instancias
        self.semilla = semilla
        self.consultas = 0                  # contador de consultas al modelo

        rng = random.Random(semilla)

        # 1) Instancias: cada una pide un subconjunto de reglas y tiene una dificultad
        self.instancias = []
        for i in range(n):
            cuantas = rng.randint(1, 3)
            reglas = rng.sample(range(NUM_REGLAS), cuantas)
            dificultad = rng.uniform(0.0, 0.15)
            self.instancias.append((reglas, dificultad))

        # 2) Ayuda de cada opcion a cada regla (0 = no ayuda nada)
        #    ayuda[categoria][opcion][regla]
        self.ayuda = []
        for k in self.opciones:
            cat = []
            for o in range(k):
                fila = []
                for r in range(NUM_REGLAS):
                    if rng.random() < 0.4:
                        fila.append(rng.uniform(0.2, 0.9))
                    else:
                        fila.append(0.0)
                cat.append(fila)
            self.ayuda.append(cat)

        # 3) Interacciones entre instrucciones (no independencia)
        #    sinergia: dos opciones que juntas suben mucho, pero solas estorban
        #    conflicto: dos opciones que juntas bajan la calidad
        c1, c2 = rng.sample(range(self.K), 2)
        self.sinergia = ((c1, rng.randrange(self.opciones[c1])),
                         (c2, rng.randrange(self.opciones[c2])))
        c3, c4 = rng.sample(range(self.K), 2)
        self.conflicto = ((c3, rng.randrange(self.opciones[c3])),
                          (c4, rng.randrange(self.opciones[c4])))

        self._cache_prob = {}   # solo para que la simulacion sea rapida

    # ------------------------------------------------------------------
    def tamano_C(self):
        """|C| = producto del numero de opciones de cada categoria."""
        total = 1
        for k in self.opciones:
            total *= k
        return total

    def todas_las_configuraciones(self):
        """Genera las |C| configuraciones (producto cartesiano)."""
        return itertools.product(*[range(k) for k in self.opciones])

    # ------------------------------------------------------------------
    def _probabilidades(self, config):
        """Probabilidad de cumplir cada regla con esta configuracion."""
        if config in self._cache_prob:
            return self._cache_prob[config]

        # cobertura: cuantas instrucciones ayudan a cada regla
        probs = []
        for r in range(NUM_REGLAS):
            falla = 1.0
            for cat in range(self.K):
                falla *= (1.0 - self.ayuda[cat][config[cat]][r])
            probs.append(0.30 + 0.65 * (1.0 - falla))

        # interacciones
        (a_cat, a_op), (b_cat, b_op) = self.sinergia
        tiene_a = config[a_cat] == a_op
        tiene_b = config[b_cat] == b_op
        if tiene_a and tiene_b:
            ajuste = +0.30
        elif tiene_a or tiene_b:
            ajuste = -0.12
        else:
            ajuste = 0.0
        (x_cat, x_op), (y_cat, y_op) = self.conflicto
        if config[x_cat] == x_op and config[y_cat] == y_op:
            ajuste -= 0.20

        probs = [min(1.0, max(0.0, p + ajuste)) for p in probs]
        self._cache_prob[config] = probs
        return probs

    def _azar(self, config, i, r):
        """Numero 'aleatorio' en [0,1) pero FIJO para (config, instancia, regla).
        Asi preguntar dos veces lo mismo da la misma respuesta."""
        codigo = 0
        for x in config:
            codigo = codigo * 31 + x + 1
        h = (codigo * 1000003 + i * 7919 + r * 104729 + self.semilla * 15485863)
        h = (h * 2654435761) % 4294967296
        h ^= (h >> 15)
        h = (h * 2246822519) % 4294967296
        h ^= (h >> 13)
        return h / 4294967296.0

    def _resultado(self, config, i):
        """1 si la configuracion responde bien la instancia i, 0 si no."""
        reglas, dificultad = self.instancias[i]
        probs = self._probabilidades(config)
        for r in reglas:
            if self._azar(config, i, r) >= probs[r] - dificultad:
                return 0
        return 1

    # ------------------------------------------------------------------
    def consultar(self, config, i):
        """UNA consulta al modelo (esto es lo que cuesta GPU). Se cuenta."""
        self.consultas += 1
        return self._resultado(tuple(config), i)

    def precision_real(self, config):
        """Precision verdadera sobre las n instancias. NO cuenta consultas:
        solo la usamos para calificar a los algoritmos al final."""
        config = tuple(config)
        aciertos = 0
        for i in range(self.n):
            aciertos += self._resultado(config, i)
        return aciertos / self.n

    def mejor_real(self):
        """La mejor configuracion de verdad (para comparar). No cuenta consultas."""
        mejor_c, mejor_p = None, -1.0
        for c in self.todas_las_configuraciones():
            p = self.precision_real(c)
            if p > mejor_p:
                mejor_c, mejor_p = c, p
        return mejor_c, mejor_p

    def reiniciar_contador(self):
        self.consultas = 0
