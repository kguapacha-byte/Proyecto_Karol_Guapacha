# -*- coding: utf-8 -*-
"""
algoritmos.py
Los 4 algoritmos del proyecto + la variante UCB1.

Todos reciben un objeto Problema (ver simulador.py) y devuelven un
diccionario con:
  - "config":    la configuracion ganadora c*
  - "consultas": cuantas consultas al modelo se gastaron
"""

import math
import random


# ======================================================================
# ALGORITMO 1: Backtracking con poda por cota superior (EXACTO)
# ======================================================================
def backtracking(problema, usar_poda=True):
    """
    Arbol de decision:
      - niveles 1..5: se elige una opcion de cada categoria
      - niveles 6..5+n: se 'revela' el resultado de cada instancia
    En cada nodo la cota superior optimista es:
        cota = aciertos_hasta_ahora + instancias_que_faltan
    (suponemos que todo lo que falta sale bien). Si la cota no supera
    a la mejor solucion encontrada, se corta la rama.
    Peor caso (sin poda): |C| * n consultas.
    """
    n = problema.n
    mejor = {"config": None, "aciertos": -1}
    podas = {"cantidad": 0}

    def evaluar_completa(config):
        aciertos = 0
        for i in range(n):
            if usar_poda:
                cota = aciertos + (n - i)
                if cota <= mejor["aciertos"]:
                    podas["cantidad"] += 1
                    return              # esta configuracion ya no puede ganar
            aciertos += problema.consultar(config, i)
        if aciertos > mejor["aciertos"]:
            mejor["aciertos"] = aciertos
            mejor["config"] = tuple(config)

    def explorar(parcial):
        # cota en un nodo interno de categorias: como maximo n aciertos
        if usar_poda and mejor["aciertos"] == n:
            podas["cantidad"] += 1
            return                      # ya hay una perfecta, nada la supera
        nivel = len(parcial)
        if nivel == problema.K:         # ya se eligieron las 5 categorias
            evaluar_completa(parcial)
            return
        for opcion in range(problema.opciones[nivel]):
            parcial.append(opcion)
            explorar(parcial)
            parcial.pop()               # deshacer (backtrack)

    explorar([])
    return {"config": mejor["config"],
            "aciertos": mejor["aciertos"],
            "consultas": problema.consultas,
            "podas": podas["cantidad"]}


# ======================================================================
# ALGORITMO 2: Divide y Venceras por rondas (Successive Halving)
# ======================================================================
def successive_halving(problema, n0=2, semilla=0):
    """
    Ronda r: cada candidato sobreviviente se evalua en n_r = n0 * 2^r
    instancias (al azar). Se queda la mejor mitad. Se repite hasta que
    queda 1 candidato. Si n_r supera n, se usan las n instancias.
    """
    rng = random.Random(semilla)
    candidatos = list(problema.todas_las_configuraciones())
    r = 0
    historial = []                      # (ronda, candidatos, preguntas por candidato)
    while len(candidatos) > 1:
        n_r = min(n0 * (2 ** r), problema.n)
        muestra = rng.sample(range(problema.n), n_r)
        puntajes = []
        for c in candidatos:
            aciertos = 0
            for i in muestra:
                aciertos += problema.consultar(c, i)
            puntajes.append((aciertos, c))
        historial.append((r, len(candidatos), n_r))
        # ordenar de mayor a menor puntaje y quedarse con la mitad (redondeo hacia arriba)
        puntajes.sort(key=lambda x: x[0], reverse=True)
        mitad = math.ceil(len(candidatos) / 2)
        candidatos = [c for (_, c) in puntajes[:mitad]]
        r += 1
    return {"config": candidatos[0],
            "consultas": problema.consultas,
            "rondas": r,
            "historial": historial}


def costo_successive_halving(tamano_C, n0, n=None):
    """Cuenta exacta de consultas del algoritmo (sin ejecutarlo)."""
    total, cand, r = 0, tamano_C, 0
    while cand > 1:
        n_r = n0 * 2 ** r
        if n is not None:
            n_r = min(n_r, n)
        total += cand * n_r
        cand = math.ceil(cand / 2)
        r += 1
    return total


# ======================================================================
# ALGORITMO 3: Busqueda local por descenso de coordenadas
# ======================================================================
def busqueda_coordenadas(problema, n0=10, max_iter=10, inicio=None, semilla=0):
    """
    Se fijan 4 categorias y se prueban todas las opciones de la quinta
    sobre una muestra fija de n0 instancias; se deja la mejor y se pasa
    a la siguiente categoria. Una 'pasada' recorre las 5 categorias.
    Para cuando una pasada completa no cambia nada (convergencia) o se
    llega a max_iter pasadas.
    Costo de una pasada: (k1 + k2 + ... + k5) * n0 consultas.
    """
    rng = random.Random(semilla)
    muestra = rng.sample(range(problema.n), min(n0, problema.n))
    if inicio is None:
        actual = [0] * problema.K
    else:
        actual = list(inicio)

    def puntaje(config):
        return sum(problema.consultar(config, i) for i in muestra)

    pasadas = 0
    for it in range(max_iter):
        pasadas += 1
        hubo_cambio = False
        for cat in range(problema.K):
            mejor_op = actual[cat]
            mejor_val = puntaje(actual)          # la opcion actual
            for op in range(problema.opciones[cat]):
                if op == actual[cat]:
                    continue
                prueba = list(actual)
                prueba[cat] = op
                val = puntaje(prueba)
                if val > mejor_val:              # solo cambia si mejora de verdad
                    mejor_op, mejor_val = op, val
            if mejor_op != actual[cat]:
                actual[cat] = mejor_op
                hubo_cambio = True
        if not hubo_cambio:
            break
    return {"config": tuple(actual),
            "consultas": problema.consultas,
            "pasadas": pasadas}


def busqueda_coordenadas_reinicios(problema, n0=10, reinicios=5, semilla=0):
    """Igual que la anterior pero arrancando desde varios puntos al azar
    (ayuda a escapar de optimos locales). Se queda con la mejor."""
    rng = random.Random(semilla)
    muestra = rng.sample(range(problema.n), min(n0, problema.n))
    mejor_c, mejor_val = None, -1
    for k in range(reinicios):
        inicio = [rng.randrange(op) for op in problema.opciones]
        res = busqueda_coordenadas(problema, n0, inicio=inicio, semilla=semilla)
        # puntaje del final (con la misma muestra que uso la busqueda)
        val = sum(problema._resultado(res["config"], i) for i in muestra)
        if val > mejor_val:
            mejor_c, mejor_val = res["config"], val
    return {"config": mejor_c, "consultas": problema.consultas}


# ======================================================================
# ALGORITMO 4: Reparto del presupuesto B
# ======================================================================
def reparto_uniforme(problema, B, semilla=0):
    """Cada configuracion recibe m = B // |C| preguntas (las mismas para todas)."""
    rng = random.Random(semilla)
    configs = list(problema.todas_las_configuraciones())
    m = B // len(configs)
    if m == 0:
        return {"config": rng.choice(configs), "consultas": 0, "m": 0}
    muestra = rng.sample(range(problema.n), min(m, problema.n))
    mejor_c, mejor_val = None, -1
    for c in configs:
        val = sum(problema.consultar(c, i) for i in muestra)
        if val > mejor_val:
            mejor_c, mejor_val = c, val
    return {"config": mejor_c, "consultas": problema.consultas, "m": m}


def reparto_ucb1(problema, B, semilla=0):
    """
    Variante elegida: Bandido Multi-Brazo con UCB1 (reparto adaptativo).
    Cada configuracion es un 'brazo'. Primero se consulta 1 vez cada una;
    despues, en cada paso t se consulta la configuracion con mayor
        UCB = promedio + sqrt( 2 * ln(t) / veces_consultada )
    Al gastar el presupuesto se elige la configuracion MAS consultada.
    """
    rng = random.Random(semilla)
    configs = list(problema.todas_las_configuraciones())
    C = len(configs)
    veces = [0] * C
    suma = [0] * C
    t = 0

    # paso 1: consultar cada brazo una vez (si alcanza el presupuesto)
    for j in range(min(C, B)):
        suma[j] += problema.consultar(configs[j], rng.randrange(problema.n))
        veces[j] += 1
        t += 1

    # paso 2: reparto adaptativo
    while t < B:
        t += 1
        mejor_j, mejor_ucb = 0, -1.0
        log_t = math.log(t)
        for j in range(C):
            if veces[j] == 0:
                ucb = float("inf")
            else:
                ucb = suma[j] / veces[j] + math.sqrt(2 * log_t / veces[j])
            if ucb > mejor_ucb:
                mejor_j, mejor_ucb = j, ucb
        suma[mejor_j] += problema.consultar(configs[mejor_j], rng.randrange(problema.n))
        veces[mejor_j] += 1

    ganador = max(range(C), key=lambda j: veces[j])
    return {"config": configs[ganador], "consultas": problema.consultas, "veces": veces}
