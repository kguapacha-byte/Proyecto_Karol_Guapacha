# -*- coding: utf-8 -*-
"""
demo.py - Corre cada algoritmo UNA vez sobre el caso base
(|C| = 144 configuraciones, n = 150 instancias) y muestra resultados.
Sirve para mostrarlo en vivo en la sustentacion (tarda pocos segundos).

Uso:   python demo.py
"""

import time
from simulador import Problema, NOMBRES_CATEGORIAS
from algoritmos import (backtracking, successive_halving, busqueda_coordenadas,
                        busqueda_coordenadas_reinicios, reparto_uniforme, reparto_ucb1)

SEMILLA = 1


def mostrar(nombre, problema, res, t):
    c = res["config"]
    texto = ", ".join(f"{NOMBRES_CATEGORIAS[k]}={c[k]}" for k in range(len(c)))
    print(f"{nombre:<32} consultas={res['consultas']:>6}   "
          f"precision real={problema.precision_real(c):.3f}   tiempo={t:.3f}s")
    print(f"{'':<32} c* = ({texto})")


def correr(nombre, funcion, **parametros):
    p = Problema(semilla=SEMILLA)
    inicio = time.perf_counter()
    res = funcion(p, **parametros)
    t = time.perf_counter() - inicio
    mostrar(nombre, p, res, t)
    return res


if __name__ == "__main__":
    p = Problema(semilla=SEMILLA)
    print(f"|C| = {p.tamano_C()} configuraciones,  n = {p.n} instancias")
    print(f"Peor caso del exacto: |C| * n = {p.tamano_C() * p.n} consultas")
    mejor_c, mejor_p = p.mejor_real()
    print(f"Mejor configuracion real (referencia): {mejor_c}  precision = {mejor_p:.3f}\n")

    correr("1. Backtracking SIN poda", backtracking, usar_poda=False)
    correr("1. Backtracking CON poda", backtracking, usar_poda=True)
    correr("2. Successive Halving (n0=2)", successive_halving, n0=2)
    correr("3. Coordenadas (n0=20)", busqueda_coordenadas, n0=20)
    correr("3. Coordenadas + 5 reinicios", busqueda_coordenadas_reinicios, n0=20, reinicios=5)
    B = 144 * 20
    correr(f"4. Reparto uniforme (B={B})", reparto_uniforme, B=B)
    correr(f"4. Reparto UCB1 (B={B})", reparto_ucb1, B=B)
