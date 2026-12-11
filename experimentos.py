# -*- coding: utf-8 -*-
"""
experimentos.py - Validacion experimental del proyecto.

Genera instancias sinteticas de tamano creciente, mide tiempo real y
numero de consultas, y compara contra la funcion T teorica.
Guarda las graficas en la carpeta graficas/ y las tablas en resultados/.

Uso:   python experimentos.py        (tarda alrededor de 1 minuto)
"""

import os
import csv
import math
import time
import statistics
import matplotlib
matplotlib.use("Agg")                    # para guardar imagenes sin abrir ventanas
import matplotlib.pyplot as plt

from simulador import Problema, OPCIONES_BASE
from algoritmos import (backtracking, successive_halving, costo_successive_halving,
                        busqueda_coordenadas, busqueda_coordenadas_reinicios,
                        reparto_uniforme, reparto_ucb1)

os.makedirs("graficas", exist_ok=True)
os.makedirs("resultados", exist_ok=True)
REPETICIONES = 3                         # cada tiempo se mide 3 veces y se toma la mediana


def guardar_csv(nombre, encabezado, filas):
    with open(os.path.join("resultados", nombre), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(encabezado)
        w.writerows(filas)


def medir(funcion, crear_problema, **parametros):
    """Corre la funcion varias veces; devuelve (mediana de tiempo, consultas, resultado)."""
    tiempos = []
    for _ in range(REPETICIONES):
        p = crear_problema()
        inicio = time.perf_counter()
        res = funcion(p, **parametros)
        tiempos.append(time.perf_counter() - inicio)
    return statistics.median(tiempos), res["consultas"], res


def constante_ajuste(xs, ys):
    """Minimos cuadrados de y = a*x (recta por el origen). Devuelve a."""
    return sum(x * y for x, y in zip(xs, ys)) / sum(x * x for x in xs)


# ----------------------------------------------------------------------
# EXPERIMENTO 1: Backtracking, tiempo vs n (|C| = 144 fijo)
# ----------------------------------------------------------------------
def experimento_1():
    print("\n[E1] Backtracking: tiempo y consultas vs n  (|C| = 144)")
    valores_n = [100, 200, 400, 800, 1600, 3200]
    C = 144
    filas = []
    for n in valores_n:
        t_sin, q_sin, _ = medir(backtracking, lambda: Problema(OPCIONES_BASE, n, semilla=1), usar_poda=False)
        t_con, q_con, _ = medir(backtracking, lambda: Problema(OPCIONES_BASE, n, semilla=1), usar_poda=True)
        filas.append([n, C * n, q_sin, t_sin, q_con, t_con])
        print(f"  n={n:>5}  |C|*n={C*n:>7}  sin poda: {q_sin:>7} consultas {t_sin:.4f}s"
              f"   con poda: {q_con:>7} consultas {t_con:.4f}s")
    guardar_csv("e1_backtracking_vs_n.csv",
                ["n", "C_por_n", "consultas_sin_poda", "tiempo_sin_poda_s",
                 "consultas_con_poda", "tiempo_con_poda_s"], filas)

    ns = [f[0] for f in filas]
    teorico = [f[1] for f in filas]
    a = constante_ajuste(teorico, [f[3] for f in filas])

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(ns, [f[3] for f in filas], "o-", label="Medido sin poda (peor caso)")
    ax[0].plot(ns, [f[5] for f in filas], "s-", label="Medido con poda")
    ax[0].plot(ns, [a * x for x in teorico], "--", color="gray", label=f"Teórico a·|C|·n (a={a:.2e} s)")
    ax[0].set_xlabel("n (instancias)")
    ax[0].set_ylabel("tiempo (s)")
    ax[0].set_title("Backtracking: tiempo vs n (|C| = 144)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)

    ax[1].plot(ns, [f[2] for f in filas], "o-", label="Consultas sin poda")
    ax[1].plot(ns, [f[4] for f in filas], "s-", label="Consultas con poda")
    ax[1].plot(ns, teorico, "--", color="gray", label="Cota |C|·n")
    ax[1].set_xlabel("n (instancias)")
    ax[1].set_ylabel("consultas al modelo")
    ax[1].set_title("Backtracking: consultas vs n")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graficas/e1_backtracking_vs_n.png", dpi=130)
    plt.close()
    return filas


# ----------------------------------------------------------------------
# EXPERIMENTO 2: Backtracking, consultas vs |C| (n = 150 fijo)
# ----------------------------------------------------------------------
def experimento_2():
    print("\n[E2] Backtracking: consultas y tiempo vs |C|  (n = 150)")
    espacios = [[2, 2, 2, 2, 2], [3, 3, 2, 2, 2], [4, 3, 3, 2, 2],
                [4, 4, 3, 3, 2], [4, 4, 4, 3, 3], [4, 4, 4, 4, 4], [8, 6, 5, 4, 4]]
    n = 150
    filas = []
    for ops in espacios:
        C = math.prod(ops)
        t_sin, q_sin, _ = medir(backtracking, lambda: Problema(ops, n, semilla=1), usar_poda=False)
        t_con, q_con, _ = medir(backtracking, lambda: Problema(ops, n, semilla=1), usar_poda=True)
        filas.append([C, C * n, q_sin, t_sin, q_con, t_con, round(q_con / (C * n), 3)])
        print(f"  |C|={C:>5}  |C|*n={C*n:>7}  sin poda: {q_sin:>7} {t_sin:.4f}s"
              f"   con poda: {q_con:>7} {t_con:.4f}s  ({100*q_con/(C*n):.1f}% del peor caso)")
    guardar_csv("e2_backtracking_vs_C.csv",
                ["C", "C_por_n", "consultas_sin_poda", "tiempo_sin_poda_s",
                 "consultas_con_poda", "tiempo_con_poda_s", "fraccion_del_peor_caso"], filas)

    Cs = [f[0] for f in filas]
    plt.figure(figsize=(6.5, 4.5))
    plt.plot(Cs, [f[2] for f in filas], "o-", label="Sin poda (= |C|·n)")
    plt.plot(Cs, [f[4] for f in filas], "s-", label="Con poda")
    plt.xlabel("|C| (configuraciones)")
    plt.ylabel("consultas al modelo")
    plt.title("Backtracking: consultas vs |C| (n = 150)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graficas/e2_backtracking_vs_C.png", dpi=130)
    plt.close()
    return filas


# ----------------------------------------------------------------------
# EXPERIMENTO 3: Successive Halving, consultas vs |C| (n grande, sin tope)
# ----------------------------------------------------------------------
def experimento_3():
    print("\n[E3] Successive Halving: consultas vs |C|  (n0 = 2)")
    espacios = [[2, 2, 2, 2, 2], [4, 2, 2, 2, 2], [4, 4, 2, 2, 2], [4, 4, 4, 2, 2],
                [4, 4, 4, 4, 2], [4, 4, 4, 4, 4], [8, 4, 4, 4, 4], [8, 8, 4, 4, 4]]
    n = 10000                            # n grande para que n0*2^r nunca se pase de n
    n0 = 2
    filas = []
    for ops in espacios:
        C = math.prod(ops)
        t, q, res = medir(successive_halving, lambda: Problema(ops, n, semilla=1), n0=n0)
        formula = C * n0 * math.log2(C)
        filas.append([C, res["rondas"], q, formula, t])
        print(f"  |C|={C:>5}  rondas={res['rondas']:>2}  medido={q:>7}  "
              f"|C|·n0·log2|C|={formula:>9.0f}   tiempo={t:.4f}s")
    guardar_csv("e3_halving_vs_C.csv",
                ["C", "rondas", "consultas_medidas", "formula_C_n0_log2C", "tiempo_s"], filas)

    # Caso del enunciado: |C| = 3840, n0 = 2
    C = 3840
    print(f"  Caso del enunciado |C|=3840, n0=2:")
    print(f"     |C|*n0*log2|C|          = {C*2*math.log2(C):.1f}")
    print(f"     |C|*n0*ceil(log2|C|)    = {C*2*math.ceil(math.log2(C))}")
    print(f"     algoritmo real (ceil)   = {costo_successive_halving(C, 2)}")

    Cs = [f[0] for f in filas]
    a = constante_ajuste([c * math.log2(c) for c in Cs], [f[4] for f in filas])
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(Cs, [f[2] for f in filas], "o-", label="Consultas medidas")
    ax[0].plot(Cs, [f[3] for f in filas], "x--", color="gray", label="Teórico |C|·n0·log2|C|")
    ax[0].plot(Cs, [c * 150 for c in Cs], ":", color="red", label="Exacto peor caso |C|·n (n=150)")
    ax[0].set_xlabel("|C|")
    ax[0].set_ylabel("consultas")
    ax[0].set_title("Successive Halving: consultas vs |C| (n0 = 2)")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[1].plot(Cs, [f[4] for f in filas], "o-", label="Tiempo medido")
    ax[1].plot(Cs, [a * c * math.log2(c) for c in Cs], "--", color="gray",
               label=f"Teórico a·|C|·log2|C| (a={a:.2e} s)")
    ax[1].set_xlabel("|C|")
    ax[1].set_ylabel("tiempo (s)")
    ax[1].set_title("Successive Halving: tiempo vs |C|")
    ax[1].legend()
    ax[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graficas/e3_halving_vs_C.png", dpi=130)
    plt.close()
    return filas


# ----------------------------------------------------------------------
# EXPERIMENTO 4: Busqueda por coordenadas, consultas vs n0 y optimos locales
# ----------------------------------------------------------------------
def experimento_4():
    print("\n[E4] Busqueda por coordenadas: consultas vs n0  (|C| = 144)")
    valores_n0 = [5, 10, 20, 40, 80, 150]
    suma_k = sum(OPCIONES_BASE)          # 4+3+3+2+2 = 14
    filas = []
    for n0 in valores_n0:
        qs, ts, pas = [], [], []
        for s in range(1, 21):
            p = Problema(semilla=s)
            inicio = time.perf_counter()
            res = busqueda_coordenadas(p, n0=n0, max_iter=10)
            ts.append(time.perf_counter() - inicio)
            qs.append(res["consultas"])
            pas.append(res["pasadas"])
        filas.append([n0, statistics.mean(pas), max(pas), statistics.mean(qs), max(qs),
                      suma_k * n0, statistics.mean(ts)])
        print(f"  n0={n0:>4}  pasadas promedio={statistics.mean(pas):.2f} (max {max(pas)})"
              f"  consultas promedio={statistics.mean(qs):.0f}  una pasada={suma_k*n0}")
    guardar_csv("e4_coordenadas_vs_n0.csv",
                ["n0", "pasadas_prom", "pasadas_max", "consultas_prom", "consultas_max",
                 "costo_una_pasada", "tiempo_prom_s"], filas)

    plt.figure(figsize=(6.5, 4.5))
    n0s = [f[0] for f in filas]
    plt.plot(n0s, [f[3] for f in filas], "o-", label="Consultas medidas (promedio 20 problemas)")
    plt.plot(n0s, [f[4] for f in filas], "s-", label="Consultas medidas (máximo)")
    plt.plot(n0s, [f[5] for f in filas], "--", color="gray", label="Una pasada: Σk·n0 = 14·n0")
    plt.plot(n0s, [f[5] * 10 for f in filas], ":", color="red", label="Cota I·Σk·n0 (I = 10)")
    plt.yscale("log")
    plt.xlabel("n0 (preguntas por evaluación)")
    plt.ylabel("consultas (escala log)")
    plt.title("Búsqueda por coordenadas: consultas vs n0")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graficas/e4_coordenadas_vs_n0.png", dpi=130)
    plt.close()
    return filas


# ----------------------------------------------------------------------
# EXPERIMENTO 5: Calidad de cada algoritmo (50 problemas distintos)
# ----------------------------------------------------------------------
def experimento_5():
    print("\n[E5] Calidad: cuantas veces cada algoritmo encuentra el optimo (50 problemas)")
    metodos = [
        ("Backtracking con poda", lambda p: backtracking(p, usar_poda=True)),
        ("Successive Halving n0=2", lambda p: successive_halving(p, n0=2)),
        ("Coordenadas n0=20", lambda p: busqueda_coordenadas(p, n0=20)),
        ("Coordenadas n0=20 + 5 reinicios", lambda p: busqueda_coordenadas_reinicios(p, n0=20, reinicios=5)),
        ("Coordenadas n0=150 (todas)", lambda p: busqueda_coordenadas(p, n0=150)),
    ]
    filas = []
    for nombre, f in metodos:
        exitos, brechas, consultas = 0, [], []
        for s in range(1, 51):
            p = Problema(semilla=s)
            _, mejor_p = p.mejor_real()
            res = f(p)
            prec = p.precision_real(res["config"])
            if abs(prec - mejor_p) < 1e-9:
                exitos += 1
            brechas.append(mejor_p - prec)
            consultas.append(res["consultas"])
        filas.append([nombre, statistics.mean(consultas), exitos * 2,
                      round(statistics.mean(brechas), 4), round(max(brechas), 4)])
        print(f"  {nombre:<34} consultas prom={statistics.mean(consultas):>8.0f}  "
              f"optimo en {exitos*2:>3}% de casos  brecha prom={statistics.mean(brechas):.3f}"
              f"  brecha max={max(brechas):.3f}")
    guardar_csv("e5_calidad.csv",
                ["metodo", "consultas_prom", "porcentaje_optimo", "brecha_prom", "brecha_max"], filas)
    return filas


# ----------------------------------------------------------------------
# EXPERIMENTO 6: Reparto uniforme vs adaptativo (UCB1) con el mismo B
# ----------------------------------------------------------------------
def experimento_6():
    print("\n[E6] Reparto del presupuesto: uniforme vs UCB1 vs Successive Halving (20 problemas)")
    C = 144
    multiplos = [1, 2, 4, 8, 16, 32]
    semillas = range(1, 21)
    mejores = {s: Problema(semilla=s).mejor_real()[1] for s in semillas}
    filas = []
    for m in multiplos:
        B = C * m
        perd_u, perd_a = [], []
        for s in semillas:
            p = Problema(semilla=s)
            perd_u.append(mejores[s] - p.precision_real(reparto_uniforme(p, B, semilla=s)["config"]))
            p = Problema(semilla=s)
            perd_a.append(mejores[s] - p.precision_real(reparto_ucb1(p, B, semilla=s)["config"]))
        filas.append(["uniforme", B, statistics.mean(perd_u)])
        filas.append(["ucb1", B, statistics.mean(perd_a)])
        print(f"  B={B:>5}  perdida promedio  uniforme={statistics.mean(perd_u):.3f}"
              f"   UCB1={statistics.mean(perd_a):.3f}")
    # Successive Halving con distintos n0 (su presupuesto lo fija n0)
    for n0 in [1, 2, 4, 8]:
        perd, qs = [], []
        for s in semillas:
            p = Problema(semilla=s)
            res = successive_halving(p, n0=n0, semilla=s)
            perd.append(mejores[s] - p.precision_real(res["config"]))
            qs.append(res["consultas"])
        filas.append(["halving", statistics.mean(qs), statistics.mean(perd)])
        print(f"  Successive Halving n0={n0}: B={statistics.mean(qs):.0f}  perdida={statistics.mean(perd):.3f}")
    guardar_csv("e6_reparto_presupuesto.csv", ["metodo", "B", "perdida_promedio"], filas)

    plt.figure(figsize=(7, 4.5))
    for metodo, marca, etiqueta in [("uniforme", "o-", "Reparto uniforme"),
                                    ("ucb1", "s-", "Reparto adaptativo (UCB1)"),
                                    ("halving", "^-", "Successive Halving")]:
        xs = [f[1] for f in filas if f[0] == metodo]
        ys = [f[2] for f in filas if f[0] == metodo]
        plt.plot(xs, ys, marca, label=etiqueta)
    plt.xscale("log")
    marcas = [144, 288, 576, 1152, 2304, 4608, 9216]
    plt.xticks(marcas, [str(b) for b in marcas])
    plt.minorticks_off()
    plt.xlabel("presupuesto B (consultas, escala log)")
    plt.ylabel("pérdida = Acc(óptimo) − Acc(elegida)")
    plt.title("Mismo presupuesto B: ¿quién elige mejor? (promedio 20 problemas)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("graficas/e6_reparto_presupuesto.png", dpi=130)
    plt.close()
    return filas


if __name__ == "__main__":
    inicio = time.perf_counter()
    experimento_1()
    experimento_2()
    experimento_3()
    experimento_4()
    experimento_5()
    experimento_6()
    print(f"\nListo en {time.perf_counter() - inicio:.1f} s. "
          f"Graficas en graficas/  y tablas en resultados/")
