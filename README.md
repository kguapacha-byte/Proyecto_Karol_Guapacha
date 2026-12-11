# Proyecto ADA 2026-2 – Búsqueda del prompt óptimo bajo presupuesto

## Archivos
- `simulador.py`: simula el modelo de lenguaje (instancias sintéticas) y cuenta cada consulta.
- `algoritmos.py`: backtracking con poda, Successive Halving, búsqueda por coordenadas, reparto uniforme y UCB1.
- `demo.py`: corre cada algoritmo una vez en el caso base (|C| = 144, n = 150).
- `experimentos.py`: validación experimental; genera `graficas/` y `resultados/`.

## Cómo correrlo
```
pip install matplotlib
python demo.py          # menos de 1 segundo
python experimentos.py  # unos 25 segundos
```

En Google Colab: sube los 4 archivos .py y ejecuta `!python demo.py` y `!python experimentos.py`.

## Parámetros útiles
- `OPCIONES_BASE` en `simulador.py`: opciones por categoría (por defecto [4, 3, 3, 2, 2] = 144).
  Variante con temperatura: [4, 3, 3, 2, 2, 3] = 432.
- `SEMILLA` en `demo.py`: cambia el problema generado.
