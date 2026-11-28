# mesh.py: crea la malla, es decir, los puntos (nodos) donde se calculará la temperatura.

import numpy as np  # numpy: herramienta para trabajar con listas de números (arrays)


def crear_malla(L, N):  # define una función; recibe la longitud L y el número de nodos N
    if L <= 0:  # si la longitud no es positiva
        raise ValueError("La longitud L debe ser positiva")  # detiene el programa con un aviso
    if N < 3:  # si hay menos de 3 nodos
        raise ValueError("Hacen falta al menos 3 nodos")  # tampoco tiene sentido, avisamos
    h = L / (N - 1)  # distancia entre dos nodos seguidos (con N nodos hay N-1 trocitos)
    x = np.zeros(N)  # lista de N ceros donde iremos guardando las posiciones
    for i in range(N):  # repetimos para i = 0, 1, 2, ..., N-1
        x[i] = i * h  # el nodo i está a "i" trocitos de distancia del origen
    return x, h  # devolvemos las posiciones x y el paso h


def comprobar_malla(x):  # función que revisa que una lista de posiciones sea una malla válida
    if len(x) < 3:  # si la lista tiene menos de 3 puntos
        raise ValueError("La malla necesita al menos 3 nodos")
    for i in range(len(x) - 1):  # recorremos cada pareja de nodos vecinos
        if x[i + 1] <= x[i]:  # si el siguiente nodo no está más a la derecha que el anterior
            raise ValueError("Los nodos deben estar ordenados de menor a mayor") 
    return True  # si no hubo ningún problema, devuelve True