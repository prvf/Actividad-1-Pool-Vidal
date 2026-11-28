# linear_solvers.py: resuelve el sistema A·u = b.
# La matriz A es tridiagonal y la guardamos como tres listas:
#   inf  = diagonal de abajo, diag = diagonal central, sup = diagonal de arriba.

import numpy as np  # numpy: listas de números y álgebra lineal
from scipy.sparse import csc_matrix  # scipy: matriz "dispersa" (solo guarda los números útiles)
from scipy.sparse.linalg import spsolve  # scipy: resolvedor de sistemas con matrices dispersas


def comprobar_tamanos(inf, diag, sup, b):  # revisa que las listas tengan tamaños coherentes
    N = len(diag)  # número de incógnitas = longitud de la diagonal central
    if N < 2:  # con menos de 2 incógnitas no tiene sentido el sistema
        raise ValueError("El sistema necesita al menos 2 incógnitas")  # avisamos
    if len(inf) != N - 1 or len(sup) != N - 1:  # las diagonales laterales miden N-1
        raise ValueError("Las diagonales inf y sup deben tener N-1 elementos")  # avisamos
    if len(b) != N:  # el vector b debe medir N
        raise ValueError("El vector b debe tener N elementos") 
    return N  # devolvemos N para poder usarlo después


def thomas(inf, diag, sup, b):  # solver propio (algoritmo de Thomas)
    N = comprobar_tamanos(inf, diag, sup, b)  # revisamos tamaños y guardamos N
    c = np.zeros(N - 1)  # lista auxiliar para el paso hacia delante
    d = np.zeros(N)  # otra lista auxiliar (lado derecho modificado)
    c[0] = sup[0] / diag[0]  # primer valor auxiliar
    d[0] = b[0] / diag[0]  # primer valor del lado derecho modificado
    for i in range(1, N):  # PASO 1 (hacia delante): eliminamos la diagonal de abajo
        denominador = diag[i] - inf[i - 1] * c[i - 1]  # número por el que hay que dividir
        if i < N - 1:  # la última fila no tiene diagonal de arriba
            c[i] = sup[i] / denominador  # calculamos el valor auxiliar c[i]
        d[i] = (b[i] - inf[i - 1] * d[i - 1]) / denominador  # calculamos d[i]
    u = np.zeros(N)  # lista donde guardaremos la solución
    u[N - 1] = d[N - 1]  # la última incógnita sale directamente
    for i in range(N - 2, -1, -1):  # PASO 2 (hacia atrás): i = N-2, N-3, ..., 0
        u[i] = d[i] - c[i] * u[i + 1]  # cada incógnita depende de la siguiente
    return u  # devolvemos la solución


def matriz_completa(inf, diag, sup):  # construye la matriz A entera con todos sus ceros
    N = len(diag)  # tamaño de la matriz
    A = np.zeros((N, N))  # matriz N x N llena de ceros
    for i in range(N):  # recorremos la diagonal central
        A[i, i] = diag[i]  # colocamos el valor de la diagonal central
    for i in range(N - 1):  # recorremos las diagonales laterales
        A[i, i + 1] = sup[i]  # colocamos el valor de la diagonal de arriba
        A[i + 1, i] = inf[i]  # colocamos el valor de la diagonal de abajo
    return A  # devolvemos la matriz completa


def resolver_numpy(inf, diag, sup, b):  # solver de referencia 1: NumPy
    A = matriz_completa(inf, diag, sup)  # construimos la matriz entera
    return np.linalg.solve(A, b)  # NumPy resuelve A·u = b y devolvemos el resultado


def resolver_scipy(inf, diag, sup, b):  # solver de referencia 2: SciPy
    A = csc_matrix(matriz_completa(inf, diag, sup))  # matriz dispersa (ahorra memoria)
    return spsolve(A, b)  # SciPy resuelve A·u = b y devolvemos el resultado


def residuo(inf, diag, sup, u, b):  # calcula r = A·u - b fila por fila
    N = comprobar_tamanos(inf, diag, sup, b)  # revisamos tamaños y guardamos N
    r = np.zeros(N)  # lista para guardar el residuo de cada fila
    for i in range(N):  # recorremos todas las filas
        r[i] = diag[i] * u[i]  # aporte de la diagonal central
        if i > 0:  # si no es la primera fila, existe vecino a la izquierda
            r[i] = r[i] + inf[i - 1] * u[i - 1]  # sumamos el aporte del vecino izquierdo
        if i < N - 1:  # si no es la última fila, existe vecino a la derecha
            r[i] = r[i] + sup[i] * u[i + 1]  # sumamos el aporte del vecino derecho
        r[i] = r[i] - b[i]  # restamos el lado derecho: si u es correcta, debe quedar casi 0
    return r  # devolvemos la lista de residuos