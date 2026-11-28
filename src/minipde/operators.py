# operators.py: calcula la conductividad k en las interfaces (el punto medio entre dos nodos).

import numpy as np  # numpy: listas de números (arrays)
from minipde.mesh import comprobar_malla  # traemos la función que revisa la malla


def k_en_interfaces(k, x, tipo="armonica"):  # k es una función; x son los nodos; tipo elige la media
    comprobar_malla(x)  # primero revisamos que los nodos estén bien ordenados
    N = len(x)  # len() cuenta cuántos nodos hay
    k_nodos = np.zeros(N)  # lista donde guardaremos el valor de k en cada nodo
    for i in range(N):  # recorremos todos los nodos
        k_nodos[i] = k(x[i])  # evaluamos la conductividad en el nodo i
        if k_nodos[i] <= 0:  # la conductividad física siempre debe ser positiva
            raise ValueError("k debe ser positiva en todos los nodos")  # si no, avisamos
    k_int = np.zeros(N - 1)  # hay N-1 interfaces (una entre cada pareja de nodos)
    for i in range(N - 1):  # recorremos todas las interfaces
        k1 = k_nodos[i]  # k del nodo de la izquierda de la interfaz
        k2 = k_nodos[i + 1]  # k del nodo de la derecha de la interfaz
        if tipo == "armonica":  # opción 1: media armónica
            k_int[i] = 2 * k1 * k2 / (k1 + k2)  # fórmula de la media armónica
        elif tipo == "aritmetica":  # opción 2: media aritmética
            k_int[i] = (k1 + k2) / 2  # el promedio de toda la vida
        elif tipo == "punto_medio":  # opción 3: evaluar k justo en el punto medio
            k_int[i] = k((x[i] + x[i + 1]) / 2)  # k evaluada en la mitad entre los dos nodos
        else:  # si el nombre del tipo no es ninguno de los anteriores...
            raise ValueError("Tipo de media desconocido: " + tipo)  # ...avisamos del error
    return k_int  # devolvemos la lista con k en cada interfaz