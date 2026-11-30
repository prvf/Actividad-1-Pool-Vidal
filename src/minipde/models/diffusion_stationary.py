# diffusion_stationary.py: el modelo físico  -(k u')' = q  en (0, L).
#   Izquierda: u(0) = u0 (Dirichlet).  Derecha: -k(L) u'(L) = h_robin (u(L) - u_inf) (Robin).
# "problema" es un diccionario con las claves: "L", "k" (función), "q" (función),
#   "u0", "h_robin", "u_inf".

import numpy as np  # numpy: listas de números
from minipde.mesh import crear_malla  # función que crea los nodos
from minipde.boundary_conditions import comprobar_fronteras  # función que revisa los datos de frontera
from minipde.operators import k_en_interfaces  # función que calcula k entre nodos
from minipde.linear_solvers import thomas, resolver_numpy, resolver_scipy  # los tres solvers


def comprobar_problema(problema):  # revisa que el diccionario del problema esté completo y sea válido
    for clave in ("L", "k", "q", "u0", "h_robin", "u_inf"):  # claves obligatorias
        if clave not in problema:  # si falta alguna
            raise ValueError("Falta el dato: " + clave) 
    if problema["L"] <= 0:  # la longitud debe ser positiva
        raise ValueError("L debe ser positiva")  # avisamos si no lo es
    if not callable(problema["k"]) or not callable(problema["q"]):  # k y q deben ser funciones
        raise ValueError("k y q deben ser funciones de x")  # avisamos si no lo son
    comprobar_fronteras(problema["u0"], problema["h_robin"], problema["u_inf"])  # revisamos fronteras


def montar_sistema(problema, N, tipo_k="armonica"):  # construye las diagonales y el vector b
    comprobar_problema(problema)  # revisamos que los datos del problema sean válidos
    x, h = crear_malla(problema["L"], N)  # creamos los nodos x y el paso h
    k_int = k_en_interfaces(problema["k"], x, tipo_k)  # k_int[i] es la k entre el nodo i y el i+1
    q_nodos = np.zeros(N)  # lista para guardar la fuente q en cada nodo
    for i in range(N):  # recorremos todos los nodos
        q_nodos[i] = problema["q"](x[i])  # evaluamos la fuente en el nodo i
    inf = np.zeros(N - 1)  # diagonal de abajo (empieza en ceros)
    diag = np.zeros(N)  # diagonal central (empieza en ceros)
    sup = np.zeros(N - 1)  # diagonal de arriba (empieza en ceros)
    b = np.zeros(N)  # lado derecho del sistema (empieza en ceros)
    diag[0] = 1.0  # FILA 0 (Dirichlet): la ecuación es simplemente u0 = valor
    b[0] = problema["u0"]  # y el valor fijado es u0
    for i in range(1, N - 1):  # FILAS INTERIORES: "sale - entra = generado"
        k_izq = k_int[i - 1]  # k entre el nodo i-1 y el nodo i
        k_der = k_int[i]  # k entre el nodo i y el nodo i+1
        inf[i - 1] = -k_izq / h  # coeficiente del vecino izquierdo
        diag[i] = (k_izq + k_der) / h  # coeficiente del propio nodo
        sup[i] = -k_der / h  # coeficiente del vecino derecho
        b[i] = q_nodos[i] * h  # fuente generada en el trocito completo (ancho h)
    k_izq = k_int[N - 2]  # ÚLTIMA FILA (Robin): k entre los dos últimos nodos
    inf[N - 2] = -k_izq / h  # coeficiente del vecino izquierdo
    diag[N - 1] = k_izq / h + problema["h_robin"]  # coeficiente del nodo + salida de calor al aire
    b[N - 1] = q_nodos[N - 1] * h / 2 + problema["h_robin"] * problema["u_inf"]  # medio trocito + aire
    return inf, diag, sup, b, x, h  # devolvemos todo lo necesario


def resolver(problema, N, tipo_k="armonica", metodo="thomas"):  # monta y resuelve el sistema
    inf, diag, sup, b, x, h = montar_sistema(problema, N, tipo_k)  # montamos el sistema A·u = b
    if metodo == "thomas":  # si piden el solver propio
        u = thomas(inf, diag, sup, b)  # ...usamos Thomas
    elif metodo == "scipy":  # si piden SciPy
        u = resolver_scipy(inf, diag, sup, b)  # usamos SciPy
    elif metodo == "numpy":  # si piden NumPy...
        u = resolver_numpy(inf, diag, sup, b)  # usamos NumPy
    else:  # cualquier otro nombre no es válido
        raise ValueError("Método desconocido: " + metodo)  # avisamos del error
    return x, u  # devolvemos las posiciones y las temperaturas


def balance_global(problema, x, u, tipo_k="armonica", Q_exacta=None):  # comprueba la conservación del calor
    N = len(x)  # número de nodos
    h = x[1] - x[0]  # paso de la malla
    k_int = k_en_interfaces(problema["k"], x, tipo_k)  # k en cada interfaz
    J_L = problema["h_robin"] * (u[N - 1] - problema["u_inf"])  # flujo que sale por la derecha (al aire)
    q0 = problema["q"](x[0])  # fuente en el primer nodo
    J_media = -k_int[0] * (u[1] - u[0]) / h  # flujo en la primera interfaz (entre el nodo 0 y el 1)
    J_0 = J_media - q0 * h / 2  # flujo en x = 0: le quitamos lo generado en medio trocito
    Q = 0.0  # aquí acumularemos el calor total generado
    for i in range(N - 1):  # recorremos todos los trocitos
        q_a = problema["q"](x[i])  # fuente en el extremo izquierdo del trocito
        q_b = problema["q"](x[i + 1])  # fuente en el extremo derecho del trocito
        Q = Q + (q_a + q_b) / 2 * h  # regla del trapecio: promedio de q por el ancho
    if Q_exacta is not None:  # si nos dan el valor exacto del calor generado...
        Q = Q_exacta  # ...usamos ese en lugar del aproximado
    defecto = abs(J_L - J_0 - Q)  # defecto del balance: salida - entrada - generado (debe ser ~0)
    return defecto, J_L, J_0, Q  # devolvemos el defecto y sus ingredientes