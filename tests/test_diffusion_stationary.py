# test_diffusion_stationary.py: pruebas automáticas. Se ejecutan con:   pytest -q
# Cada función cuyo nombre empieza por "test_" es una prueba; "assert" afirma que algo es verdad.

import os  # os: para construir rutas de archivos
import sys  # sys: para añadir la carpeta src a las rutas de búsqueda de Python
import math  # math: logaritmo
import pytest  # pytest: herramienta que ejecuta las pruebas

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))  # permite importar minipde

from minipde.mesh import crear_malla, comprobar_malla  # función de malla y su validación
from minipde.boundary_conditions import comprobar_fronteras  # validación de las fronteras
from minipde.operators import k_en_interfaces  # k en las interfaces
from minipde.models.diffusion_stationary import montar_sistema, resolver, balance_global  # el modelo
from minipde.linear_solvers import residuo  # cálculo del residuo
from minipde.manufactured import problema_manufacturado, u_exacta  # caso A


def k_uno(x):  # conductividad constante igual a 1
    return 1.0  # siempre devuelve 1


def q_cero(x):  # fuente nula
    return 0.0  # siempre devuelve 0


def test_ensamblaje():  # ENSAMBLAJE: con k = 1 las filas interiores deben ser [-1, 2, -1] / h
    problema = {"L": 1.0, "k": k_uno, "q": q_cero, "u0": 0.0, "h_robin": 1.0, "u_inf": 0.0}  # problema simple
    inf, diag, sup, b, x, h = montar_sistema(problema, 11)  # montamos el sistema con 11 nodos
    for i in range(1, 10):  # recorremos los nodos interiores 1, 2, ..., 9
        assert abs(diag[i] - 2 / h) < 1e-12  # la diagonal central debe valer 2/h
        assert abs(sup[i] + 1 / h) < 1e-12  # la diagonal de arriba debe valer -1/h
        assert abs(inf[i - 1] + 1 / h) < 1e-12  # la diagonal de abajo debe valer -1/h
    assert diag[0] == 1.0 and sup[0] == 0.0  # la primera fila debe ser la de Dirichlet


def test_condiciones_de_contorno():  # CONTORNO: u(0) = u0 y la fila de Robin se cumple
    problema, Q_exacta = problema_manufacturado()  # caso A
    inf, diag, sup, b, x, h = montar_sistema(problema, 41)  # sistema con 41 nodos
    x, u = resolver(problema, 41)  # lo resolvemos
    assert abs(u[0] - problema["u0"]) < 1e-12  # en x = 0 la temperatura es exactamente u0
    r = residuo(inf, diag, sup, u, b)  # residuo de cada fila
    assert abs(r[40]) < 1e-10  # la última fila (Robin) se cumple a precisión de máquina


def test_solucion_lineal():  # REFERENCIA: con k=1 y q=0, una recta sale EXACTA
    L, u0, h_robin, m = 2.0, 3.0, 4.0, 1.5  # datos: longitud, u0, convección y pendiente
    u_final = u0 + m * L  # valor de la recta en x = L
    u_inf = u_final + 1.0 * m / h_robin  # u_inf coherente con la condición Robin
    problema = {"L": L, "k": k_uno, "q": q_cero, "u0": u0, "h_robin": h_robin, "u_inf": u_inf}  # problema
    x, u = resolver(problema, 9)  # lo resolvemos con 9 nodos
    for i in range(9):  # recorremos los nodos
        assert abs(u[i] - (u0 + m * x[i])) < 1e-10  # la solución debe coincidir con la recta


def test_solvers_coinciden():  # los tres solvers (Thomas, SciPy, NumPy) deben dar lo mismo
    problema, Q_exacta = problema_manufacturado()  # caso A
    x, u_thomas = resolver(problema, 81, metodo="thomas")  # solución con nuestro solver
    x, u_scipy = resolver(problema, 81, metodo="scipy")  # solución con SciPy
    x, u_numpy = resolver(problema, 81, metodo="numpy")  # solución con NumPy
    for i in range(81):  # recorremos los nodos
        assert abs(u_thomas[i] - u_scipy[i]) < 1e-9  # Thomas = SciPy
        assert abs(u_thomas[i] - u_numpy[i]) < 1e-9  # Thomas = NumPy


def test_orden_dos():  # VERIFICACIÓN: al duplicar los nodos el error debe dividirse por ~4
    problema, Q_exacta = problema_manufacturado()  # caso A
    errores = []  # lista de errores, uno por malla
    for N in (21, 41, 81, 161):  # las cuatro mallas
        x, u = resolver(problema, N)  # resolvemos
        error_max = 0.0  # error máximo de esta malla
        for i in range(N):  # recorremos los nodos
            error_max = max(error_max, abs(u[i] - u_exacta(x[i])))  # nos quedamos con el mayor error
        errores.append(error_max)  # guardamos el error de esta malla
    p = math.log(errores[2] / errores[3]) / math.log(2)  # orden entre las dos mallas más finas
    assert abs(p - 2.0) < 0.15  # el orden observado debe ser cercano a 2


def test_balance_global():  # el calor se conserva: el defecto del balance es minúsculo
    problema, Q_exacta = problema_manufacturado()  # caso A
    x, u = resolver(problema, 81)  # resolvemos con 81 nodos
    defecto = balance_global(problema, x, u)[0]  # defecto con la integral del trapecio
    assert defecto < 1e-10  # debe ser del orden del error de redondeo


def test_media_armonica():  # la media armónica de k1 = 1 y k2 = 100 vale 200/101 = 1.98
    def k_salto(x):  # conductividad con un salto grande en x = 0.5
        if x < 0.5:  # a la izquierda del salto...
            return 1.0  # ...el material conduce poco
        return 100.0  # a la derecha conduce mucho
    x, h = crear_malla(1.0, 3)  # tres nodos: 0, 0.5 y 1
    k_int = k_en_interfaces(k_salto, x, "armonica")  # k en las dos interfaces
    assert abs(k_int[0] - 2 * 1.0 * 100.0 / 101.0) < 1e-12  # interfaz con salto: media armónica
    assert abs(k_int[1] - 100.0) < 1e-12  # interfaz sin salto: vale 100


def test_datos_invalidos():  # el código debe rechazar datos absurdos con un error
    with pytest.raises(ValueError):  # esperamos que salte un ValueError...
        crear_malla(1.0, 2)  # ...al pedir menos de 3 nodos
    with pytest.raises(ValueError):  # esperamos un ValueError...
        comprobar_malla([0.0, 0.5, 0.4])  # ...porque los nodos no están ordenados
    with pytest.raises(ValueError):  # esperamos un ValueError...
        comprobar_fronteras(0.0, -1.0, 0.0)  # ...porque h_robin es negativo

    def k_negativa(x):  # conductividad negativa (físicamente imposible)
        return -1.0  # siempre devuelve -1
    problema = {"L": 1.0, "k": k_negativa, "q": q_cero, "u0": 0.0, "h_robin": 1.0, "u_inf": 0.0}  # problema malo
    with pytest.raises(ValueError):  # esperamos un ValueError...
        montar_sistema(problema, 11)  # ...porque k es negativa