# manufactured.py: solución manufacturada (CASO A, el de verificación).
# Truco: ELEGIMOS la solución u(x) y DEDUCIMOS la fuente q(x) y el dato u_inf que la hacen cierta.
#   u(x) = sin(A·x) + B·x      k(x) = 1 + x²      L = 1

import math  # math: seno, coseno y el número pi
from minipde.boundary_conditions import comprobar_fronteras  # revisa los datos de frontera

# ---------- DATOS DEL CASO A ----------
L = 1.0  # longitud de la barra en metros
A = math.pi  # frecuencia del seno de la solución elegida
B = 0.5  # pendiente de la parte lineal de la solución elegida
H_ROBIN = 5.0  # coeficiente de convección en x = L, en W/(m²·K)


def k(x):  # conductividad del material en el punto x
    return 1 + x ** 2  # k(x) = 1 + x²


def u_exacta(x):  # la solución que ELEGIMOS
    return math.sin(A * x) + B * x  # u(x) = sin(A x) + B x


def du(x):  # primera derivada de u (la pendiente)
    return A * math.cos(A * x) + B  # derivada de sin es cos, y la de B x es B


def d2u(x):  # segunda derivada de u
    return -(A ** 2) * math.sin(A * x)  # derivada de cos es -sin


def q(x):  # fuente deducida: q = -(k u')' = -(k' u' + k u'')
    return -(2 * x * du(x) + k(x) * d2u(x))  # aquí k'(x) = 2x porque k = 1 + x²


def problema_manufacturado():  # arma el problema completo a partir de la solución elegida
    u_inf = u_exacta(L) + k(L) * du(L) / H_ROBIN  # de la condición Robin se despeja u_inf
    fronteras = comprobar_fronteras(u_exacta(0.0), H_ROBIN, u_inf)  # revisamos u0, h_robin y u_inf
    problema = {  # diccionario con todos los datos del problema
        "L": L,  # longitud de la barra
        "k": k,  # función conductividad
        "q": q,  # función fuente
        "u0": fronteras["u0"],  # temperatura fijada en x = 0
        "h_robin": fronteras["h_robin"],  # coeficiente de convección
        "u_inf": fronteras["u_inf"],  # temperatura del aire
    }  # cerramos el diccionario
    Q_exacta = -k(L) * du(L) + k(0.0) * du(0.0)  # integral exacta de q entre 0 y L
    return problema, Q_exacta  # devolvemos el problema y el calor total exacto