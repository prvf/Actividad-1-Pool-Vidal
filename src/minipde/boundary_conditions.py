# boundary_conditions.py: guarda y comprueba los datos de las dos condiciones de contorno.
#   - Izquierda (x = 0): Dirichlet -> la temperatura vale u0.
#   - Derecha  (x = L): Robin     -> el calor se escapa al aire (h_robin y u_inf).

import math  # math: funciones matemáticas básicas


def comprobar_fronteras(u0, h_robin, u_inf):  # recibe los tres datos de las fronteras
    for valor in (u0, h_robin, u_inf):  # recorremos los tres datos uno por uno
        if not math.isfinite(valor):  # si algún dato es infinito o "nan" (no es un número)
            raise ValueError("Los datos de frontera deben ser números finitos") 
    if h_robin <= 0:  # el coeficiente de convección tiene que ser positivo
        raise ValueError("h_robin debe ser mayor que 0")
    fronteras = {"u0": u0, "h_robin": h_robin, "u_inf": u_inf}  # diccionario: guarda datos con nombre
    return fronteras  # devolvemos el diccionario ya comprobado