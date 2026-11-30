# activity1_diffusion.py: script principal. Con UN solo comando lo ejecuta TODO:
#   estudio de convergencia (caso A manufacturado), caso físico (caso B), tablas y figuras.
# Uso (desde la carpeta minipde):   python examples/activity1_diffusion.py

import os  # os: para trabajar con carpetas y rutas de archivos
import sys  # sys: para decirle a Python dónde buscar nuestro paquete minipde
import math  # math: raíz cuadrada y logaritmo
import numpy as np  # numpy: listas de números
import matplotlib  # matplotlib: librería de gráficas
matplotlib.use("Agg")  # modo sin ventanas: las figuras solo se guardan en archivos
import matplotlib.pyplot as plt  # pyplot: las funciones para dibujar

CARPETA = os.path.dirname(os.path.abspath(__file__))  # carpeta donde está ESTE archivo
sys.path.append(os.path.join(CARPETA, "..", "src"))  # añadimos la carpeta src para poder importar minipde
CARPETA_FIG = os.path.join(CARPETA, "..", "figures")  # carpeta donde guardaremos figuras y tablas
os.makedirs(CARPETA_FIG, exist_ok=True)  # la creamos si no existe todavía

from minipde.manufactured import problema_manufacturado, u_exacta  # caso A: problema y solución exacta
from minipde.models.diffusion_stationary import montar_sistema, resolver, balance_global  # el modelo
from minipde.linear_solvers import thomas, resolver_numpy, resolver_scipy, residuo  # solvers y residuo
from minipde.operators import k_en_interfaces  # k entre nodos (para calcular el flujo)

# ---------- DATOS DEL CASO B (caso físico): ----------
B_L = 0.5  # longitud de la barra [m]
B_K0 = 15.0  # conductividad en x = 0 [W/(m·K)]
B_K1 = 30.0  # cuánto aumenta k de un extremo al otro [W/(m·K)]
B_Q = 5000.0  # fuente de calor uniforme [W/m³]
B_U0 = 100.0  # temperatura fija en x = 0 [°C]
B_H = 50.0  # coeficiente de convección en x = L [W/(m²·K)]
B_UINF = 20.0  # temperatura del aire [°C]

# ---------- PARÁMETROS DEL ESTUDIO NUMÉRICO ----------
NUMEROS_N = (21, 41, 81, 161)  # las cuatro mallas: cada una duplica la resolución de la anterior
N_REF = 2561  # malla muy fina de referencia para el caso B (2560 es múltiplo de 20, 40, 80 y 160)
TIPOS_K = ("armonica", "aritmetica", "punto_medio")  # las tres formas de calcular k en la interfaz


def k_fisica(x):  # conductividad del caso B: crece linealmente a lo largo de la barra
    return B_K0 + B_K1 * x / B_L  # k(x) = K0 + K1·x/L


def q_fisica(x):  # fuente del caso B: constante en toda la barra
    return B_Q  # q(x) = valor constante


def estudio_convergencia(tipo_k):  # resuelve el caso A en las 4 mallas y mide errores
    problema, Q_exacta = problema_manufacturado()  # caso A y calor total exacto
    filas = []  # lista donde guardaremos una fila de resultados por malla
    error_anterior = None  # aún no hay error de una malla anterior
    for N in NUMEROS_N:  # repetimos para N = 21, 41, 81, 161
        inf, diag, sup, b, x, h = montar_sistema(problema, N, tipo_k)  # montamos el sistema
        u = thomas(inf, diag, sup, b)  # lo resolvemos con nuestro solver propio
        error_max = 0.0  # aquí guarda el error máximo (norma L infinito)
        suma = 0.0  # aquí acumula la suma de errores al cuadrado (para la norma L2)
        for i in range(N):  # recorre todos los nodos
            e = abs(u[i] - u_exacta(x[i]))  # error en el nodo i: numérica menos exacta
            error_max = max(error_max, e)  # mayor error visto
            suma = suma + e ** 2  # acumula el error al cuadrado
        error_L2 = math.sqrt(h * suma)  # norma L2 discreta
        if error_anterior is None:  # en la primera malla no se puede calcular el orden
            p = float("nan")  # así que guardamos "nan" (no es un número)
        else:  # a partir de la segunda malla sí se puede
            p = math.log(error_anterior / error_max) / math.log(2)  # orden observado p
        error_anterior = error_max  # recordamos este error para la siguiente malla
        r = residuo(inf, diag, sup, u, b)  # residuo A·u - b, fila por fila
        res = max(abs(r[i]) for i in range(N))  # el mayor residuo en valor absoluto
        bal_trap = balance_global(problema, x, u, tipo_k)[0]  # balance con integral del trapecio
        bal_exac = balance_global(problema, x, u, tipo_k, Q_exacta)[0]  # balance con integral exacta
        filas.append([N, h, error_max, error_L2, p, res, bal_trap, bal_exac])  # guardamos la fila
    return filas  # devolvemos todas las filas


def comparar_solvers():  # compara nuestro solver (Thomas) con NumPy y SciPy
    problema, Q_exacta = problema_manufacturado()  # caso A
    inf, diag, sup, b, x, h = montar_sistema(problema, 161)  # sistema con 161 nodos
    u_thomas = thomas(inf, diag, sup, b)  # solución con nuestro solver
    u_numpy = resolver_numpy(inf, diag, sup, b)  # solución con NumPy
    u_scipy = resolver_scipy(inf, diag, sup, b)  # solución con SciPy
    dif_numpy = max(abs(u_thomas[i] - u_numpy[i]) for i in range(161))  # máxima diferencia con NumPy
    dif_scipy = max(abs(u_thomas[i] - u_scipy[i]) for i in range(161))  # máxima diferencia con SciPy
    return dif_numpy, dif_scipy  # devolvemos las dos diferencias


def imprimir_tabla(filas, titulo):  # muestra una tabla en pantalla
    print(titulo)  # escribimos el título
    print("  N        h      Error_Linf   Error_L2    p       Residuo    Bal_trapecio  Bal_exacta")  # cabecera
    for f in filas:  # una línea por cada malla
        print(f"{f[0]:4d}  {f[1]:.3e}  {f[2]:.3e}  {f[3]:.3e}  {f[4]:6.3f}  {f[5]:.2e}  {f[6]:.2e}  {f[7]:.2e}")  # fila


def guardar_tabla(filas, nombre):  # guarda una tabla en un archivo .csv
    ruta = os.path.join(CARPETA_FIG, nombre)  # ruta completa del archivo
    with open(ruta, "w") as archivo:  # abrimos el archivo para escribir (se cierra solo al terminar)
        archivo.write("N,h,Error_Linf,Error_L2,p_observado,Residuo,Balance_trapecio,Balance_exacto\n")  # cabecera
        for f in filas:  # una línea por cada malla
            archivo.write(f"{f[0]},{f[1]:.6e},{f[2]:.6e},{f[3]:.6e},{f[4]:.4f},{f[5]:.4e},{f[6]:.4e},{f[7]:.4e}\n")  # fila


def figura_solucion():  # figura principal: solución numérica frente a la exacta
    problema, Q_exacta = problema_manufacturado()  # caso A
    x, u = resolver(problema, 21)  # solución numérica con 21 nodos
    xx = np.linspace(0, 1, 300)  # 300 puntos para dibujar la curva exacta suave
    exacta = [u_exacta(valor) for valor in xx]  # solución exacta en esos puntos
    plt.figure(figsize=(6, 4))  # nueva figura de 6 x 4 pulgadas
    plt.plot(xx, exacta, "k-", label="exacta (manufacturada)")  # curva exacta en negro
    plt.plot(x, u, "o", label="numérica (N = 21)")  # puntos de la solución numérica
    plt.xlabel("x [m]")  # etiqueta del eje horizontal con unidades
    plt.ylabel("u(x) [K]")  # etiqueta del eje vertical con unidades
    plt.legend()  # mostramos la leyenda
    plt.grid(True, alpha=0.3)  # cuadrícula suave
    plt.tight_layout()  # ajustamos márgenes para que no se corte nada
    plt.savefig(os.path.join(CARPETA_FIG, "solucion_manufacturada.png"), dpi=200)  # guardamos la imagen
    plt.close()  # cerramos la figura para liberar memoria


def figura_convergencia(tablas):  # figura log-log del error frente a h
    plt.figure(figsize=(6, 4.2))  # nueva figura
    marcas = {"armonica": "o-", "aritmetica": "s--", "punto_medio": "^:"}  # estilo de línea de cada media
    for tipo in TIPOS_K:  # una línea por cada tipo de media de k
        h = [f[1] for f in tablas[tipo]]  # lista de pasos h
        err = [f[2] for f in tablas[tipo]]  # lista de errores máximos
        plt.loglog(h, err, marcas[tipo], label="Error L$\\infty$, media " + tipo)  # línea del error
    h = [f[1] for f in tablas["armonica"]]  # pasos h de la malla (para la recta de referencia)
    err0 = tablas["armonica"][0][2]  # primer error de la media armónica
    referencia = [err0 * (valor / h[0]) ** 2 for valor in h]  # recta que baja como h al cuadrado
    plt.loglog(h, referencia, "k-", linewidth=1, label="referencia $h^2$")  # dibujamos la recta
    plt.xlabel("h [m]")  # etiqueta del eje horizontal
    plt.ylabel("error [K]")  # etiqueta del eje vertical
    plt.legend()  # leyenda
    plt.grid(True, which="both", alpha=0.3)  # cuadrícula (también en las divisiones menores)
    plt.tight_layout()  # ajustamos márgenes
    plt.savefig(os.path.join(CARPETA_FIG, "convergencia_loglog.png"), dpi=200)  # guardamos
    plt.close()  # cerramos la figura


def caso_fisico():  # caso B: barra con k variable y fuente uniforme
    problema = {"L": B_L, "k": k_fisica, "q": q_fisica, "u0": B_U0, "h_robin": B_H, "u_inf": B_UINF}  # datos
    x_ref, u_ref = resolver(problema, N_REF)  # solución de referencia con malla muy fina
    filas = []  # lista de resultados por malla
    error_anterior = None  # aún no hay malla anterior
    for N in NUMEROS_N:  # repetimos para las cuatro mallas
        x, u = resolver(problema, N)  # solución con N nodos
        paso = (N_REF - 1) // (N - 1)  # cada cuántos nodos de la referencia cae un nodo de esta malla
        error_max = 0.0  # error máximo respecto a la referencia
        for i in range(N):  # recorremos los nodos
            error_max = max(error_max, abs(u[i] - u_ref[i * paso]))  # comparamos con el nodo coincidente
        if error_anterior is None:  # primera malla: no hay orden
            p = float("nan")  # guardamos "nan"
        else:  # resto de mallas
            p = math.log(error_anterior / error_max) / math.log(2)  # orden observado
        error_anterior = error_max  # recordamos el error
        defecto = balance_global(problema, x, u)[0]  # defecto del balance global
        filas.append([N, x[1] - x[0], error_max, p, defecto])  # guardamos la fila
    x, u = resolver(problema, 161)  # solución con 161 nodos para interpretar
    h = x[1] - x[0]  # paso de esta malla
    k_int = k_en_interfaces(problema["k"], x, "armonica")  # k en las interfaces
    xm = []  # posiciones de las interfaces (puntos medios)
    J = []  # flujo de calor J = -k u' en cada interfaz
    for i in range(160):  # recorremos las 160 interfaces
        xm.append((x[i] + x[i + 1]) / 2)  # posición del punto medio
        J.append(-k_int[i] * (u[i + 1] - u[i]) / h)  # flujo en ese punto
    defecto, J_L, J_0, Q = balance_global(problema, x, u)  # balance global con 161 nodos
    plt.figure(figsize=(9, 3.8))  # figura ancha para dos paneles
    plt.subplot(1, 2, 1)  # panel izquierdo: temperatura
    plt.plot(x_ref, u_ref, "k-", label="referencia (N = 2561)")  # referencia
    x21, u21 = resolver(problema, 21)  # solución con 21 nodos
    plt.plot(x21, u21, "o", markersize=4, label="N = 21")  # puntos de la malla gruesa
    plt.xlabel("x [m]")  # eje horizontal
    plt.ylabel("T [°C]")  # eje vertical
    plt.legend()  # leyenda
    plt.grid(True, alpha=0.3)  # cuadrícula
    plt.subplot(1, 2, 2)  # panel derecho: flujo de calor
    plt.plot(xm, J, "r-")  # flujo frente a la posición
    plt.xlabel("x [m]")  # eje horizontal
    plt.ylabel("J = -k u' [W/m²]")  # eje vertical
    plt.grid(True, alpha=0.3)  # cuadrícula
    plt.tight_layout()  # ajustamos márgenes
    plt.savefig(os.path.join(CARPETA_FIG, "caso_fisico.png"), dpi=200)  # guardamos la figura
    plt.close()  # cerramos la figura
    resumen = {"T_L": u[-1], "T_max": max(u), "J_0": J_0, "J_L": J_L, "Q": Q, "defecto": defecto}  # resumen
    return filas, resumen  # devolvemos la tabla y el resumen


def guardar_resumen(filas, resumen, dif_numpy, dif_scipy):  # guarda el resumen del caso B en texto
    ruta = os.path.join(CARPETA_FIG, "resumen_caso_fisico.txt")  # ruta del archivo
    with open(ruta, "w") as archivo:  # abrimos para escribir
        archivo.write("CASO FISICO (N = 161)\n")  # título
        archivo.write(f"T(L) = {resumen['T_L']:.4f} C\n")  # temperatura en el extremo derecho
        archivo.write(f"T maxima = {resumen['T_max']:.4f} C\n")  # temperatura máxima
        archivo.write(f"J(0) = {resumen['J_0']:.4f} W/m2\n")  # flujo en x = 0
        archivo.write(f"J(L) = {resumen['J_L']:.4f} W/m2\n")  # flujo en x = L
        archivo.write(f"Calor generado = {resumen['Q']:.4f} W/m2\n")  # integral de q
        archivo.write(f"Defecto del balance = {resumen['defecto']:.3e}\n")  # defecto
        archivo.write("N,h,Error_vs_referencia,p,Defecto_balance\n")  # cabecera de la tabla
        for f in filas:  # una línea por malla
            archivo.write(f"{f[0]},{f[1]:.6e},{f[2]:.6e},{f[3]:.4f},{f[4]:.4e}\n")  # fila
        archivo.write(f"Dif. max Thomas-NumPy (caso A, N=161) = {dif_numpy:.3e}\n")  # comparación solvers
        archivo.write(f"Dif. max Thomas-SciPy (caso A, N=161) = {dif_scipy:.3e}\n")  # comparación solvers


if __name__ == "__main__":  # esta parte solo se ejecuta al lanzar el archivo directamente
    tablas = {}  # diccionario: guardará la tabla de cada tipo de media
    for tipo in TIPOS_K:  # para cada forma de calcular k...
        tablas[tipo] = estudio_convergencia(tipo)  # ...hacemos el estudio completo
        imprimir_tabla(tablas[tipo], "CASO A - media " + tipo)  # lo mostramos en pantalla
        guardar_tabla(tablas[tipo], "tabla_convergencia_" + tipo + ".csv")  # y lo guardamos en .csv
        print()  # línea en blanco para separar
    dif_numpy, dif_scipy = comparar_solvers()  # comparamos Thomas con NumPy y SciPy
    print(f"Thomas vs NumPy: diferencia maxima = {dif_numpy:.3e}")  # mostramos la diferencia con NumPy
    print(f"Thomas vs SciPy: diferencia maxima = {dif_scipy:.3e}")  # mostramos la diferencia con SciPy
    figura_solucion()  # figura de la solución manufacturada
    figura_convergencia(tablas)  # figura de convergencia log-log
    filas_b, resumen_b = caso_fisico()  # resolvemos el caso físico
    print()  # línea en blanco
    print("CASO B (fisico): error frente a la referencia N = 2561")  # título
    for f in filas_b:  # una línea por malla
        print(f"  N={f[0]:4d}  h={f[1]:.3e}  error={f[2]:.3e}  p={f[3]:6.3f}  defecto balance={f[4]:.2e}")  # fila
    print(f"  T(L) = {resumen_b['T_L']:.3f} C   T(0) = {B_U0:.1f} C   T max = {resumen_b['T_max']:.3f} C")  # temperaturas
    print(f"  J(0) = {resumen_b['J_0']:.2f}   J(L) = {resumen_b['J_L']:.2f}   Q = {resumen_b['Q']:.2f}  [W/m2]")  # flujos
    guardar_resumen(filas_b, resumen_b, dif_numpy, dif_scipy)  # guardamos el resumen en un archivo
    print("Listo: tablas y figuras guardadas en la carpeta figures/") 