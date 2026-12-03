# MiniPDE · Actividad 1: difusión estacionaria con conductividad variable

Proyecto individual de *Métodos Numéricos en Ecuaciones Diferenciales* (Universidad Europea de Madrid, curso 2026–2027).

**Autor:** Pool Vidal

## Qué resuelve

La ecuación de difusión estacionaria con conductividad variable

    -(k(x) u'(x))' = q(x),   0 < x < L

con temperatura fija en x = 0 (Dirichlet) y convección en x = L (Robin):

    u(0) = u0,      -k(L) u'(L) = h (u(L) - u_inf)

Se discretiza con diferencias finitas por balance de flujos en volúmenes de control. En la frontera Robin se usa medio volumen. La conductividad en las interfaces se calcula con la media armónica (también están la aritmética y el punto medio). El sistema es tridiagonal y se resuelve con el algoritmo de Thomas, comparado con NumPy y SciPy.

## Estructura

    src/minipde/mesh.py                         malla uniforme
    src/minipde/boundary_conditions.py          comprobación de las fronteras
    src/minipde/operators.py                    k en las interfaces
    src/minipde/linear_solvers.py               Thomas, NumPy, SciPy y residuo
    src/minipde/manufactured.py                 solución manufacturada (caso A)
    src/minipde/models/diffusion_stationary.py  ensamblaje, resolución y balance global
    examples/activity1_diffusion.py             estudio completo (tablas y figuras)
    tests/test_diffusion_stationary.py          8 pruebas automáticas
    figures/                                    figuras y tablas generadas
    reports/                                    informe en PDF

## Instalación y ejecución

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python examples/activity1_diffusion.py
```

`pytest` debe mostrar `8 passed`. El script genera las tablas (`.csv`) y las figuras (`.png`) en `figures/`.

## Resultados principales

**Caso A (solución manufacturada, media armónica).** El error máximo baja de 1,877·10⁻³ (N = 21) a 2,934·10⁻⁵ (N = 161). El orden observado es p = 2 en las mallas N = 21, 41, 81 y 161. El residuo es del orden de 10⁻¹⁴ a 10⁻¹³ y el balance global con la integral trapezoidal es del orden de 10⁻¹⁴ a 10⁻¹³.

**Caso B (físico).** Barra de L = 0,5 m con k de 15 a 45 W/(m·K), q = 5000 W/m³, u0 = 100 °C, h = 50 W/(m²·K) y T_inf = 20 °C. Con N = 161: T(L) = 75,86 °C, J(0) = 292,89 W/m², J(L) = 2792,89 W/m² y calor generado de 2500 W/m². El error frente a una referencia de 2561 nodos se divide por cuatro al duplicar los nodos (p ≈ 2).

Los detalles están en `figures/` y en el informe de `reports/`.

## Declaración de uso de IA

- **Herramienta:** Claude (Anthropic).
- **Tareas:** explicación del enunciado; propuesta de la estructura del repositorio, de las pruebas y esquema del informe; borrador del código y de parte del texto del informe.
- **Partes afectadas:** el código de `src/`, `examples/` y `tests/` partió de propuestas de la herramienta; la estructura del informe y parte de su redacción también.
- **Comprobaciones realizadas:** coloqué los archivos en mi repositorio, ejecuté las 8 pruebas (`8 passed`), ejecuté el estudio de convergencia, comprobé que el orden observado es p ≈ 2 y que Thomas coincide con NumPy y SciPy, y revisé las figuras y las tablas, asimismo, verifiqué las derivaciones de forma manual.
- **Cambios tras la revisión personal:** Se mejoró los textos del informe, calidad de imágenes, acomodo y reescritura de fórmulas.
- **Responsabilidad:** soy responsable de todas las ecuaciones, decisiones numéricas, fragmentos de código y conclusiones entregadas.