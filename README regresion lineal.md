# Reto 2.2 — Regresión Lineal (Tasador de Ventas en Steam)

## Descripción

Este documento detalla el procedimiento implementado en la sección 2.2 para entrenar, evaluar e interpretar el modelo base de regresión lineal encargado de estimar `copias\_vendidas\_k` en el primer mes de lanzamiento en Steam.

## Prerrequisitos

Antes de ejecutar este bloque deben estar corridas las celdas 2.0 y 2.1 del notebook para disponer en memoria de `X\_tr\_j` (262 filas, 8 columnas), `X\_te\_j` (88 filas, 8 columnas), `y\_tr\_j` y `y\_te\_j` sin valores nulos. En esta etapa no se alteran las matrices de entrada ni se aplican escalado o regularización, ya que esos pasos corresponden exclusivamente a la sección 2.3.

## Procedimiento realizado

Primero se instancia `LinearRegression()` bajo el nombre `modelo\_j` y se ajusta únicamente con los datos de entrenamiento (`X\_tr\_j`, `y\_tr\_j`). Después se ejecuta `.predict()` sobre el conjunto de prueba (`X\_te\_j`) para generar las estimaciones en `y\_pred\_j`.

La evaluación compara `y\_te\_j` contra `y\_pred\_j` mediante tres métricas expresadas en miles de copias. El error absoluto medio (`mae\_j`) indica la desviación promedio entre la predicción y el valor real. La raíz del error cuadrático medio (`rmse\_j`), calculada con `np.sqrt(mean\_squared\_error(...))`, penaliza con mayor peso los errores grandes y debe quedar por debajo de 12.0. El coeficiente de determinación (`r2\_j`) mide la proporción de la variabilidad de las ventas explicada por el modelo y debe superar 0.90.

Por último, se construye un DataFrame emparejando cada columna de `X\_tr\_j` con su peso en `modelo\_j.coef\_`, ordenado de mayor a menor, junto con el intercepto (`modelo\_j.intercept\_`). Esto permite verificar qué variables incrementan las ventas (valores positivos) y cuáles las reducen (valores negativos). Dado que la regresión lineal ordinaria no aplica penalización L1, es normal que la variable de ruido `dia\_semana\_lanzamiento` conserve un coeficiente pequeño distinto de cero.

## Variables de salida e integración

Para mantener compatibilidad con el validador final y las secciones posteriores, el script define exactamente `modelo\_j`, `y\_pred\_j`, `mae\_j`, `rmse\_j` y `r2\_j`.

Para integrar el trabajo basta con ejecutar las celdas 2.0 y 2.1, correr el código del Reto 2.2 y validar los resultados con la celda final de la Parte 2 confirmando que se cumplen los umbrales de R^2 y RMSE sin errores de nombres. Una vez comprobado, se guardan y suben los cambios en la rama de trabajo correspondiente antes de integrarlos a `main`.

