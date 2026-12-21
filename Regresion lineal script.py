# RETO 2.2 -> Entrenar LinearRegression, evaluar y leer coeficientes
# Requisitos previos: haber ejecutado las celdas 2.0 y 2.1 (X_tr_j, X_te_j, y_tr_j, y_te_j)

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1) Instanciar y entrenar el modelo base (sin modificar X_tr_j ni X_te_j)
modelo_j = LinearRegression()
modelo_j.fit(X_tr_j, y_tr_j)

# 2) Predecir sobre el conjunto de prueba (88 juegos)
y_pred_j = modelo_j.predict(X_te_j)

# 3) Métricas de evaluación (en miles de copias)
mae_j = mean_absolute_error(y_te_j, y_pred_j)
rmse_j = np.sqrt(mean_squared_error(y_te_j, y_pred_j))
r2_j = r2_score(y_te_j, y_pred_j)

print(f"MAE  : {mae_j:.2f}k copias")
print(f"RMSE : {rmse_j:.2f}k copias")
print(f"R^2  : {r2_j:.4f}")
print(f"Intercepto (b0): {modelo_j.intercept_:.2f}")

# 4) Emparejar cada columna con su coeficiente para interpretar impacto
df_coefs = pd.DataFrame({
    "variable": X_tr_j.columns,
    "coeficiente": modelo_j.coef_
}).sort_values(by="coeficiente", ascending=False)

print("\n=== Pesos aprendidos por LinearRegression ===")
print(df_coefs.to_string(index=False))