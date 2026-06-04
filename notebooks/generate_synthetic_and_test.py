"""
Script para generar un dataset sintético similar al original,
entrenar el modelo XGBoost y generar gráficas de prueba.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

# Configurar rutas
BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'DATA'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# Cargar dataset original
print("Cargando dataset original...")
df_original = pd.read_csv(DATA_DIR / 'datos_ITD_CURADO.csv')
df_original = df_original[['Ta', 'Hra', 'Pb', 'Vv', 'Dv']].dropna()

print(f"Dataset original: {df_original.shape}")
print(f"Estadísticas del dataset original:")
print(df_original.describe())

# Generar dataset sintético similar
print("\nGenerando dataset sintético...")
np.random.seed(42)

# Obtener estadísticas del dataset original
n_samples = 1000  # Tamaño del dataset sintético
stats = df_original.describe().loc[['mean', 'std', 'min', 'max']]

# Generar datos sintéticos con distribuciones similares
synthetic_data = {
    'Ta': np.random.normal(df_original['Ta'].mean(), df_original['Ta'].std(), n_samples),
    'Hra': np.random.normal(df_original['Hra'].mean(), df_original['Hra'].std(), n_samples),
    'Pb': np.random.normal(df_original['Pb'].mean(), df_original['Pb'].std(), n_samples),
    'Vv': np.random.normal(df_original['Vv'].mean(), df_original['Vv'].std(), n_samples),
    'Dv': np.random.uniform(df_original['Dv'].min(), df_original['Dv'].max(), n_samples),
}

df_synthetic = pd.DataFrame(synthetic_data)

# Ajustar valores a rangos plausibles
df_synthetic['Ta'] = df_synthetic['Ta'].clip(
    df_original['Ta'].min(), df_original['Ta'].max()
)
df_synthetic['Hra'] = df_synthetic['Hra'].clip(
    df_original['Hra'].min(), df_original['Hra'].max()
)
df_synthetic['Pb'] = df_synthetic['Pb'].clip(
    df_original['Pb'].min(), df_original['Pb'].max()
)
df_synthetic['Vv'] = df_synthetic['Vv'].clip(
    df_original['Vv'].min(), df_original['Vv'].max()
)
df_synthetic['Dv'] = df_synthetic['Dv'].clip(0, 360)

# Guardar dataset sintético
synthetic_path = DATA_DIR / 'data_sintetico.csv'
df_synthetic.to_csv(synthetic_path, index=False)
print(f"Dataset sintético guardado en: {synthetic_path}")
print(f"Dataset sintético: {df_synthetic.shape}")
print(f"Estadísticas del dataset sintético:")
print(df_synthetic.describe())

# Normalizar datos
print("\nNormalizando datos...")
transformer_X = MinMaxScaler(feature_range=(-1, 1))
transformer_y = MinMaxScaler(feature_range=(-1, 1))

# Dataset original
X_original = df_original[['Hra', 'Pb', 'Vv', 'Dv']].values
y_original = df_original[['Ta']].values
X_original_norm = transformer_X.fit_transform(X_original)
y_original_norm = transformer_y.fit_transform(y_original).ravel()

# Dataset sintético
X_synthetic = df_synthetic[['Hra', 'Pb', 'Vv', 'Dv']].values
y_synthetic = df_synthetic[['Ta']].values
X_synthetic_norm = transformer_X.transform(X_synthetic)
y_synthetic_norm = transformer_y.transform(y_synthetic).ravel()

# División de datos: 70% entrenamiento, 30% prueba (en el dataset original)
X_train, X_test, y_train, y_test = train_test_split(
    X_original_norm, y_original_norm, test_size=0.3, random_state=42
)

# Entrenar modelo XGBoost
print("\nEntrenando modelo XGBoost...")
model = xgb.XGBRegressor(
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.7,
    colsample_bytree=0.7,
    objective='reg:squarederror',
    random_state=42,
    verbosity=0,
    n_jobs=-1
)

model.fit(X_train, y_train, verbose=False)
print("Modelo entrenado exitosamente.")

# Hacer predicciones
print("\nHaciendo predicciones...")
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
y_synthetic_pred = model.predict(X_synthetic_norm)

# Desnormalizar predicciones
y_test_true = transformer_y.inverse_transform(y_test.reshape(-1, 1)).ravel()
y_test_pred_denorm = transformer_y.inverse_transform(y_test_pred.reshape(-1, 1)).ravel()
y_synthetic_true = transformer_y.inverse_transform(y_synthetic_norm.reshape(-1, 1)).ravel()
y_synthetic_pred_denorm = transformer_y.inverse_transform(y_synthetic_pred.reshape(-1, 1)).ravel()

# Calcular métricas
rmse_test = np.sqrt(mean_squared_error(y_test_true, y_test_pred_denorm))
mae_test = mean_absolute_error(y_test_true, y_test_pred_denorm)
r2_test = r2_score(y_test_true, y_test_pred_denorm)

rmse_synthetic = np.sqrt(mean_squared_error(y_synthetic_true, y_synthetic_pred_denorm))
mae_synthetic = mean_absolute_error(y_synthetic_true, y_synthetic_pred_denorm)
r2_synthetic = r2_score(y_synthetic_true, y_synthetic_pred_denorm)

print(f"\nMétricas en dataset de prueba (original):")
print(f"  RMSE: {rmse_test:.4f}")
print(f"  MAE:  {mae_test:.4f}")
print(f"  R²:   {r2_test:.4f}")

print(f"\nMétricas en dataset sintético:")
print(f"  RMSE: {rmse_synthetic:.4f}")
print(f"  MAE:  {mae_synthetic:.4f}")
print(f"  R²:   {r2_synthetic:.4f}")

# Generar gráficas
print("\nGenerando gráficas...")
sns.set(style='whitegrid', context='talk')

# 1. Gráfica: Predicciones vs Valores Reales (Dataset de Prueba - Original)
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(y_test_true, y_test_pred_denorm, s=50, alpha=0.6, color='#2a9d8f', edgecolor='w')
ax.plot([y_test_true.min(), y_test_true.max()], 
        [y_test_true.min(), y_test_true.max()], 
        ls='--', color='gray', linewidth=2, label='Línea perfecta')
ax.set_xlabel('Ta Real (°C)', fontsize=12)
ax.set_ylabel('Ta Predicha (°C)', fontsize=12)
ax.set_title('Predicción vs Real (Dataset Original)\nRMSE: {:.4f}, R²: {:.4f}'.format(rmse_test, r2_test), fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_pred_vs_actual.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ Gráfica: ta_pred_vs_actual.png")

# 2. Gráfica: Predicciones vs Valores Reales (Dataset Sintético)
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(y_synthetic_true, y_synthetic_pred_denorm, s=50, alpha=0.6, color='#e76f51', edgecolor='w')
ax.plot([y_synthetic_true.min(), y_synthetic_true.max()], 
        [y_synthetic_true.min(), y_synthetic_true.max()], 
        ls='--', color='gray', linewidth=2, label='Línea perfecta')
ax.set_xlabel('Ta Real (°C)', fontsize=12)
ax.set_ylabel('Ta Predicha (°C)', fontsize=12)
ax.set_title('Predicción vs Real (Dataset Sintético)\nRMSE: {:.4f}, R²: {:.4f}'.format(rmse_synthetic, r2_synthetic), fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_pred_vs_actual_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ Gráfica: ta_pred_vs_actual_sintetico.png")

# 3. Gráfica: Distribución de residuos (Dataset Original)
residuals_test = y_test_true - y_test_pred_denorm
fig, ax = plt.subplots(figsize=(10, 7))
sns.histplot(residuals_test, kde=True, ax=ax, color='#2a9d8f', edgecolor='w', bins=30)
ax.axvline(residuals_test.mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {residuals_test.mean():.4f}')
ax.set_xlabel('Residuo (Ta Real - Ta Predicha) [°C]', fontsize=12)
ax.set_ylabel('Frecuencia', fontsize=12)
ax.set_title('Distribución de Residuos (Dataset Original)', fontsize=13)
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_residuals.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ Gráfica: ta_residuals.png")

# 4. Gráfica: Distribución de residuos (Dataset Sintético)
residuals_synthetic = y_synthetic_true - y_synthetic_pred_denorm
fig, ax = plt.subplots(figsize=(10, 7))
sns.histplot(residuals_synthetic, kde=True, ax=ax, color='#e76f51', edgecolor='w', bins=30)
ax.axvline(residuals_synthetic.mean(), color='red', linestyle='--', linewidth=2, label=f'Media: {residuals_synthetic.mean():.4f}')
ax.set_xlabel('Residuo (Ta Real - Ta Predicha) [°C]', fontsize=12)
ax.set_ylabel('Frecuencia', fontsize=12)
ax.set_title('Distribución de Residuos (Dataset Sintético)', fontsize=13)
ax.legend()
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_residuals_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ Gráfica: ta_residuals_sintetico.png")

# 5. Gráfica: Feature Importance
fig, ax = plt.subplots(figsize=(10, 6))
feature_importance = model.feature_importances_
features = ['Hra', 'Pb', 'Vv', 'Dv']
sorted_idx = np.argsort(feature_importance)[::-1]
colors = ['#2a9d8f', '#e76f51', '#f4a261', '#e9c46a']
bars = ax.barh(range(len(features)), feature_importance[sorted_idx], color=colors)
ax.set_yticks(range(len(features)))
ax.set_yticklabels([features[i] for i in sorted_idx])
ax.set_xlabel('Importancia', fontsize=12)
ax.set_title('Importancia de Características (Feature Importance)', fontsize=13)
ax.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, 
            f'{width:.4f}', ha='left', va='center', fontsize=10)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'feature_importance_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ Gráfica: feature_importance_sintetico.png")

# 6. Gráfica: Comparación de distribuciones (Dataset Original vs Sintético)
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, col in enumerate(['Ta', 'Hra', 'Pb', 'Vv', 'Dv']):
    ax = axes[idx]
    ax.hist(df_original[col], bins=30, alpha=0.6, label='Original', color='#2a9d8f', edgecolor='w')
    ax.hist(df_synthetic[col], bins=30, alpha=0.6, label='Sintético', color='#e76f51', edgecolor='w')
    ax.set_xlabel(col, fontsize=11)
    ax.set_ylabel('Frecuencia', fontsize=11)
    ax.set_title(f'Distribución: {col}', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)

# Quitar el último subplot vacío
axes[-1].remove()

fig.tight_layout()
fig.savefig(RESULTS_DIR / 'comparacion_distribuciones_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ Gráfica: comparacion_distribuciones_sintetico.png")

# 7. Gráfica: Error vs Valor Real (Dataset Sintético)
errors_synthetic = np.abs(residuals_synthetic)
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(y_synthetic_true, errors_synthetic, s=50, alpha=0.6, color='#e76f51', edgecolor='w')
ax.axhline(errors_synthetic.mean(), color='red', linestyle='--', linewidth=2, 
           label=f'Error Promedio: {errors_synthetic.mean():.4f}')
ax.set_xlabel('Ta Real (°C)', fontsize=12)
ax.set_ylabel('Error Absoluto (°C)', fontsize=12)
ax.set_title('Error Absoluto vs Valor Real (Dataset Sintético)', fontsize=13)
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'error_vs_actual_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ Gráfica: error_vs_actual_sintetico.png")

# Guardar modelo
print("\nGuardando modelo...")
model.save_model(RESULTS_DIR / 'xgboost_model_sintetico.json')
print(f"Modelo guardado en: {RESULTS_DIR / 'xgboost_model_sintetico.json'}")

# Guardar resumen de resultados
print("\nGuardando resumen de resultados...")
summary = {
    'Dataset': ['Original (Test)', 'Sintético'],
    'Samples': [len(y_test_true), len(y_synthetic_true)],
    'RMSE': [f'{rmse_test:.4f}', f'{rmse_synthetic:.4f}'],
    'MAE': [f'{mae_test:.4f}', f'{mae_synthetic:.4f}'],
    'R²': [f'{r2_test:.4f}', f'{r2_synthetic:.4f}'],
}

summary_df = pd.DataFrame(summary)
summary_df.to_csv(RESULTS_DIR / 'resumen_resultados_sintetico.csv', index=False)
print(f"Resumen guardado en: {RESULTS_DIR / 'resumen_resultados_sintetico.csv'}")
print("\n" + "="*60)
print("RESUMEN DE RESULTADOS")
print("="*60)
print(summary_df.to_string(index=False))
print("="*60)

print("\n✓ ¡Proceso completado exitosamente!")
print(f"\nArchivos generados en: {RESULTS_DIR}")
print("  - data_sintetico.csv (Dataset sintético)")
print("  - ta_pred_vs_actual.png (Predicción vs Real - Original)")
print("  - ta_pred_vs_actual_sintetico.png (Predicción vs Real - Sintético)")
print("  - ta_residuals.png (Residuos - Original)")
print("  - ta_residuals_sintetico.png (Residuos - Sintético)")
print("  - feature_importance_sintetico.png (Importancia de características)")
print("  - comparacion_distribuciones_sintetico.png (Comparación de distribuciones)")
print("  - error_vs_actual_sintetico.png (Error absoluto vs valor real)")
print("  - xgboost_model_sintetico.json (Modelo entrenado)")
print("  - resumen_resultados_sintetico.csv (Resumen de métricas)")
