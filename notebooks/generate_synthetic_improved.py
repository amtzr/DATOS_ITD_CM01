"""
Script mejorado para generar un dataset sintético realista
considerando correlaciones entre variables meteorológicas.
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
from scipy.stats import multivariate_normal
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
print(f"Columnas: {df_original.columns.tolist()}")

# Generar dataset sintético más realista usando la matriz de correlaciones
print("\nGenerando dataset sintético con correlaciones realistas...")
np.random.seed(42)

n_samples = 1000

# Calcular matriz de covarianza del dataset original
# Usaremos distribución multivariada normal
mean_original = df_original.mean().values
cov_original = df_original.cov().values

# Generar datos sintéticos usando distribución multivariada normal
synthetic_data_array = np.random.multivariate_normal(
    mean_original, 
    cov_original, 
    n_samples
)

df_synthetic = pd.DataFrame(
    synthetic_data_array,
    columns=['Ta', 'Hra', 'Pb', 'Vv', 'Dv']
)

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
print(f"✓ Dataset sintético guardado en: {synthetic_path}")
print(f"Dataset sintético: {df_synthetic.shape}")

print("\nEstadísticas del dataset sintético:")
print(df_synthetic.describe())

print("\nCorrelaciones - Dataset Original:")
print(df_original.corr())

print("\nCorrelaciones - Dataset Sintético:")
print(df_synthetic.corr())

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

# División de datos: 70% entrenamiento, 30% prueba
X_train, X_test, y_train, y_test = train_test_split(
    X_original_norm, y_original_norm, test_size=0.3, random_state=42
)

X_train_synth, X_test_synth, y_train_synth, y_test_synth = train_test_split(
    X_synthetic_norm, y_synthetic_norm, test_size=0.3, random_state=42
)

# Entrenar modelo en dataset original
print("\nEntrenando modelo XGBoost en dataset original...")
model_original = xgb.XGBRegressor(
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
model_original.fit(X_train, y_train, verbose=False)
print("✓ Modelo en dataset original entrenado.")

# Entrenar modelo en dataset sintético
print("\nEntrenando modelo XGBoost en dataset sintético...")
model_synthetic = xgb.XGBRegressor(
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
model_synthetic.fit(X_train_synth, y_train_synth, verbose=False)
print("✓ Modelo en dataset sintético entrenado.")

# Hacer predicciones
print("\nHaciendo predicciones...")
# Predicciones con modelo original
y_test_pred_orig = model_original.predict(X_test)
y_synthetic_pred_orig = model_original.predict(X_synthetic_norm)

# Predicciones con modelo sintético
y_test_pred_synth = model_synthetic.predict(X_test)
y_synthetic_pred_synth = model_synthetic.predict(X_synthetic_norm)

# Desnormalizar predicciones
y_test_true = transformer_y.inverse_transform(y_test.reshape(-1, 1)).ravel()
y_test_pred_orig_denorm = transformer_y.inverse_transform(y_test_pred_orig.reshape(-1, 1)).ravel()
y_test_pred_synth_denorm = transformer_y.inverse_transform(y_test_pred_synth.reshape(-1, 1)).ravel()

y_synthetic_true = transformer_y.inverse_transform(y_synthetic_norm.reshape(-1, 1)).ravel()
y_synthetic_pred_orig_denorm = transformer_y.inverse_transform(y_synthetic_pred_orig.reshape(-1, 1)).ravel()
y_synthetic_pred_synth_denorm = transformer_y.inverse_transform(y_synthetic_pred_synth.reshape(-1, 1)).ravel()

# Calcular métricas
print("\nCalculando métricas...")
rmse_test_orig = np.sqrt(mean_squared_error(y_test_true, y_test_pred_orig_denorm))
mae_test_orig = mean_absolute_error(y_test_true, y_test_pred_orig_denorm)
r2_test_orig = r2_score(y_test_true, y_test_pred_orig_denorm)

rmse_synthetic_orig = np.sqrt(mean_squared_error(y_synthetic_true, y_synthetic_pred_orig_denorm))
mae_synthetic_orig = mean_absolute_error(y_synthetic_true, y_synthetic_pred_orig_denorm)
r2_synthetic_orig = r2_score(y_synthetic_true, y_synthetic_pred_orig_denorm)

rmse_synthetic_synth = np.sqrt(mean_squared_error(y_synthetic_true, y_synthetic_pred_synth_denorm))
mae_synthetic_synth = mean_absolute_error(y_synthetic_true, y_synthetic_pred_synth_denorm)
r2_synthetic_synth = r2_score(y_synthetic_true, y_synthetic_pred_synth_denorm)

print(f"\n{'='*70}")
print(f"MÉTRICAS DE EVALUACIÓN")
print(f"{'='*70}")

print(f"\n1. Modelo Original - Dataset Original (Prueba):")
print(f"   RMSE: {rmse_test_orig:.4f}°C")
print(f"   MAE:  {mae_test_orig:.4f}°C")
print(f"   R²:   {r2_test_orig:.4f}")

print(f"\n2. Modelo Original - Dataset Sintético:")
print(f"   RMSE: {rmse_synthetic_orig:.4f}°C")
print(f"   MAE:  {mae_synthetic_orig:.4f}°C")
print(f"   R²:   {r2_synthetic_orig:.4f}")

print(f"\n3. Modelo Sintético - Dataset Sintético:")
print(f"   RMSE: {rmse_synthetic_synth:.4f}°C")
print(f"   MAE:  {mae_synthetic_synth:.4f}°C")
print(f"   R²:   {r2_synthetic_synth:.4f}")

# Generar gráficas
print(f"\n{'='*70}")
print("Generando gráficas...")
print(f"{'='*70}")
sns.set(style='whitegrid', context='talk', palette='husl')

# 1. Predicciones vs Reales (Modelo Original - Dataset Original)
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(y_test_true, y_test_pred_orig_denorm, s=60, alpha=0.7, 
           color='#2a9d8f', edgecolor='white', linewidth=0.5)
ax.plot([y_test_true.min(), y_test_true.max()], 
        [y_test_true.min(), y_test_true.max()], 
        ls='--', color='red', linewidth=2, label='Predicción Perfecta')
ax.set_xlabel('Temperatura Real (°C)', fontsize=12, fontweight='bold')
ax.set_ylabel('Temperatura Predicha (°C)', fontsize=12, fontweight='bold')
ax.set_title(f'Predicción vs Real - Dataset Original\nRMSE: {rmse_test_orig:.4f}°C | R²: {r2_test_orig:.4f}', 
             fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_pred_vs_actual.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ ta_pred_vs_actual.png")

# 2. Predicciones vs Reales (Modelo Original - Dataset Sintético)
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(y_synthetic_true, y_synthetic_pred_orig_denorm, s=60, alpha=0.7, 
           color='#e76f51', edgecolor='white', linewidth=0.5)
ax.plot([y_synthetic_true.min(), y_synthetic_true.max()], 
        [y_synthetic_true.min(), y_synthetic_true.max()], 
        ls='--', color='red', linewidth=2, label='Predicción Perfecta')
ax.set_xlabel('Temperatura Real (°C)', fontsize=12, fontweight='bold')
ax.set_ylabel('Temperatura Predicha (°C)', fontsize=12, fontweight='bold')
ax.set_title(f'Predicción vs Real - Dataset Sintético (Modelo Original)\nRMSE: {rmse_synthetic_orig:.4f}°C | R²: {r2_synthetic_orig:.4f}', 
             fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_pred_vs_actual_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ ta_pred_vs_actual_sintetico.png")

# 3. Residuos (Dataset Original)
residuals_test = y_test_true - y_test_pred_orig_denorm
fig, ax = plt.subplots(figsize=(10, 7))
sns.histplot(residuals_test, kde=True, ax=ax, color='#2a9d8f', 
             edgecolor='white', bins=30, alpha=0.7)
ax.axvline(residuals_test.mean(), color='red', linestyle='--', 
           linewidth=2.5, label=f'Media: {residuals_test.mean():.4f}°C')
ax.axvline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)
ax.set_xlabel('Residuo (Real - Predicho) [°C]', fontsize=12, fontweight='bold')
ax.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
ax.set_title('Distribución de Residuos - Dataset Original', fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_residuals.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ ta_residuals.png")

# 4. Residuos (Dataset Sintético)
residuals_synthetic = y_synthetic_true - y_synthetic_pred_orig_denorm
fig, ax = plt.subplots(figsize=(10, 7))
sns.histplot(residuals_synthetic, kde=True, ax=ax, color='#e76f51', 
             edgecolor='white', bins=30, alpha=0.7)
ax.axvline(residuals_synthetic.mean(), color='red', linestyle='--', 
           linewidth=2.5, label=f'Media: {residuals_synthetic.mean():.4f}°C')
ax.axvline(0, color='black', linestyle='-', linewidth=1.5, alpha=0.5)
ax.set_xlabel('Residuo (Real - Predicho) [°C]', fontsize=12, fontweight='bold')
ax.set_ylabel('Frecuencia', fontsize=12, fontweight='bold')
ax.set_title('Distribución de Residuos - Dataset Sintético', fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'ta_residuals_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ ta_residuals_sintetico.png")

# 5. Feature Importance (Modelo Original)
fig, ax = plt.subplots(figsize=(10, 6))
feature_importance = model_original.feature_importances_
features = ['Hra', 'Pb', 'Vv', 'Dv']
sorted_idx = np.argsort(feature_importance)[::-1]
colors_feat = ['#264653', '#2a9d8f', '#e76f51', '#f4a261']
colors_sorted = [colors_feat[i] for i in sorted_idx]
bars = ax.barh(range(len(features)), feature_importance[sorted_idx], color=colors_sorted, edgecolor='white', linewidth=1.5)
ax.set_yticks(range(len(features)))
ax.set_yticklabels([features[i] for i in sorted_idx], fontsize=11)
ax.set_xlabel('Importancia Relativa', fontsize=12, fontweight='bold')
ax.set_title('Importancia de Características (Feature Importance)', fontsize=13, fontweight='bold', pad=15)
ax.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
            f'{width:.4f}', ha='left', va='center', fontsize=11, fontweight='bold')
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'feature_importance_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ feature_importance_sintetico.png")

# 6. Comparación de distribuciones
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
axes = axes.flatten()

for idx, col in enumerate(['Ta', 'Hra', 'Pb', 'Vv', 'Dv']):
    ax = axes[idx]
    ax.hist(df_original[col], bins=30, alpha=0.6, label='Original', 
            color='#2a9d8f', edgecolor='white', linewidth=1)
    ax.hist(df_synthetic[col], bins=30, alpha=0.6, label='Sintético', 
            color='#e76f51', edgecolor='white', linewidth=1)
    ax.set_xlabel(col, fontsize=11, fontweight='bold')
    ax.set_ylabel('Frecuencia', fontsize=11, fontweight='bold')
    ax.set_title(f'Distribución: {col}', fontsize=12, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

axes[-1].remove()
fig.suptitle('Comparación de Distribuciones: Original vs Sintético', 
             fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'comparacion_distribuciones_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ comparacion_distribuciones_sintetico.png")

# 7. Error Absoluto vs Valor Real (Dataset Sintético)
errors_synthetic = np.abs(residuals_synthetic)
fig, ax = plt.subplots(figsize=(10, 7))
ax.scatter(y_synthetic_true, errors_synthetic, s=60, alpha=0.7, 
           color='#e76f51', edgecolor='white', linewidth=0.5)
ax.axhline(errors_synthetic.mean(), color='red', linestyle='--', linewidth=2.5, 
           label=f'Error Promedio: {errors_synthetic.mean():.4f}°C')
ax.set_xlabel('Temperatura Real (°C)', fontsize=12, fontweight='bold')
ax.set_ylabel('Error Absoluto (°C)', fontsize=12, fontweight='bold')
ax.set_title('Error Absoluto vs Temperatura Real - Dataset Sintético', fontsize=13, fontweight='bold', pad=15)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'error_vs_actual_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ error_vs_actual_sintetico.png")

# 8. Matriz de Correlaciones Comparativa
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# Original
corr_original = df_original.corr()
sns.heatmap(corr_original, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            ax=axes[0], cbar_kws={'label': 'Correlación'}, square=True,
            linewidths=1, linecolor='white')
axes[0].set_title('Matriz de Correlaciones - Dataset Original', fontsize=12, fontweight='bold', pad=10)

# Sintético
corr_synthetic = df_synthetic.corr()
sns.heatmap(corr_synthetic, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            ax=axes[1], cbar_kws={'label': 'Correlación'}, square=True,
            linewidths=1, linecolor='white')
axes[1].set_title('Matriz de Correlaciones - Dataset Sintético', fontsize=12, fontweight='bold', pad=10)

fig.suptitle('Comparación de Correlaciones', fontsize=14, fontweight='bold', y=1.00)
fig.tight_layout()
fig.savefig(RESULTS_DIR / 'matriz_correlaciones_sintetico.png', dpi=200, bbox_inches='tight')
plt.close(fig)
print("✓ matriz_correlaciones_sintetico.png")

# Guardar modelos
print("\nGuardando modelos...")
model_original.save_model(RESULTS_DIR / 'xgboost_model_original.json')
model_synthetic.save_model(RESULTS_DIR / 'xgboost_model_sintetico.json')
print(f"✓ Modelos guardados")

# Guardar resumen de resultados
print("\nGuardando resumen...")
summary = {
    'Modelo / Dataset': [
        'Modelo Original → Dataset Original (Test)',
        'Modelo Original → Dataset Sintético',
        'Modelo Sintético → Dataset Sintético'
    ],
    'Muestras': [len(y_test_true), len(y_synthetic_true), len(y_synthetic_true)],
    'RMSE (°C)': [f'{rmse_test_orig:.4f}', f'{rmse_synthetic_orig:.4f}', f'{rmse_synthetic_synth:.4f}'],
    'MAE (°C)': [f'{mae_test_orig:.4f}', f'{mae_synthetic_orig:.4f}', f'{mae_synthetic_synth:.4f}'],
    'R²': [f'{r2_test_orig:.4f}', f'{r2_synthetic_orig:.4f}', f'{r2_synthetic_synth:.4f}'],
}

summary_df = pd.DataFrame(summary)
summary_df.to_csv(RESULTS_DIR / 'resumen_resultados_sintetico.csv', index=False)

# Guardar dataset sintético en DATA
print("\n" + "="*70)
print("RESUMEN FINAL")
print("="*70)
print(summary_df.to_string(index=False))
print("="*70)

print("\n✓ ¡Proceso completado exitosamente!")
print(f"\nArchivos generados en: {RESULTS_DIR}")
print("  📊 Gráficas PNG:")
print("     - ta_pred_vs_actual.png")
print("     - ta_pred_vs_actual_sintetico.png")
print("     - ta_residuals.png")
print("     - ta_residuals_sintetico.png")
print("     - feature_importance_sintetico.png")
print("     - comparacion_distribuciones_sintetico.png")
print("     - error_vs_actual_sintetico.png")
print("     - matriz_correlaciones_sintetico.png")
print("  📁 Archivos de datos:")
print(f"     - {DATA_DIR / 'data_sintetico.csv'}")
print("  🤖 Modelos:")
print("     - xgboost_model_original.json")
print("     - xgboost_model_sintetico.json")
print("  📋 Reportes:")
print("     - resumen_resultados_sintetico.csv")
