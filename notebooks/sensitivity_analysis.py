from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'DATA'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

# Cargar datos originales
DATA_PATH = DATA_DIR / 'datos_ITD_CURADO.csv'
cols = ['Ta', 'Hra', 'Pb', 'Vv', 'Dv']
df = pd.read_csv(DATA_PATH)
df = df.loc[:, cols].dropna()

# Normalización
scaler_X = MinMaxScaler(feature_range=(-1, 1))
scaler_y = MinMaxScaler(feature_range=(-1, 1))
X = scaler_X.fit_transform(df[['Hra', 'Pb', 'Vv', 'Dv']].values)
y = scaler_y.fit_transform(df[['Ta']].values).ravel()

# Modelo XGBoost entrenado con todos los datos originales para análisis de sensibilidad
model = xgb.XGBRegressor(
    objective='reg:squarederror',
    eval_metric='rmse',
    n_estimators=500,
    learning_rate=0.05,
    max_depth=5,
    subsample=0.7,
    colsample_bytree=0.7,
    random_state=42,
    verbosity=0,
    n_jobs=-1,
)
model.fit(X, y, verbose=False)

# Variables de entrada
feature_names = ['Hra', 'Pb', 'Vv', 'Dv']
feature_min = df[feature_names].min()
feature_max = df[feature_names].max()
feature_mean = df[feature_names].mean()
feature_std = df[feature_names].std()

# Baseline en valores medios de las variables
baseline_raw = feature_mean.values.reshape(1, -1)

# Sensitivity analysis
results = []
variations = np.linspace(0.0, 1.0, 51)

for i, feature in enumerate(feature_names):
    feature_range = np.linspace(feature_min[feature], feature_max[feature], 101)
    X_base = np.tile(baseline_raw, (feature_range.shape[0], 1))
    X_base[:, i] = feature_range
    X_base_norm = scaler_X.transform(X_base)
    y_pred_norm = model.predict(X_base_norm)
    y_pred = scaler_y.inverse_transform(y_pred_norm.reshape(-1, 1)).ravel()

    delta_feature = np.diff(feature_range)
    delta_prediction = np.diff(y_pred)
    slope = delta_prediction / delta_feature
    mean_slope = np.mean(slope)
    abs_mean_slope = np.mean(np.abs(slope))
    max_slope = np.max(np.abs(slope))
    normalized_sensitivity = abs_mean_slope * feature_std[feature] / df['Ta'].std()

    results.append({
        'feature': feature,
        'mean_slope': mean_slope,
        'abs_mean_slope': abs_mean_slope,
        'max_abs_slope': max_slope,
        'normalized_sensitivity': normalized_sensitivity,
        'feature_std': feature_std[feature],
    })

    # Plot predicted Ta vs feature value
    plt.figure(figsize=(10, 6))
    sns.lineplot(x=feature_range, y=y_pred, color='#2a9d8f', linewidth=2.5)
    plt.xlabel(f'{feature}', fontsize=12)
    plt.ylabel('Predicción Ta (°C)', fontsize=12)
    plt.title(f'Sensibilidad de Ta frente a perturbaciones en {feature}', fontsize=14)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'sensitivity_Ta_vs_{feature}.png', dpi=200)
    plt.close()

    # Plot slope vs feature value
    plt.figure(figsize=(10, 6))
    plt.plot(feature_range[1:], slope, color='#e76f51', linewidth=2.5)
    plt.xlabel(f'{feature}', fontsize=12)
    plt.ylabel('Cambio de Ta por unidad de variable', fontsize=12)
    plt.title(f'Pendiente local de Ta respecto a {feature}', fontsize=14)
    plt.axhline(0, color='gray', linestyle='--', linewidth=1.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / f'sensitivity_slope_{feature}.png', dpi=200)
    plt.close()

# Guardar resumen
summary = pd.DataFrame(results)
summary = summary[['feature', 'feature_std', 'abs_mean_slope', 'max_abs_slope', 'normalized_sensitivity']]
summary.columns = ['feature', 'feature_std', 'mean_abs_slope', 'max_abs_slope', 'normalized_sensitivity']
summary.to_csv(RESULTS_DIR / 'sensitivity_analysis_summary.csv', index=False)

# Guardar gráfico comparativo de sensibilidad
plt.figure(figsize=(10, 6))
bar = plt.bar(summary['feature'], summary['normalized_sensitivity'], color=['#264653', '#2a9d8f', '#e76f51', '#f4a261'])
plt.xlabel('Variable de entrada', fontsize=12)
plt.ylabel('Sensibilidad normalizada', fontsize=12)
plt.title('Sensibilidad de Ta frente a perturbaciones individuales en cada input', fontsize=14)
for rect in bar:
    height = rect.get_height()
    plt.text(rect.get_x() + rect.get_width() / 2, height + 0.002, f'{height:.4f}', ha='center', va='bottom', fontsize=11)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'sensitivity_summary.png', dpi=200)
plt.close()

print('Análisis de sensibilidad completado.')
print(f'Se generaron {len(feature_names)*2 + 1} gráficas en {RESULTS_DIR}.')
print(f'Resumen guardado en {RESULTS_DIR / "sensitivity_analysis_summary.csv"}.')
