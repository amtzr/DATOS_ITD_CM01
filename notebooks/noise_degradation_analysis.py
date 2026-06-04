from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / 'DATA'
RESULTS_DIR = BASE_DIR / 'results'
RESULTS_DIR.mkdir(exist_ok=True)

DATA_PATH = DATA_DIR / 'datos_ITD_CURADO.csv'
cols = ['Ta', 'Hra', 'Pb', 'Vv', 'Dv']
df = pd.read_csv(DATA_PATH).loc[:, cols].dropna()

scaler_X = MinMaxScaler(feature_range=(-1, 1))
scaler_y = MinMaxScaler(feature_range=(-1, 1))
X_raw = df[['Hra', 'Pb', 'Vv', 'Dv']].values
y_raw = df['Ta'].values
X = scaler_X.fit_transform(X_raw)
y = scaler_y.fit_transform(y_raw.reshape(-1, 1)).ravel()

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

feature_names = ['Hra', 'Pb', 'Vv', 'Dv']
feature_std = df[feature_names].std()
noise_factors = np.linspace(0.0, 0.6, 13)
repeats = 20

all_results = []

for noise_factor in noise_factors:
    rmses = []
    r2s = []
    maes = []
    for _ in range(repeats):
        noise = np.random.normal(loc=0.0, scale=noise_factor * feature_std.values, size=X_raw.shape)
        X_noisy_raw = X_raw + noise
        X_noisy_scaled = scaler_X.transform(X_noisy_raw)
        y_pred_norm = model.predict(X_noisy_scaled)
        y_pred = scaler_y.inverse_transform(y_pred_norm.reshape(-1, 1)).ravel()
        rmses.append(np.sqrt(mean_squared_error(y_raw, y_pred)))
        r2s.append(r2_score(y_raw, y_pred))
        maes.append(mean_absolute_error(y_raw, y_pred))
    all_results.append({
        'noise_factor': noise_factor,
        'mode': 'all_features',
        'rmse_mean': np.mean(rmses),
        'rmse_std': np.std(rmses),
        'r2_mean': np.mean(r2s),
        'r2_std': np.std(r2s),
        'mae_mean': np.mean(maes),
        'mae_std': np.std(maes),
    })

for feature in feature_names:
    for noise_factor in noise_factors:
        rmses = []
        r2s = []
        maes = []
        for _ in range(repeats):
            noise = np.zeros_like(X_raw)
            sigma = noise_factor * feature_std[feature]
            noise[:, feature_names.index(feature)] = np.random.normal(loc=0.0, scale=sigma, size=X_raw.shape[0])
            X_noisy_raw = X_raw + noise
            X_noisy_scaled = scaler_X.transform(X_noisy_raw)
            y_pred_norm = model.predict(X_noisy_scaled)
            y_pred = scaler_y.inverse_transform(y_pred_norm.reshape(-1, 1)).ravel()
            rmses.append(np.sqrt(mean_squared_error(y_raw, y_pred)))
            r2s.append(r2_score(y_raw, y_pred))
            maes.append(mean_absolute_error(y_raw, y_pred))
        all_results.append({
            'noise_factor': noise_factor,
            'mode': feature,
            'rmse_mean': np.mean(rmses),
            'rmse_std': np.std(rmses),
            'r2_mean': np.mean(r2s),
            'r2_std': np.std(r2s),
            'mae_mean': np.mean(maes),
            'mae_std': np.std(maes),
        })

summary_df = pd.DataFrame(all_results)
summary_df.to_csv(RESULTS_DIR / 'noise_degradation_summary.csv', index=False)

sns.set(style='whitegrid', context='talk')

plt.figure(figsize=(10, 6))
subset = summary_df[summary_df['mode'] == 'all_features']
plt.plot(subset['noise_factor'], subset['rmse_mean'], marker='o', color='#e76f51', label='RMSE')
plt.fill_between(subset['noise_factor'], subset['rmse_mean'] - subset['rmse_std'], subset['rmse_mean'] + subset['rmse_std'], alpha=0.2, color='#e76f51')
plt.xlabel('Factor de ruido gaussiano (σ relativo a desviación estándar de la variable)', fontsize=12)
plt.ylabel('RMSE de Ta (°C)', fontsize=12)
plt.title('Degradación del rendimiento del modelo vs ruido gaussiano en todas las entradas', fontsize=14)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'noise_degradation_overall_rmse.png', dpi=200)
plt.close()

plt.figure(figsize=(10, 6))
plt.plot(subset['noise_factor'], subset['r2_mean'], marker='o', color='#264653', label='R²')
plt.fill_between(subset['noise_factor'], subset['r2_mean'] - subset['r2_std'], subset['r2_mean'] + subset['r2_std'], alpha=0.2, color='#264653')
plt.xlabel('Factor de ruido gaussiano (σ relativo a desviación estándar de la variable)', fontsize=12)
plt.ylabel('R²', fontsize=12)
plt.title('Degradación de R² del modelo vs ruido gaussiano en todas las entradas', fontsize=14)
plt.ylim(-1.0, 1.05)
plt.legend()
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'noise_degradation_overall_r2.png', dpi=200)
plt.close()

plt.figure(figsize=(12, 8))
for feature in feature_names:
    subset = summary_df[summary_df['mode'] == feature]
    plt.plot(subset['noise_factor'], subset['rmse_mean'], marker='o', label=feature)
plt.xlabel('Factor de ruido gaussiano (σ relativo a desviación estándar)', fontsize=12)
plt.ylabel('RMSE de Ta (°C)', fontsize=12)
plt.title('Degradación del RMSE de Ta por ruido gaussiano aplicado a cada variable', fontsize=14)
plt.legend(title='Variable')
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'noise_degradation_per_feature_rmse.png', dpi=200)
plt.close()

plt.figure(figsize=(12, 8))
for feature in feature_names:
    subset = summary_df[summary_df['mode'] == feature]
    plt.plot(subset['noise_factor'], subset['r2_mean'], marker='o', label=feature)
plt.xlabel('Factor de ruido gaussiano (σ relativo a desviación estándar)', fontsize=12)
plt.ylabel('R²', fontsize=12)
plt.title('Degradación de R² por ruido gaussiano aplicado a cada variable', fontsize=14)
plt.legend(title='Variable')
plt.ylim(-1.0, 1.05)
plt.tight_layout()
plt.savefig(RESULTS_DIR / 'noise_degradation_per_feature_r2.png', dpi=200)
plt.close()

print('Análisis de degradación por ruido gaussianó completado.')
print(f'Resultados guardados en {RESULTS_DIR / "noise_degradation_summary.csv"}.')
print('Gráficas guardadas en el folder results con prefijo noise_degradation_.')
