from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import MinMaxScaler


def load_dataset(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    required_columns = ['Ta', 'Hra', 'Pb', 'Vv', 'Dv']
    df = df.loc[:, required_columns].copy()
    df = df.dropna()
    return df


def normalize_data(df: pd.DataFrame):
    transformer_X = MinMaxScaler(feature_range=(-1, 1))
    transformer_y = MinMaxScaler(feature_range=(-1, 1))

    X = df[['Hra', 'Pb', 'Vv', 'Dv']].values
    y = df[['Ta']].values

    X_normalized = transformer_X.fit_transform(X)
    y_normalized = transformer_y.fit_transform(y).ravel()
    return X_normalized, y_normalized, transformer_X, transformer_y


def build_model(random_state: int = 42) -> xgb.XGBRegressor:
    # Default model; booster will be hyperparameter-searched (gbtree or dart)
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        eval_metric='rmse',
        random_state=random_state,
        n_jobs=-1,
        verbosity=0,
    )
    return model


def tune_model(X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42):
    param_distributions = {
        'n_estimators': [100, 200, 300, 400, 500],
        'learning_rate': [0.01, 0.03, 0.05, 0.07, 0.1],
        'max_depth': [3, 4, 5, 6, 7],
        'subsample': [0.4, 0.5, 0.6, 0.7, 0.8],
        'colsample_bytree': [0.4, 0.5, 0.6, 0.7, 0.8],
        'gamma': [0, 0.5, 1, 2],
        'reg_alpha': [0.1, 0.5, 1.0, 2.0, 5.0],
        'reg_lambda': [1.0, 2.0, 3.0, 5.0, 10.0],
        # DART-specific dropout params
        'rate_drop': [0.0, 0.05, 0.1, 0.2, 0.3],
        'skip_drop': [0.0, 0.1, 0.3, 0.5],
        # allow searching booster type
        'booster': ['gbtree', 'dart'],
    }
    search = RandomizedSearchCV(
        estimator=build_model(random_state=random_state),
        param_distributions=param_distributions,
        n_iter=50,
        scoring='neg_mean_squared_error',
        cv=5,
        verbose=1,
        random_state=random_state,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    best_rmse = np.sqrt(-search.best_score_)
    return search.best_estimator_, search.best_params_, best_rmse


def plot_results(results_dir: Path, y_true: pd.Series, y_pred: pd.Series) -> None:
    sns.set(style='whitegrid', context='talk')

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(x=y_true, y=y_pred, ax=ax, s=40, color='#2a9d8f', edgecolor='w')
    ax.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], ls='--', color='gray')
    ax.set_title('Predicción vs Real (Ta)')
    ax.set_xlabel('Ta real')
    ax.set_ylabel('Ta predicha')
    fig.tight_layout()
    fig_path = results_dir / 'ta_pred_vs_actual.png'
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    residuals = y_true - y_pred
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(residuals, kde=True, ax=ax, color='#e76f51', edgecolor='w')
    ax.set_title('Distribución de residuos (Ta)')
    ax.set_xlabel('Residuo (Ta real - Ta predicha)')
    ax.set_ylabel('Frecuencia')
    fig.tight_layout()
    res_path = results_dir / 'ta_residuals.png'
    fig.savefig(res_path, dpi=200)
    plt.close(fig)


def plot_training_history(results_dir: Path, evals_result: dict) -> None:
    sns.set(style='whitegrid', context='talk')

    train_rmse = evals_result['validation_0']['rmse']
    valid_rmse = evals_result['validation_1']['rmse']
    epochs = range(1, len(train_rmse) + 1)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, train_rmse, label='Train Loss', marker='o', color='#2a9d8f')
    ax.plot(epochs, valid_rmse, label='Validation Loss', marker='o', color='#e76f51')
    ax.set_title('Loss vs Epoch (Train y Validation)')
    ax.set_xlabel('Época')
    ax.set_ylabel('Loss (RMSE)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    history_path = results_dir / 'ta_loss_vs_epoch.png'
    fig.savefig(history_path, dpi=200)
    plt.close(fig)


def train_with_early_stopping(model: xgb.XGBRegressor, X_train: np.ndarray, y_train: np.ndarray,
                               X_val: np.ndarray, y_val: np.ndarray,
                               patience: int = 20) -> tuple:
    """Implementa early stopping manualmente reduciendo n_estimators dinámicamente."""
    best_model = None
    best_val_loss = float('inf')
    patience_counter = 0
    train_losses = []
    val_losses = []
    
    for n_est in range(50, model.n_estimators + 1, 50):
        model.set_params(n_estimators=n_est, warm_start=False)
        model.fit(X_train, y_train, verbose=False)
        
        train_pred = model.predict(X_train)
        val_pred = model.predict(X_val)
        
        train_loss = np.sqrt(mean_squared_error(y_train, train_pred))
        val_loss = np.sqrt(mean_squared_error(y_val, val_pred))
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model = xgb.XGBRegressor(**model.get_params())
            best_model.fit(X_train, y_train, verbose=False)
            patience_counter = 0
        else:
            patience_counter += 1
        
        if patience_counter >= patience // 50:
            print(f'Early stopping en {n_est} estimators: sin mejora.')
            break
    
    return best_model, {'validation_0': {'rmse': train_losses}, 'validation_1': {'rmse': val_losses}}


def main() -> None:
    root_dir = Path(__file__).resolve().parent.parent
    data_path = root_dir / 'DATA' / 'datos_ITD_CURADO.csv'
    results_dir = root_dir / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    X_normalized, y_normalized, transformer_X, transformer_y = normalize_data(df)

    X_train, X_external, y_train, y_external = train_test_split(
        X_normalized, y_normalized, test_size=0.20, random_state=42
    )

    best_model, best_params, cv_rmse = tune_model(X_train, y_train, random_state=42)
    print('Mejores parámetros encontrados (5-fold CV sobre el conjunto de entrenamiento):')
    for key, value in best_params.items():
        print(f'  {key}: {value}')
    print(f'RMSE CV (5 folds): {cv_rmse:.4f}')

    best_model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_external, y_external)],
        verbose=False,
    )

    evals_result = best_model.evals_result()
    plot_training_history(results_dir, evals_result)

    y_pred = best_model.predict(X_external)
    y_test_orig = transformer_y.inverse_transform(y_external.reshape(-1, 1)).ravel()
    y_pred_orig = transformer_y.inverse_transform(y_pred.reshape(-1, 1)).ravel()

    mse = mean_squared_error(y_test_orig, y_pred_orig)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test_orig, y_pred_orig)

    print('\nResultados finales del modelo XGBoost para Ta')
    print('-------------------------------------')
    print(f'RMSE validación externa: {rmse:.4f}')
    print(f'R2 validación externa:   {r2:.4f}')

    plot_results(results_dir, pd.Series(y_test_orig, name='Ta_real'), pd.Series(y_pred_orig, name='Ta_pred'))

    model_path = results_dir / 'ta_xgboost_model.json'
    best_model.save_model(str(model_path))
    print(f'Gráficos guardados en: {results_dir}')
    print(f'Modelo guardado en: {model_path}')


if __name__ == '__main__':
    main()
