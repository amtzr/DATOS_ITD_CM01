from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_PATH = Path(__file__).parent.parent / 'DATA' / 'datos_ITD_CURADO.csv'
RESULTS_PATH = Path(__file__).parent.parent / 'results'
RESULTS_PATH.mkdir(exist_ok=True)
cols = ['Ta', 'Hra', 'Pb', 'Vv', 'Dv']
df = pd.read_csv(DATA_PATH)
df = df.loc[:, cols].dropna()

corr = df.corr()
print(corr.to_string())

sns.set(style='whitegrid', context='talk')
fig, ax = plt.subplots(figsize=(8, 6))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, linewidths=0.8, linecolor='white', ax=ax)
ax.set_title('Matriz de correlación - datos_ITD_CURADO.csv')
fig.tight_layout()
fig.savefig(RESULTS_PATH / 'matriz_correlacion.png', dpi=200)
plt.close(fig)
print(f"Gráfico guardado en: {RESULTS_PATH / 'matriz_correlacion.png'}")
