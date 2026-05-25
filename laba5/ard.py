import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.linear_model import ARDRegression
from sklearn.metrics import mean_absolute_error, r2_score, median_absolute_error
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler

df = pd.read_csv('ml_moscow_flats.csv', sep=',')

print(df.head(10))

moscow_center_coordinates = [55.7558, 37.6173]

R = 6371000

lat1 = np.radians(df["latitude"].to_numpy())
lon1 = np.radians(df["longitude"].to_numpy())
lat2 = np.radians(moscow_center_coordinates[0])
lon2 = np.radians(moscow_center_coordinates[1])

dlat = lat2 - lat1
dlon = lon2 - lon1

a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
distance_m = R * c

df['distance_to_center_m'] = distance_m
df['distance_to_center_m'] = df['distance_to_center_m'].round(0)

labelencoder = LabelEncoder()
standartscaler = StandardScaler()
df['wallsMaterial'] = labelencoder.fit_transform(df['wallsMaterial'])
to_scale = ['floorNumber', 'floorsTotal', 'totalArea', 'kitchenArea', 'distance_to_center_m', 'wallsMaterial']
df[to_scale] = standartscaler.fit_transform(df[to_scale])

print(df.head(10))

y = df['price']

features = [
    'wallsMaterial',
    'floorNumber',
    'floorsTotal',
    'totalArea',
    'kitchenArea',
    'distance_to_center_m',
]

X = df[features]

X_train, X_valid, y_train, y_valid = train_test_split(X, y, test_size=0.3, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_valid_scaled = scaler.transform(X_valid)

le = LabelEncoder()
X_train['wallsMaterial'] = le.fit_transform(X_train['wallsMaterial'])
X_valid['wallsMaterial'] = le.transform(X_valid['wallsMaterial'])

param_grid_simplified = {
    "alpha_1": [1e-6, 1e-4, 1e-2],
    "alpha_2": [1e-6, 1e-4, 1e-2],
    "lambda_1": [1e-6, 1e-4, 1e-2],
    "lambda_2": [1e-6, 1e-4, 1e-2],
    "threshold_lambda": [1e4, 1e5],
    "fit_intercept": [True]
}

grid = GridSearchCV(
    estimator=ARDRegression(),
    param_grid=param_grid_simplified,
    scoring="neg_mean_squared_error",
    cv=5,
    n_jobs=-1
)

print("Обучение ARDRegression...")
grid.fit(X_train, y_train)

best_model = grid.best_estimator_
valid_pred = best_model.predict(X_valid).round(0)

print(f'\nЛучшие параметры: {grid.best_params_}')
print(f'Лучший MSE: {-grid.best_score_:.2f}')

print('\nПервые предсказания для test:')
print(valid_pred[:10])


def mean_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / y_true)) * 100


def median_absolute_percentage_error(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return np.median(np.abs((y_true - y_pred) / y_true)) * 100


def print_metrics(prediction, val_y):
    val_mae = mean_absolute_error(val_y, prediction)
    median_AE = median_absolute_error(val_y, prediction)
    r2 = r2_score(val_y, prediction)

    print('')
    print('=' * 60)
    print('МЕТРИКИ МОДЕЛИ ARDRegression')
    print('=' * 60)
    print('R\u00b2: {:.4f}'.format(r2))
    print('Средняя абсолютная ошибка (MAE): {:.2f} руб.'.format(val_mae))
    print('Медианная абсолютная ошибка: {:.2f} руб.'.format(median_AE))
    print('')
    print('MAPE: {:.3f} %'.format(mean_absolute_percentage_error(val_y, prediction)))
    print('MedAPE: {:.3f} %'.format(median_absolute_percentage_error(val_y, prediction)))

    print('')
    print('-' * 60)
    print('ПАРАМЕТРЫ МОДЕЛИ')
    print('-' * 60)

    # Дополнительная информация от ARDRegression
    if hasattr(best_model, 'alpha_'):
        print(f'Оцененный параметр alpha: {best_model.alpha_:.6e}')

    if hasattr(best_model, 'lambda_'):
        # lambda_ - это массив, поэтому выводим его статистику
        lambda_arr = best_model.lambda_
        if len(lambda_arr) == 1:
            print(f'Оцененный параметр lambda: {lambda_arr[0]:.6e}')
        else:
            print(f'Оцененный параметр lambda: массив из {len(lambda_arr)} значений')
            print(f'  - min: {np.min(lambda_arr):.6e}')
            print(f'  - max: {np.max(lambda_arr):.6e}')
            print(f'  - mean: {np.mean(lambda_arr):.6e}')

    if hasattr(best_model, 'coef_'):
        non_zero = np.sum(np.abs(best_model.coef_) > 1e-6)
        total = len(best_model.coef_)
        print(f'Количество ненулевых коэффициентов: {non_zero} из {total} ({100 * non_zero / total:.1f}%)')

        # Вывод значений коэффициентов
        print('\nКоэффициенты признаков:')
        for feat, coef in zip(features, best_model.coef_):
            print(f'  {feat:25s}: {coef:10.6f}')


print_metrics(valid_pred, y_valid)

# Визуализация коэффициентов (важно для ARDRegression)
if hasattr(best_model, 'coef_'):
    plt.figure(figsize=(10, 5))
    coef_df = pd.DataFrame({
        'feature': features,
        'coefficient': best_model.coef_
    })
    coef_df = coef_df.sort_values('coefficient', key=abs, ascending=False)

    plt.barh(coef_df['feature'], coef_df['coefficient'])
    plt.xlabel('Коэффициент')
    plt.title('Коэффициенты признаков')
    plt.axvline(0, color='red', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.show()

plt.figure(figsize=(6, 5))
plt.scatter(y_valid, valid_pred, alpha=0.4, color='steelblue')
mn = min(y_valid.min(), valid_pred.min())
mx = max(y_valid.max(), valid_pred.max())
plt.plot([mn, mx], [mn, mx], 'r--', label='Идеал: y=x')
plt.xscale('log')
plt.yscale('log')
plt.xlabel('Настоящая цена')
plt.ylabel('Предсказанная цена')
plt.title('Факт vs предсказание (log-log)')
plt.legend()
plt.tight_layout()
plt.show()

residuals = y_valid - valid_pred
plt.figure(figsize=(6, 4))
plt.scatter(valid_pred, residuals, alpha=0.35)
plt.axhline(0, color='red', linestyle='--')
plt.xlabel('Предсказанная цена')
plt.ylabel('Остаток (y_true - y_pred)')
plt.title('График остатков')
plt.tight_layout()
plt.show()