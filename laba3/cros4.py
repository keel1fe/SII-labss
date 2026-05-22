import numpy as np
import csv
import timeit
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

# Загрузка данных
data = []
with open("dataset4.csv", "r", encoding="utf-8") as file:
    reader = csv.reader(file)
    header = next(reader)

    for row in reader:
        if len(row) >= 4:
            data.append(row[:4])
data = np.array(data, dtype=str)

# Разделяем на признаки и целевую переменную
X = data[:, 1:3].astype(float)  # сладость и хруст
y = data[:, 3]  # класс

sc = StandardScaler()
X_scaled = sc.fit_transform(X)

# Модель
knn = KNeighborsClassifier()
knn_pipeline = make_pipeline(sc, knn)
param_grid = {
    'n_neighbors': [i for i in range(1,11)],
    'metric': ['euclidean']
}

grid_search = GridSearchCV(KNeighborsClassifier(), param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X, y)
print(f"Лучшая точность (GridSearchCV): {grid_search.best_score_:.4f}")

best_model = grid_search.best_estimator_

# Настройки кросс-валидации
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=12)

#оценка качества
start_time = timeit.default_timer()
cv_scores = cross_val_score(best_model, X_scaled, y, cv=skf, scoring='accuracy')
mean_accuracy = np.average(cv_scores)
cv_time = timeit.default_timer() - start_time

#print(f"Точность по каждому фолду: {cv_scores}")
print(f"Средняя точность: {mean_accuracy:.4f}")
print(f"Время кросс-валидации: {cv_time * 1000:.3f} ms")

#предсказания для матрицы ошибок
cv_predictions = cross_val_predict(knn, X_scaled, y, cv=skf)

# Отчёт и матрица ошибок на кросс-валидации
y_clean = [str(label) for label in y]
cv_predictions_clean = [str(label) for label in cv_predictions]

print("=" * 50)
cr = classification_report(y_clean, cv_predictions_clean)
print(f"Отчет классификации:\n{cr}")

cm = confusion_matrix(y_clean, cv_predictions_clean)
print(f"Матрица ошибок:\n{cm}")

# График матрицы ошибок
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    cbar=False,
    xticklabels=np.unique(y_clean),
    yticklabels=np.unique(y_clean),
)
plt.xlabel("Предсказанный класс")
plt.ylabel("Настоящий класс")
plt.title(f"Матрица ошибок")
plt.show()
