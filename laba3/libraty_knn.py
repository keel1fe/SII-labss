import numpy as np
import csv
import timeit
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# Загрузка данных
data = []
with open("dataset.csv", "r", encoding="utf-8") as file:
    reader = csv.reader(file)
    header = next(reader)

    for row in reader:
        if len(row) >= 4:
            data.append(row[:4])
data = np.array(data, dtype=str)

# Разделяем на признаки и целевую переменную
X = data[:, 1:3].astype(float)  # сладость и хруст
y = data[:, 3]  # класс

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=12, test_size=0.3)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

knn= KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train, y_train)

t0 = timeit.default_timer()
predictions = knn.predict(X_test)
pred_time_s = timeit.default_timer() - t0
print(f"Время предсказания: {pred_time_s * 1000:.3f} ms")

acc = np.mean(predictions == y_test)
print(f"Средняя точность:  {acc}")

# Преобразуем метки в обычные строки
y_test_clean = [str(label) for label in y_test]
y_pred_clean = [str(label) for label in predictions]

# строим отчёт и матрицу
cr = classification_report(y_test_clean, y_pred_clean)
print("================================")
print(f"Отчет классификации:\n  {cr}")

cm = confusion_matrix(y_test_clean, y_pred_clean)
print(f"Матрица Ошибок:\n {cm}")

# Вывод для проверки
print("Реальные метки (y_test):")
print(y_test_clean)
print("Предсказанные метки (y_pred):")
print(y_pred_clean)

# График
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    cbar=False,
    xticklabels=(np.unique(y_test_clean)),
    yticklabels=(np.unique(y_test_clean)),
)
plt.xlabel("Предсказанный класс")
plt.ylabel("Настоящий класс")
plt.title("Матрица ошибок")
plt.show()