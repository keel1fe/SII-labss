import clf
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
with open("dataset4.csv", "r", encoding="utf-8") as file:
    reader = csv.reader(file)
    header = next(reader)

    for row in reader:
        if len(row) >= 4:
            data.append(row[:4])
data = np.array(data, dtype=str)

# Разделяем на признаки и целевую переменную
X = data[:, 1:3].astype(float)  # Сладость, Хруст, Калорийность
y = data[:, 3]

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=12, test_size=0.3)

sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

knn= KNeighborsClassifier(n_neighbors=5, metric='euclidean')
knn.fit(X_train,  y_train)

t0 = timeit.default_timer()
predictions = knn.predict(X_test)
pred_time_s = timeit.default_timer() - t0
print(f"Время предсказания: {pred_time_s * 1000:.3f} ms")

acc = np.mean(predictions == np.asarray(y_test))
print(f"Средняя точность:  {acc}")

# строим отчёт и матрицу
cr = classification_report(y_test, predictions, zero_division=0)
print("================================")
print(f"Отчет классификации:\n  {cr}")

classes =(np.unique(y_test))
cm = confusion_matrix(y_test, predictions, labels=classes)
print(f"Матрица Ошибок:\n {cm}")

# Вывод для проверки
print("Реальные метки (y_test):")
print(y_test)
print("Предсказанные метки (y_pred):")
print(predictions)

# График
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    cbar=False,
    xticklabels= classes,
    yticklabels= classes,
)
plt.xlabel("Предсказанный класс")
plt.ylabel("Настоящий класс")
plt.title("Матрица ошибок")
plt.show()