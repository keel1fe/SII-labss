import numpy as np
import csv
import timeit
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from collections import Counter
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

class KNN:
    def __init__(self, k=3):
        self.k = k

    def fit(self, x, y):
        self.x_train = np.asarray(x)
        self.y_train = np.asarray(y)

    def predict(self, x):
        x = np.asarray(x)
        predictions = []
        for X in x:               #X - тестовая точка
            distances = [
                np.sqrt(np.sum((X - x_train) ** 2)) for x_train in self.x_train] #евклидово расстояние
                #np.sum(np.abs(x - x_train)) for x_train in self.X_train      #расстояние манхэттена
            k_nereast = np.argsort(distances)[:self.k]
            k_nearest_labels = [self.y_train[i] for i in k_nereast]
            most_common = Counter(k_nearest_labels).most_common(1)[0][0]
            predictions.append(most_common)
        return predictions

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
y = data[:, 3]  # класс

X_train, X_test, y_train, y_test = train_test_split(
    X, y, random_state=12, test_size=0.3)

# Масштабирование
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# Обучение модели
clf = KNN(k=5)
clf.fit(X_train, y_train)

t0 = timeit.default_timer()
predictions = clf.predict(X_test)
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
predictions = [str(p) for p in predictions]
print(predictions)

# График
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens",
    cbar=False,
    xticklabels=classes,
    yticklabels=classes,
)
plt.xlabel("Предсказанный класс")
plt.ylabel("Настоящий класс")
plt.title("Матрица ошибок")
plt.show()
