from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import time
import tracemalloc
import numpy as np
from matplotlib import cm, ticker
import csv

class City:
    def __init__(self, name, x, y):
        self.name = name
        self.x = x
        self.y = y
        self.cluster = -1

    def __str__(self):
        return f"{self.name} ({self.x}, {self.y})"

def data_from_file(filename):
    """Загружает города из CSV файла"""
    cities = []
    try:
        with open(filename, 'r', encoding='utf-8') as file:
            reader = csv.DictReader(file)
            for row in reader:
                city = City(
                    name=row['name'],
                    x=float(row['x']),
                    y=float(row['y'])
                )
                cities.append(city)
        return cities
    except FileNotFoundError:
        print(f"Файл {filename} не найден")
        return []
    except Exception as e:
        print(f"Ошибка при чтении файла {filename}: {e}")
        return []


def calculate_compactness(cities, labels, centers):
    """
    Вычисляет компактность кластеризации
    Сумма расстояний от каждого города до своего центра кластера
    """
    total_distance = 0
    for i, city in enumerate(cities):
        center = centers[labels[i]]
        distance = np.sqrt((city.x - center[0]) ** 2 + (city.y - center[1]) ** 2)
        total_distance += distance
    return total_distance


def visualize_clusters(cities, labels, centers, k, title="K-means кластеризация городов"):
    # Структура для удобства отображения
    clusters = [[] for _ in range(k)]
    for city, label in zip(cities, labels):
        clusters[label].append(city)

    # Генерируем динамические цвета
    colors = cm.rainbow(np.linspace(0, 1, k))

    plt.figure(figsize=(12, 8))

    # Рисуем города
    for i, cluster in enumerate(clusters):
        if cluster:
            x_coords = [city.x for city in cluster]
            y_coords = [city.y for city in cluster]

            plt.scatter(x_coords, y_coords, color=colors[i],
                        label=f"Кластер {i + 1} ({len(cluster)} городов)",
                        s=100, alpha=0.7, edgecolors='black', linewidth=1)

            # Подписываем названия городов
            for city in cluster:
                plt.annotate(city.name, (city.x, city.y),
                             xytext=(5, 5), textcoords='offset points', fontsize=9)

    # Рисуем центры кластеров
    center_xs = [center[0] for center in centers]
    center_ys = [center[1] for center in centers]
    plt.scatter(center_xs, center_ys, color='black', marker='X',
                s=200, label='Центры кластеров', zorder=5)

    # Подписи к центрам
    for i, center in enumerate(centers):
        plt.annotate(f'Центр {i + 1}', (center[0], center[1]),
                     xytext=(10, -15), textcoords='offset points',
                     fontsize=8, bbox=dict(boxstyle="round,pad=0.2",
                                           facecolor="yellow", alpha=0.7), zorder=6)

    ax = plt.gca()
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xlabel("Координата X", fontsize=12)
    plt.ylabel("Координата Y", fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def main():
    # Список доступных тестов
    tests = {
        "0": ("cities.csv", "Основные города (Москва, Питер и др.)"),
        "1": ("test1.csv", "Тест 1"),
        "2": ("test2.csv", "Тест 2"),
        "3": ("test3.csv", "Тест 3"),
        "4": ("test4.csv", "Тест 4"),
        "5": ("test5.csv", "Тест 5"),
        "6": ("test6.csv", "Тест 6")
    }

    print("\nВыберите тестовый набор данных:")
    for key, (_, desc) in tests.items():
        print(f"  {key}. {desc}")

    choice = input("\nВаш выбор (0-6): ")

    if choice in tests:
        filename = tests[choice][0]
        print(f"\nЗагрузка теста: {tests[choice][1]}")
        cities = data_from_file(f"test/{filename}")
    else:
        print("Неверный выбор, загружаются данные по умолчанию")
        cities = data_from_file("test/cities.csv")

    if not cities:
        print("Ошибка: не удалось загрузить города!")
        return

    # Запрашиваем количество кластеров
    while True:
        try:
            k = int(input(f"\nВведите количество кластеров (от 1 до {len(cities) - 1}): "))
            if 2 <= k <= len(cities) - 1:
                break
            else:
                print(f"Пожалуйста, введите число от 1 до {len(cities) - 1}")
        except ValueError:
            print("Пожалуйста, введите целое число")

    # Создаем массив координат для sklearn
    cities_coord = np.array([[city.x, city.y] for city in cities])

    # Начало замера времени и памяти
    start_time = time.perf_counter()
    tracemalloc.start()

    # Создание и обучение модели K-means
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(cities_coord)

    # Конец замера времени и памяти
    end_time = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Получаем результаты
    labels = kmeans.labels_
    centers = kmeans.cluster_centers_

    # Обновляем атрибуты cluster у исходных объектов City
    for i, city in enumerate(cities):
        city.cluster = labels[i]

    # Вычисление метрик качества
    silhouette = silhouette_score(cities_coord, labels)

    # Вывод результатов
    print("\nЦентры кластеров:")
    for i, center in enumerate(centers):
        print(f"  Центр {i + 1}: ({center[0]:.2f}, {center[1]:.2f})")

    # Вывести результаты
    print(f"Silhouette Score: {silhouette:.3f}")
    print(f"Время выполнения алгоритма кластеризации: {end_time - start_time:.6f}s")
    print(f"Максимальное количество памяти: {peak_mem / 1024:.4f} KB")

    # Визуализация
    visualize_clusters(cities, labels, centers, k, f"K-means кластеризация (k={k})")
if __name__ == "__main__":
    main()