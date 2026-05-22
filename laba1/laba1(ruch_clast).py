import math
import random
import numpy as np
import time
import tracemalloc
import csv
import os
from matplotlib import cm, ticker, pyplot as plt

class City:
    def __init__(self, name, x, y):
        self.name = name
        self.x = x
        self.y = y
        self.cluster = -1

    def __str__(self):
        return f"{self.name} ({self.x}, {self.y}) - Кластер {self.cluster}"

class Cluster:
    def __init__(self, id):
        self.id = id
        self.center = None  # (x, y)
        self.cities = []

    def clear_cities(self):
        self.cities = []

    def update_center(self):
        """Обновляем центр кластера на основе средних координат"""
        if not self.cities:
            return
        avg_x = sum(city.x for city in self.cities) / len(self.cities)
        avg_y = sum(city.y for city in self.cities) / len(self.cities)
        self.center = (avg_x, avg_y)

class KMeansClustering:
    def __init__(self, cities, k):
        self.cities = cities
        self.k = k
        self.clusters = [Cluster(i) for i in range(k)]

    def distance(self, city1, city2):
        """Вычисление евклидова расстояния между двумя городами"""
        return math.sqrt((city1.x - city2.x) ** 2 + (city1.y - city2.y) ** 2)

    def distance_to_point(self, city, point):
        """Вычисление расстояния от города до центра кластера"""
        return math.sqrt((city.x - point[0]) ** 2 + (city.y - point[1]) ** 2)

    def initialize_centers(self):
        """Инициализация начальных центров кластеров случайными городами"""
        random.seed(42)  # Фиксируем seed для воспроизводимости
        random_cities = random.sample(self.cities, self.k)
        for i, cluster in enumerate(self.clusters):
            cluster.center = (random_cities[i].x, random_cities[i].y)
            print(f"  Центр {i + 1}: ({cluster.center[0]:.2f}, {cluster.center[1]:.2f}) - {random_cities[i].name}")

    def assign_cities_to_clusters(self):
        """Распределение городов по ближайшим кластерам"""
        for cluster in self.clusters:
            cluster.clear_cities()

        for city in self.cities:
            min_distance = float('inf')
            nearest_cluster = None

            for cluster in self.clusters:
                if cluster.center is None:
                    continue

                distance = self.distance_to_point(city, cluster.center)
                if distance < min_distance:
                    min_distance = distance
                    nearest_cluster = cluster

            if nearest_cluster:
                nearest_cluster.cities.append(city)
                city.cluster = nearest_cluster.id

    def update_centers(self):
        """Обновление центров кластеров"""
        for cluster in self.clusters:
            cluster.update_center()

    def get_total_distance(self):
        """Вычисление суммы расстояний от городов до центров кластеров (компактность)"""
        total = 0
        for cluster in self.clusters:
            for city in cluster.cities:
                total += self.distance_to_point(city, cluster.center)
        return total

    def get_cluster_centers(self):
        """Получение текущих центров кластеров"""
        return [cluster.center for cluster in self.clusters if cluster.center]

    def run(self, max_iterations=100):
        """Запуск алгоритма K-means"""
        self.initialize_centers()

        for iteration in range(max_iterations):
            self.assign_cities_to_clusters()
            prev_centers = self.get_cluster_centers()
            self.update_centers()
            current_centers = self.get_cluster_centers()

            if prev_centers and current_centers == prev_centers:
                print(f"Алгоритм сошелся на итерации {iteration + 1}")
                break

        return self.clusters

    def calculate_silhouette_score(self):
        """Вычисление Silhouette Score для оценки качества кластеризации"""
        if self.k <= 1 or len(self.cities) <= self.k:
            return 0

        silhouette_scores = []

        for city in self.cities:
            # Расстояние до своего кластера (a)
            own_cluster = [c for c in self.cities if c.cluster == city.cluster and c != city]
            if own_cluster:
                a = sum(self.distance(city, c) for c in own_cluster) / len(own_cluster)
            else:
                a = 0

            # Расстояние до ближайшего другого кластера (b)
            other_distances = []
            for cluster_id in range(self.k):
                if cluster_id == city.cluster:
                    continue
                other_cluster = [c for c in self.cities if c.cluster == cluster_id]
                if other_cluster:
                    avg_dist = sum(self.distance(city, c) for c in other_cluster) / len(other_cluster)
                    other_distances.append(avg_dist)

            b = min(other_distances) if other_distances else 0

            if max(a, b) > 0:
                silhouette = (b - a) / max(a, b)
                silhouette_scores.append(silhouette)

        return np.mean(silhouette_scores) if silhouette_scores else 0

    def print_results(self):
        """Вывод результатов кластеризации"""
        print(f"\nРезультаты кластеризации (K={self.k}):")
        print("-" * 50)

        for i, cluster in enumerate(self.clusters):
            print(f"\nКластер {i + 1}:")
            if cluster.center:
                print(f"  Центр: ({cluster.center[0]:.2f}, {cluster.center[1]:.2f})")
                print(f"  Количество городов: {len(cluster.cities)}")
                print("  Города в кластере:")
                for city in cluster.cities:
                    dist = self.distance_to_point(city, cluster.center)
                    print(f"    {city.name:15} ({city.x:2}, {city.y:2}) - расстояние: {dist:.2f}")
            else:
                print("  Кластер пуст")

def data_from_file(filename):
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

def visualize_clusters(kmeans, k, title="K-means кластеризация городов"):
    """Визуализация результатов кластеризации"""
    # Создаем структуру кластеров для визуализации
    clusters_viz = [[] for _ in range(k)]
    for city in kmeans.cities:
        if 0 <= city.cluster < k:
            clusters_viz[city.cluster].append(city)

    # Получаем центры кластеров
    centers = [cluster.center for cluster in kmeans.clusters if cluster.center]

    colors = cm.rainbow(np.linspace(0, 1, k))

    plt.figure(figsize=(14, 8))

    # Рисуем города
    for i, cluster in enumerate(clusters_viz):
        if cluster:
            x_coords = [city.x for city in cluster]
            y_coords = [city.y for city in cluster]

            plt.scatter(x_coords, y_coords, color=colors[i],
                        s=150, alpha=0.7, label=f"Кластер {i + 1} ({len(cluster)} городов)",
                        edgecolors='black', linewidth=1, zorder=3)

            # Подписываем названия городов
            for city in cluster:
                plt.annotate(city.name, (city.x, city.y),
                             xytext=(5, 5), textcoords='offset points',
                             fontsize=9, bbox=dict(boxstyle="round,pad=0.2",
                                                   facecolor="white", alpha=0.7),
                             zorder=4)

            # Рисуем связи между городами и центрами
            if i < len(centers):
                centroid = centers[i]
                for city in cluster:
                    plt.plot([centroid[0], city.x], [centroid[1], city.y],
                             color=colors[i], alpha=0.3, linewidth=1, linestyle='-', zorder=1)

    # Рисуем центры кластеров
    if centers:
        center_xs = [center[0] for center in centers]
        center_ys = [center[1] for center in centers]
        plt.scatter(center_xs, center_ys, color='black', marker='*',
                    s=400, label='Центры кластеров', edgecolors='white',
                    linewidth=2, zorder=5)

        # Подписи к центрам
        for i, center in enumerate(centers):
            plt.annotate(f'Центр {i + 1}', (center[0], center[1]),
                         xytext=(10, -15), textcoords='offset points',
                         fontsize=10, fontweight='bold',
                         bbox=dict(boxstyle="round,pad=0.3",
                                   facecolor="yellow", alpha=0.8),
                         zorder=6)

    ax = plt.gca()
    # Устанавливаем шаг для оси X = 2
    ax.xaxis.set_major_locator(ticker.MultipleLocator(2))
    plt.title(title)
    plt.xlabel("Координата X")
    plt.ylabel("Координата Y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()  # Оптимизируем расположение элементов
    plt.show()


def main():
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

    choice = input("\nВаш выбор (1-6): ")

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

    # ЗАМЕР ВРЕМЕНИ И ПАМЯТИ
    start_time = time.perf_counter()
    tracemalloc.start()

    # Запуск кластеризации
    kmeans = KMeansClustering(cities, k)
    kmeans.run()

    end_time = time.perf_counter()
    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    silhouette_score = kmeans.calculate_silhouette_score()
    kmeans.print_results()
    print(f"Silhouette Score: {silhouette_score:.3f}")
    print(f"Время выполнения: {end_time - start_time:.6f} секунд")
    print(f"Максимальное использование памяти: {peak_mem / 1024:.2f} KB")

    # Визуализация
    visualize_clusters(kmeans, k, f"K-means кластеризация городов (k={k})")


if __name__ == "__main__":
    main()