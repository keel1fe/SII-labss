import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm, ticker
from sklearn.metrics import silhouette_score
import time
import tracemalloc
import csv

class City:
    def __init__(self, name, x, y):
        self.name = name
        self.x = x
        self.y = y
        self.cluster = -1

    def __str__(self):
        return f"{self.name} ({self.x}, {self.y})"

def euclidean_distance(city1, city2):
    """Вычисляет евклидово расстояние между двумя городами"""
    return np.sqrt((city1.x - city2.x) ** 2 + (city1.y - city2.y) ** 2)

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

def mst_clustering(cities, k):
    n = len(cities)

    # Строим матрицу расстояний
    distances = [[euclidean_distance(cities[i], cities[j])
                  for j in range(n)] for i in range(n)]

    # Алгоритм Прима для построения MST
    visited = [False] * n              # Какие города уже добавлены в дерево
    min_edge = [float('inf')] * n     # Минимальное ребро к каждому городу
    parent = [-1] * n                 # Какой город присоединил этот
    min_edge[0] = 0
    edges = []  # (вес, город1, город2)

    for _ in range(n):
        # Находим непосещенную вершину с минимальным ребром
        u = min([i for i in range(n) if not visited[i]],
                key=lambda x: min_edge[x])
        visited[u] = True

        if parent[u] != -1:
            edges.append((min_edge[u], parent[u], u))

        # Обновляем расстояния
        for v in range(n):
            if not visited[v] and distances[u][v] < min_edge[v]:
                min_edge[v] = distances[u][v]
                parent[v] = u

    # Сортируем ребра по весу и удаляем K-1 самых длинных
    edges.sort(reverse=True)  # по убыванию
    edges_to_remove = edges[:k - 1]

    # Строим кластеры после удаления ребер
    parent_dsu = list(range(n))

    def find(x):
        if parent_dsu[x] != x:
            parent_dsu[x] = find(parent_dsu[x])
        return parent_dsu[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent_dsu[px] = py

    # Добавляем все ребра, кроме удаленных
    removed_set = set()
    for _, u, v in edges_to_remove:
        removed_set.add((min(u, v), max(u, v)))

    for weight, u, v in edges:
        if (min(u, v), max(u, v)) not in removed_set:
            union(u, v)

    # Формируем кластеры
    clusters_dict = {}
    for i, city in enumerate(cities):
        root = find(i)
        if root not in clusters_dict:
            clusters_dict[root] = []
        clusters_dict[root].append(city)
        city.cluster = root

    # Преобразуем в список кластеров и перенумеруем их
    clusters = list(clusters_dict.values())
    for i, cluster in enumerate(clusters):
        for city in cluster:
            city.cluster = i
    return clusters

def calculate_quality_metrics(cities, clusters):
    if len(clusters) <= 1:
        return 0, 0

    # Внутрикластерное расстояние (сумма расстояний до центров)
    intra_distances = []
    centroids = []

    for cluster in clusters:
        if len(cluster) > 0:
            centroid_x = np.mean([city.x for city in cluster])
            centroid_y = np.mean([city.y for city in cluster])
            centroids.append((centroid_x, centroid_y))

            cluster_dist = sum(euclidean_distance(city, City("temp", centroid_x, centroid_y))
                               for city in cluster)
            intra_distances.append(cluster_dist)

    total_intra = sum(intra_distances)

    # Межкластерное расстояние (чем больше, тем лучше)
    if len(centroids) > 1:
        min_inter = min(euclidean_distance(City("c1", cx1, cy1), City("c2", cx2, cy2))
                        for i, (cx1, cy1) in enumerate(centroids)
                        for j, (cx2, cy2) in enumerate(centroids) if i < j)
    else:
        min_inter = 0

    return total_intra, min_inter

def optimalk(cities, max_k=None):
    n = len(cities)

    if max_k is None:
        max_k = n - 1

    #if max_k is None:
        #max_k = min(20, n // 2, n - 1)

    silhouette_scores = []
    k_values = []

    X = np.array([[city.x, city.y] for city in cities])

    for k in range(2, max_k + 1):
        print(f"  Проверяем k={k}...", end=' ', flush=True)

        # кластеризуем с текущим k
        clusters = mst_clustering(cities, k)

        # Получаем метки кластеров для каждого города
        labels = np.array([city.cluster for city in cities])

        # средний силуэт
        avg_silhouette = silhouette_score(X, labels, metric='euclidean')
        k_values.append(k)
        silhouette_scores.append(avg_silhouette)

    # Находим k с максимальным силуэтом
    best_idx = np.argmax(silhouette_scores)
    optimal_k  = k_values[best_idx]

    print(f"Оптимальное количество кластеров: k = {optimal_k}")

    return optimal_k, silhouette_scores

def visualize_clusters(clusters, k, title="Кластеризация городов"):
    # Генерируем динамические цвета
    colors = cm.rainbow(np.linspace(0, 1, k))

    # Рисуем города
    for i, cluster in enumerate(clusters):
        # Извлекаем координаты городов в кластере
        x_coords = [city.x for city in cluster]
        y_coords = [city.y for city in cluster]

        plt.scatter(x_coords, y_coords, color=colors[i], label=f"Кластер {i + 1}", s=100)

        # Подписываем названия городов
        for city in cluster:
            plt.annotate(city.name, (city.x, city.y),
                         xytext=(5, 5), textcoords='offset points', fontsize=9)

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
        return None

    print("1.Автоматический поиск оптимального k (по силуэтному коэффициенту)")
    print("2.Ручной ввод k")
    print("=" * 50)

    mode = input("Выберете (1 или 2): ")
    # Начать замер времени и памяти
    start_time = time.perf_counter()
    tracemalloc.start()

    if mode == "1":
        print("-" * 50)

        optimal_k, _ = optimalk(cities)
        k = optimal_k

        # Выполняем финальную кластеризацию с оптимальным k
        clusters = mst_clustering(cities, k)

        # Получаем все метрики для отчета
        total_intra, min_inter = calculate_quality_metrics(cities, clusters)

        # Вычисляем силуэт с помощью sklearn
        X = np.array([[city.x, city.y] for city in cities])
        labels = np.array([city.cluster for city in cities])
        avg_silhouette = silhouette_score(X, labels, metric='euclidean')

        print(f"Оптимальное количество кластеров: {k}")
        print(f"Силуэтный коэффициент: {avg_silhouette:.4f}")
        print(f"Внутрикластерное расстояние: {total_intra:.2f}")
        print(f"Межкластерное расстояние: {min_inter:.2f}")

    else:
        # Запрашиваем количество кластеров
        while True:
            try:
                k = int(input(f"\nВведите количество кластеров (от 2 до {len(cities)}): "))
                if 2 <= k <= len(cities):
                    break
                else:
                    print(f"Пожалуйста, введите число от 2 до {len(cities)}")
            except ValueError:
                print("Пожалуйста, введите целое число")

        clusters = mst_clustering(cities, k)
        total_intra, min_inter = calculate_quality_metrics(cities, clusters)

        # Вычисляем силуэт с помощью sklearn
        X = np.array([[city.x, city.y] for city in cities])
        labels = np.array([city.cluster for city in cities])
        avg_silhouette = silhouette_score(X, labels, metric='euclidean')

        print(f"Силуэтный коэффициент: {avg_silhouette:.4f}")
        print(f"Внутрикластерное расстояние: {total_intra:.2f}")
        print(f"Межкластерное расстояние: {min_inter:.2f}")

    # Закончить замер времени и памяти
    end_time = time.perf_counter()
    peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # выводим результаты
    print(f"Время выполнения алгоритма кластеризации: {end_time - start_time:.6f}s")
    print(f"Максимальное количество памяти: {peak_mem[1] / 1024:.4f} KB")

    # Визуализируем результаты
    visualize_clusters(clusters, k, f"Кластеризация городов (k={k})")


if __name__ == "__main__":
    main()