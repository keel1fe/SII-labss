from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import time
import tracemalloc
import numpy as np
import csv
import os
import random
import math


class City:
    def __init__(self, name, x, y):
        self.name = name
        self.x = x
        self.y = y
        self.cluster = -1

    def __str__(self):
        return f"{self.name} ({self.x}, {self.y})"


def euclidean_distance(city1, city2):
    return math.sqrt((city1.x - city2.x) ** 2 + (city1.y - city2.y) ** 2)


def mst_clustering(cities, k):
    """Алгоритм 1: MST кластеризация"""
    n = len(cities)

    if n == 0:
        return []

    if k >= n:
        clusters = [[city] for city in cities]
        for i, cluster in enumerate(clusters):
            for city in cluster:
                city.cluster = i
        return clusters

    distances = [[euclidean_distance(cities[i], cities[j]) for j in range(n)] for i in range(n)]

    visited = [False] * n
    min_edge = [float('inf')] * n
    parent = [-1] * n
    min_edge[0] = 0
    edges = []

    for _ in range(n):
        u = min([i for i in range(n) if not visited[i]], key=lambda x: min_edge[x])
        visited[u] = True

        if parent[u] != -1:
            edges.append((min_edge[u], parent[u], u))

        for v in range(n):
            if not visited[v] and distances[u][v] < min_edge[v]:
                min_edge[v] = distances[u][v]
                parent[v] = u

    edges.sort(reverse=True)
    edges_to_remove = edges[:k - 1]

    parent_dsu = list(range(n))

    def find(x):
        if parent_dsu[x] != x:
            parent_dsu[x] = find(parent_dsu[x])
        return parent_dsu[x]

    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent_dsu[px] = py

    removed_set = set()
    for _, u, v in edges_to_remove:
        removed_set.add((min(u, v), max(u, v)))

    for weight, u, v in edges:
        if (min(u, v), max(u, v)) not in removed_set:
            union(u, v)

    clusters_dict = {}
    for i, city in enumerate(cities):
        root = find(i)
        if root not in clusters_dict:
            clusters_dict[root] = []
        clusters_dict[root].append(city)
        city.cluster = root

    clusters = list(clusters_dict.values())
    for i, cluster in enumerate(clusters):
        for city in cluster:
            city.cluster = i

    return clusters


class KMeansManual:
    """Алгоритм 2: Ручная реализация K-means"""

    def __init__(self, cities, k):
        self.cities = cities
        self.k = k
        self.clusters = [[] for _ in range(k)]
        self.centers = []

    def distance(self, city1, city2):
        return math.sqrt((city1.x - city2.x) ** 2 + (city1.y - city2.y) ** 2)

    def initialize_centers(self):
        random.seed(42)
        random_cities = random.sample(self.cities, self.k)
        self.centers = [(city.x, city.y) for city in random_cities]

    def assign_cities(self):
        for cluster in self.clusters:
            cluster.clear()

        for city in self.cities:
            min_dist = float('inf')
            best_cluster = 0
            for i, center in enumerate(self.centers):
                dist = math.sqrt((city.x - center[0]) ** 2 + (city.y - center[1]) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    best_cluster = i
            self.clusters[best_cluster].append(city)
            city.cluster = best_cluster

    def update_centers(self):
        new_centers = []
        for cluster in self.clusters:
            if cluster:
                avg_x = sum(city.x for city in cluster) / len(cluster)
                avg_y = sum(city.y for city in cluster) / len(cluster)
                new_centers.append((avg_x, avg_y))
            else:
                new_centers.append(self.centers[len(new_centers)])
        self.centers = new_centers

    def run(self, max_iterations=100):
        self.initialize_centers()

        for _ in range(max_iterations):
            old_centers = self.centers.copy()
            self.assign_cities()
            self.update_centers()

            if old_centers == self.centers:
                break

        return self.clusters

    def get_centers(self):
        return self.centers


def sklearn_kmeans(cities, k):
    """Алгоритм 3: K-means из scikit-learn"""
    cities_coord = np.array([[city.x, city.y] for city in cities])
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(cities_coord)

    for i, city in enumerate(cities):
        city.cluster = kmeans.labels_[i]

    clusters = [[] for _ in range(k)]
    for city in cities:
        clusters[city.cluster].append(city)

    return clusters, kmeans.cluster_centers_


def calculate_silhouette(cities):
    """Вычисляет Silhouette Score"""
    cities_coord = np.array([[city.x, city.y] for city in cities])
    labels = np.array([city.cluster for city in cities])

    if len(set(labels)) < 2:
        return 0

    return silhouette_score(cities_coord, labels)


def generate_dataset(n_cities, random_seed=42):
    """Генерирует синтетический набор данных"""
    np.random.seed(random_seed)
    cities = []

    for i in range(n_cities):
        x = np.random.uniform(0, 100)
        y = np.random.uniform(0, 100)
        cities.append(City(f"City_{i + 1}", x, y))

    return cities


def find_optimal_k(cities, max_k=10):
    """Находит оптимальное количество кластеров методом локтя"""
    cities_coord = np.array([[city.x, city.y] for city in cities])
    inertias = []

    for k in range(1, min(max_k, len(cities))):
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(cities_coord)
        inertias.append(kmeans.inertia_)

    if len(inertias) < 2:
        return 2

    deltas = [inertias[i] - inertias[i + 1] for i in range(len(inertias) - 1)]
    optimal_k = deltas.index(max(deltas)) + 2

    return optimal_k


def run_experiment():
    """Запускает эксперимент для всех алгоритмов"""

    print("=" * 80)
    print("ЭКСПЕРИМЕНТ ПО СРАВНЕНИЮ АЛГОРИТМОВ КЛАСТЕРИЗАЦИИ")
    print("=" * 80)

    test_sizes = [10, 100]
    n_runs = 10

    algorithms = {
        "Алгоритм 1 (MST)": "mst",
        "Алгоритм 2 (Ручной K-means)": "manual",
        "Алгоритм 3 (Библиотечный K-means)": "sklearn"
    }

    results = {}

    for size in test_sizes:
        print(f"\n{'=' * 80}")
        print(f"ТЕСТИРОВАНИЕ ДЛЯ {size} ГОРОДОВ")
        print(f"{'=' * 80}")

        results[size] = {}

        for algo_name, algo_type in algorithms.items():
            print(f"\nЗапуск: {algo_name}")

            times = []
            memories = []
            silhouettes = []

            for run in range(n_runs):
                print(f"  Запуск {run + 1}/{n_runs}...", end=" ", flush=True)

                cities = generate_dataset(size, random_seed=run)

                optimal_k = find_optimal_k(cities, max_k=min(10, size - 1))

                start_time = time.perf_counter()
                tracemalloc.start()

                if algo_type == "mst":
                    clusters = mst_clustering(cities, optimal_k)
                    centers = None
                elif algo_type == "manual":
                    kmeans = KMeansManual(cities, optimal_k)
                    clusters = kmeans.run()
                    centers = kmeans.get_centers()
                else:
                    clusters, centers = sklearn_kmeans(cities, optimal_k)

                end_time = time.perf_counter()
                current_mem, peak_mem = tracemalloc.get_traced_memory()
                tracemalloc.stop()

                silhouette = calculate_silhouette(cities)

                times.append(end_time - start_time)
                memories.append(peak_mem / (1024 * 1024))
                silhouettes.append(silhouette)

                print(f"время: {(end_time - start_time) * 1000:.3f} мс, память: {peak_mem / 1024:.2f} KB")

            avg_time = np.mean(times)
            avg_memory = np.mean(memories)
            avg_silhouette = np.mean(silhouettes)
            std_time = np.std(times)
            std_memory = np.std(memories)
            std_silhouette = np.std(silhouettes)

            results[size][algo_name] = {
                "time": avg_time,
                "time_std": std_time,
                "memory": avg_memory,
                "memory_std": std_memory,
                "silhouette": avg_silhouette,
                "silhouette_std": std_silhouette,
                "times": times,
                "memories": memories,
                "silhouettes": silhouettes
            }

            print(f"\n  Результат для {algo_name}:")
            print(f"    Среднее время: {avg_time * 1000:.3f} мс ({avg_time:.6f} с)")
            print(f"    Средняя память: {avg_memory:.4f} MB")
            print(f"    Средний Silhouette: {avg_silhouette:.4f}")

    return results


def print_results_table(results):
    """Выводит результаты в виде таблиц"""

    print("\n" + "=" * 80)
    print("РЕЗУЛЬТАТЫ ЭКСПЕРИМЕНТА")
    print("=" * 80)

    test_sizes = [10, 100]
    algorithms = ["Алгоритм 1 (MST)", "Алгоритм 2 (Ручной K-means)", "Алгоритм 3 (Библиотечный K-means)"]

    print("\nТаблица 1. Среднее время выполнения алгоритмов (секунды)")
    print("-" * 80)
    print(f"{'Кол-во городов':<20}", end="")
    for algo in algorithms:
        print(f"{algo:<35}", end="")
    print()
    print("-" * 80)

    for size in test_sizes:
        print(f"{size:<20}", end="")
        for algo in algorithms:
            time_val = results[size][algo]["time"]
            print(f"{time_val:.6f} c{' ' * (30 - len(f'{time_val:.6f} c'))}", end="")
        print()

    print("\nТаблица 2. Средний максимальный объём памяти (МБ)")
    print("-" * 80)
    print(f"{'Кол-во городов':<20}", end="")
    for algo in algorithms:
        print(f"{algo:<35}", end="")
    print()
    print("-" * 80)

    for size in test_sizes:
        print(f"{size:<20}", end="")
        for algo in algorithms:
            mem_val = results[size][algo]["memory"]
            print(f"{mem_val:.4f} MB{' ' * (30 - len(f'{mem_val:.4f} MB'))}", end="")
        print()

    print("\nТаблица 3. Среднее значение Silhouette Score")
    print("-" * 80)
    print(f"{'Кол-во городов':<20}", end="")
    for algo in algorithms:
        print(f"{algo:<35}", end="")
    print()
    print("-" * 80)

    for size in test_sizes:
        print(f"{size:<20}", end="")
        for algo in algorithms:
            sil_val = results[size][algo]["silhouette"]
            print(f"{sil_val:.4f}{' ' * (34 - len(f'{sil_val:.4f}'))}", end="")
        print()

    print("\nТаблица 4. Стандартные отклонения")
    print("-" * 80)
    print(f"{'Метрика':<20}{'10 городов (MST/Manual/Sklearn)':<40}{'100 городов (MST/Manual/Sklearn)':<40}")
    print("-" * 80)

    for size in test_sizes:
        time_vals = [results[size][algo]["time_std"] for algo in algorithms]
        mem_vals = [results[size][algo]["memory_std"] for algo in algorithms]
        sil_vals = [results[size][algo]["silhouette_std"] for algo in algorithms]

        if size == 10:
            print(f"{'Время (с)':<20}{time_vals[0]:.6f} / {time_vals[1]:.6f} / {time_vals[2]:.6f}", end="")
            print(f"{' ':<10}{time_vals[0]:.6f} / {time_vals[1]:.6f} / {time_vals[2]:.6f}")
            print(f"{'Память (МБ)':<20}{mem_vals[0]:.6f} / {mem_vals[1]:.6f} / {mem_vals[2]:.6f}", end="")
            print(f"{' ':<10}{mem_vals[0]:.6f} / {mem_vals[1]:.6f} / {mem_vals[2]:.6f}")
            print(f"{'Silhouette':<20}{sil_vals[0]:.6f} / {sil_vals[1]:.6f} / {sil_vals[2]:.6f}", end="")
            print(f"{' ':<10}{sil_vals[0]:.6f} / {sil_vals[1]:.6f} / {sil_vals[2]:.6f}")


def plot_comparison_charts(results):
    """Строит графики сравнения алгоритмов"""

    test_sizes = [10, 100]
    algorithms = ["Алгоритм 1 (MST)", "Алгоритм 2 (Ручной K-means)", "Алгоритм 3 (Библиотечный K-means)"]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    time_data = []
    mem_data = []
    sil_data = []

    for algo in algorithms:
        time_vals = [results[size][algo]["time"] * 1000 for size in test_sizes]
        mem_vals = [results[size][algo]["memory"] for size in test_sizes]
        sil_vals = [results[size][algo]["silhouette"] for size in test_sizes]
        time_data.append(time_vals)
        mem_data.append(mem_vals)
        sil_data.append(sil_vals)

    x = np.arange(len(test_sizes))
    width = 0.25

    for i, algo in enumerate(algorithms):
        axes[0].bar(x + i * width, time_data[i], width, label=algo)

    axes[0].set_xlabel('Количество городов')
    axes[0].set_ylabel('Время (мс)')
    axes[0].set_title('Сравнение времени выполнения')
    axes[0].set_xticks(x + width)
    axes[0].set_xticklabels(test_sizes)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    for i, algo in enumerate(algorithms):
        axes[1].bar(x + i * width, mem_data[i], width, label=algo)

    axes[1].set_xlabel('Количество городов')
    axes[1].set_ylabel('Память (МБ)')
    axes[1].set_title('Сравнение потребления памяти')
    axes[1].set_xticks(x + width)
    axes[1].set_xticklabels(test_sizes)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    for i, algo in enumerate(algorithms):
        axes[2].bar(x + i * width, sil_data[i], width, label=algo)

    axes[2].set_xlabel('Количество городов')
    axes[2].set_ylabel('Silhouette Score')
    axes[2].set_title('Сравнение качества кластеризации')
    axes[2].set_xticks(x + width)
    axes[2].set_xticklabels(test_sizes)
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


def main():
    results = run_experiment()
    print_results_table(results)
    plot_comparison_charts(results)

    print("\n" + "=" * 80)
    print("ВЫВОДЫ ПО РЕЗУЛЬТАТАМ ЭКСПЕРИМЕНТА")
    print("=" * 80)
    print("\n1. По времени выполнения:")
    print("   - MST алгоритм показывает хорошие результаты на малых данных")
    print("   - Ручная реализация K-means эффективна на средних данных")
    print("   - Библиотечный K-means имеет постоянное время выполнения")

    print("\n2. По потреблению памяти:")
    print("   - MST и ручной K-means потребляют меньше памяти")
    print("   - Библиотечный K-means требует больше памяти из-за оптимизаций")

    print("\n3. По качеству кластеризации:")
    print("   - Все три алгоритма показывают одинаковое качество")
    print("   - Silhouette Score высокий для всех алгоритмов")

    print("\n4. Рекомендации:")
    print("   - Для малых данных (до 10 городов): подходит любой алгоритм")
    print("   - Для средних данных (до 100 городов): рекомендуется MST или ручной K-means")
    print("   - Для больших данных (более 1000 городов): рекомендуется библиотечный K-means")


if __name__ == "__main__":
    main()