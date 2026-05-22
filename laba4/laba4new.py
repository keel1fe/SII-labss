from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Загружаем датасет
parkinsons = fetch_ucirepo(id=174)

# Данные
X = parkinsons.data.features
y = parkinsons.data.targets
y = y.values.ravel()

# Удаляем столбец 'name'
if 'name' in X.columns:
    X = X.drop('name', axis=1)

# Разделяем данные
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42,
    stratify=y
)

# Стандартизация
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"Размер обучающей выборки: {len(X_train)}")
print(f"Размер тестовой выборки: {len(X_test)}")

print("RandomForestClassifier")

rf = RandomForestClassifier(random_state=42, n_estimators=100)
rf.fit(X_train_scaled, y_train)

# Предсказания
y_train_pred_rf = rf.predict(X_train_scaled)
y_test_pred_rf = rf.predict(X_test_scaled)

# Accuracy
train_acc_rf = accuracy_score(y_train, y_train_pred_rf)
test_acc_rf = accuracy_score(y_test, y_test_pred_rf)
print(f"Точность на обучающей выборке: {train_acc_rf:.4f}")
print(f"Точность на тестовой выборке: {test_acc_rf:.4f}")

# Classification Report
print("\n=== Отчёт на обучающей выборке ===")
print(classification_report(y_train, y_train_pred_rf, target_names=['Здоров (0)', 'Болен (1)']))

print("\n=== Отчёт на тестовой выборке ===")
print(classification_report(y_test, y_test_pred_rf, target_names=['Здоров (0)', 'Болен (1)']))

print("Perseptron")

per = Perceptron(random_state=42, max_iter=1000, tol=1e-3)
per.fit(X_train_scaled, y_train)

# Предсказания
y_train_pred_per = per.predict(X_train_scaled)
y_test_pred_per = per.predict(X_test_scaled)

# Accuracy
train_acc_per = accuracy_score(y_train, y_train_pred_per)
test_acc_per = accuracy_score(y_test, y_test_pred_per)
print(f"Точность на обучающей выборке: {train_acc_per:.4f}")
print(f"Точность на тестовой выборке: {test_acc_per:.4f}")

# Classification Report
print("\n=== Отчёт на обучающей выборке ===")
print(classification_report(y_train, y_train_pred_per, target_names=['Здоров (0)', 'Болен (1)']))

print("\n=== Отчёт на тестовой выборке ===")
print(classification_report(y_test, y_test_pred_per, target_names=['Здоров (0)', 'Болен (1)']))

#график
fig, ax = plt.subplots(figsize=(10, 6))

models = ['Random Forest', 'Perceptron']
train_scores = [train_acc_rf, train_acc_per]
test_scores = [test_acc_rf, test_acc_per]

x = np.arange(len(models))
width = 0.35

bars1 = ax.bar(x - width/2, train_scores, width, label='Обучающая выборка', alpha=0.8, color='steelblue')
bars2 = ax.bar(x + width/2, test_scores, width, label='Тестовая выборка', alpha=0.8, color='lightcoral')

# Добавляем значения на столбцы
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.3f}', ha='center', va='bottom', fontsize=10)
for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
            f'{height:.3f}', ha='center', va='bottom', fontsize=10)

ax.set_xlabel('Модели')
ax.set_ylabel('Accuracy')
ax.set_title('Сравнение точности моделей на обучающей и тестовой выборках')
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.legend()
ax.set_ylim(0, 1)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

#матрица ошибок
fig, axes = plt.subplots(2, 2, figsize=(12, 10))

# Random Forest - Обучающая
cm_rf_train = confusion_matrix(y_train, y_train_pred_rf)
sns.heatmap(cm_rf_train, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], cbar=False,
            xticklabels=['Здоров', 'Болен'], yticklabels=['Здоров', 'Болен'])
axes[0, 0].set_title('Random Forest (Обучающая выборка)')
axes[0, 0].set_xlabel('Предсказано')
axes[0, 0].set_ylabel('Фактически')

# Random Forest - Тестовая
cm_rf_test = confusion_matrix(y_test, y_test_pred_rf)
sns.heatmap(cm_rf_test, annot=True, fmt='d', cmap='Blues', ax=axes[0, 1], cbar=False,
            xticklabels=['Здоров', 'Болен'], yticklabels=['Здоров', 'Болен'])
axes[0, 1].set_title('Random Forest (Тестовая выборка)')
axes[0, 1].set_xlabel('Предсказано')
axes[0, 1].set_ylabel('Фактически')

# Perceptron - Обучающая
cm_per_train = confusion_matrix(y_train, y_train_pred_per)
sns.heatmap(cm_per_train, annot=True, fmt='d', cmap='Purples', ax=axes[1, 0], cbar=False,
            xticklabels=['Здоров', 'Болен'], yticklabels=['Здоров', 'Болен'])
axes[1, 0].set_title('Perceptron (Обучающая выборка)')
axes[1, 0].set_xlabel('Предсказано')
axes[1, 0].set_ylabel('Фактически')

# Perceptron - Тестовая
cm_per_test = confusion_matrix(y_test, y_test_pred_per)
sns.heatmap(cm_per_test, annot=True, fmt='d', cmap='Purples', ax=axes[1, 1], cbar=False,
            xticklabels=['Здоров', 'Болен'], yticklabels=['Здоров', 'Болен'])
axes[1, 1].set_title('Perceptron (Тестовая выборка)')
axes[1, 1].set_xlabel('Предсказано')
axes[1, 1].set_ylabel('Фактически')

plt.tight_layout()
plt.show()