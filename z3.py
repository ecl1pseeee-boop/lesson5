print("\n" + "=" * 60)
print("ЗАДАНИЕ 3: Анализ датасета")
print("=" * 60)

import os
from PIL import Image
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_PATH = "data/train"

def analyze_dataset(dataset_path):
    """Анализирует датасет и собирает статистику"""

    # Собираем информацию о классах
    classes = [d for d in os.listdir(dataset_path)
               if os.path.isdir(os.path.join(dataset_path, d))]
    classes.sort()

    stats = {
        'class_name': [],
        'image_count': [],
        'min_width': [],
        'min_height': [],
        'max_width': [],
        'max_height': [],
        'avg_width': [],
        'avg_height': []
    }

    all_widths = []
    all_heights = []

    print(f"\nАнализируем датасет: {dataset_path}")
    print(f"Найдено классов: {len(classes)}")
    print("-" * 50)

    for class_name in classes:
        class_dir = os.path.join(dataset_path, class_name)

        # Получаем все изображения
        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

        if not images:
            continue

        widths = []
        heights = []

        # Анализируем каждое изображение
        for img_name in images:
            img_path = os.path.join(class_dir, img_name)
            try:
                with Image.open(img_path) as img:
                    width, height = img.size
                    widths.append(width)
                    heights.append(height)
                    all_widths.append(width)
                    all_heights.append(height)
            except Exception as e:
                print(f"Ошибка при открытии {img_path}: {e}")

        # Сохраняем статистику по классу
        stats['class_name'].append(class_name)
        stats['image_count'].append(len(images))
        stats['min_width'].append(min(widths))
        stats['min_height'].append(min(heights))
        stats['max_width'].append(max(widths))
        stats['max_height'].append(max(heights))
        stats['avg_width'].append(round(sum(widths) / len(widths), 1))
        stats['avg_height'].append(round(sum(heights) / len(heights), 1))

    # Создаем DataFrame со статистикой
    df_stats = pd.DataFrame(stats)

    # Общая статистика
    total_images = sum(stats['image_count'])

    print("\n📊 ОБЩАЯ СТАТИСТИКА:")
    print(f"   Всего изображений: {total_images}")
    print(f"   Минимальный размер: {min(all_widths)}x{min(all_heights)}")
    print(f"   Максимальный размер: {max(all_widths)}x{max(all_heights)}")
    print(
        f"   Средний размер: {round(sum(all_widths) / len(all_widths), 1)}x{round(sum(all_heights) / len(all_heights), 1)}")

    return df_stats, all_widths, all_heights


# Анализируем тренировочный датасет
df_stats, widths, heights = analyze_dataset(DATA_PATH)

# Выводим таблицу со статистикой
print("\n📋 СТАТИСТИКА ПО КЛАССАМ:")
print(df_stats.to_string())

# Визуализируем распределение размеров
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. Гистограмма по классам
axes[0].bar(range(len(df_stats)), df_stats['image_count'])
axes[0].set_xlabel('Классы')
axes[0].set_ylabel('Количество изображений')
axes[0].set_title('Распределение по классам')
axes[0].set_xticks(range(len(df_stats)))
axes[0].set_xticklabels(df_stats['class_name'], rotation=45, ha='right')

# 2. Распределение ширин
axes[1].hist(widths, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
axes[1].axvline(np.mean(widths), color='red', linestyle='--', label=f'Среднее: {np.mean(widths):.1f}')
axes[1].set_xlabel('Ширина (пиксели)')
axes[1].set_ylabel('Частота')
axes[1].set_title('Распределение ширины изображений')
axes[1].legend()

# 3. Распределение высот
axes[2].hist(heights, bins=20, alpha=0.7, color='lightgreen', edgecolor='black')
axes[2].axvline(np.mean(heights), color='red', linestyle='--', label=f'Среднее: {np.mean(heights):.1f}')
axes[2].set_xlabel('Высота (пиксели)')
axes[2].set_ylabel('Частота')
axes[2].set_title('Распределение высоты изображений')
axes[2].legend()

plt.suptitle('Анализ датасета', fontsize=16, y=1.05)
plt.tight_layout()
plt.show()

# Дополнительная визуализация: соотношение сторон
print("\n📐 СООТНОШЕНИЕ СТОРОН:")
ratios = [w / h for w, h in zip(widths, heights)]

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Гистограмма соотношений
axes[0].hist(ratios, bins=20, alpha=0.7, color='orange', edgecolor='black')
axes[0].axvline(np.mean(ratios), color='red', linestyle='--',
                label=f'Среднее: {np.mean(ratios):.2f}')
axes[0].set_xlabel('Соотношение сторон (ширина/высота)')
axes[0].set_ylabel('Частота')
axes[0].set_title('Распределение соотношений сторон')
axes[0].legend()

# Scatter plot размеров
scatter = axes[1].scatter(widths, heights, alpha=0.5, s=10)
axes[1].set_xlabel('Ширина (пиксели)')
axes[1].set_ylabel('Высота (пиксели)')
axes[1].set_title('Размеры изображений')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print(f"   Среднее соотношение сторон: {np.mean(ratios):.2f}")
print(f"   Стандартное отклонение соотношений: {np.std(ratios):.2f}")