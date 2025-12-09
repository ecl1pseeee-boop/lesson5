print("=" * 60)
print("ЗАДАНИЕ 5: Эксперимент с размерами изображений")
print("=" * 60)

import time
import psutil
import os
import gc
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms
from augmentations_basics.datasets import CustomImageDataset
import pandas as pd
import warnings

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_PATH = "data/train"

warnings.filterwarnings('ignore')


# Функция для измерения использования памяти
def get_memory_usage():
    """Возвращает использование памяти в МБ"""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / 1024 / 1024  # В МБ


# Функция для проведения эксперимента с одним размером
def run_experiment_for_size(img_size, num_images=100):
    """
    Проводит эксперимент для заданного размера изображений

    Args:
        img_size (tuple): Размер изображения (width, height)
        num_images (int): Количество изображений для обработки

    Returns:
        dict: Результаты эксперимента
    """
    print(f"\n🔍 Тестируем размер: {img_size[0]}x{img_size[1]}")

    # Создаем пайплайн аугментаций для эксперимента
    augmentation_pipeline = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Загружаем датасет с указанным размером
    dataset = CustomImageDataset(
        root_dir=DATA_PATH,
        transform=augmentation_pipeline,
        target_size=img_size
    )

    # Ограничиваем количество изображений для теста
    if len(dataset) > num_images:
        from torch.utils.data import Subset
        indices = list(range(num_images))
        dataset = Subset(dataset, indices)

    # Создаем DataLoader
    dataloader = DataLoader(
        dataset,
        batch_size=16,  # Стандартный размер батча
        shuffle=False,
        num_workers=0  # Отключаем многопоточность для точных измерений
    )

    # Измеряем использование памяти до эксперимента
    initial_memory = get_memory_usage()

    # Измеряем время загрузки
    load_times = []
    process_times = []
    total_memory_usage = []

    print("   Запускаем обработку изображений...")

    # Обрабатываем изображения
    for batch_idx, (images, labels) in enumerate(dataloader):
        batch_start_time = time.time()

        # Измеряем время обработки (имитация аугментаций)
        process_start = time.time()

        # Симуляция дополнительной обработки
        with torch.no_grad():
            # Простые операции для имитации обработки
            images_processed = images * 0.5 + 0.5  # Денормализация
            images_processed = torch.clamp(images_processed, 0, 1)

        process_time = time.time() - process_start
        batch_load_time = time.time() - batch_start_time

        load_times.append(batch_load_time)
        process_times.append(process_time)

        # Измеряем память после обработки батча
        current_memory = get_memory_usage()
        total_memory_usage.append(current_memory)

        # Очищаем память
        del images, labels, images_processed
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Вычисляем статистику
    avg_load_time = np.mean(load_times) * 1000  # в мс
    avg_process_time = np.mean(process_times) * 1000  # в мс
    max_memory = np.max(total_memory_usage) - initial_memory

    # Измеряем размер одного изображения в памяти
    single_image_size = (img_size[0] * img_size[1] * 3 * 4) / (1024 * 1024)  # в МБ

    # Выводим результаты
    print(f"   ✓ Завершено: {len(dataset)} изображений")
    print(f"   ⏱️  Среднее время загрузки: {avg_load_time:.2f} мс")
    print(f"   ⏱️  Среднее время обработки: {avg_process_time:.2f} мс")
    print(f"   💾 Максимальное использование памяти: {max_memory:.2f} МБ")
    print(f"   💾 Размер одного изображения: {single_image_size:.2f} МБ")

    return {
        'size': f"{img_size[0]}x{img_size[1]}",
        'width': img_size[0],
        'height': img_size[1],
        'pixels': img_size[0] * img_size[1],
        'avg_load_time_ms': avg_load_time,
        'avg_process_time_ms': avg_process_time,
        'total_time_ms': avg_load_time + avg_process_time,
        'max_memory_mb': max_memory,
        'single_image_mb': single_image_size,
        'num_images': len(dataset)
    }


# Проводим эксперименты с разными размерами
print("\n🚀 НАЧИНАЕМ ЭКСПЕРИМЕНТ С РАЗМЕРАМИ")
print("=" * 40)

# Определяем размеры для тестирования
sizes_to_test = [
    (64, 64),  # Очень маленький
    (128, 128),  # Маленький
    (224, 224),  # Стандартный для CNN
    (384, 384),  # Большой
    (512, 512),  # Очень большой
]

results = []

# Проводим эксперимент для каждого размера
for img_size in sizes_to_test:
    result = run_experiment_for_size(img_size, num_images=100)
    results.append(result)

# Создаем DataFrame с результатами
df_results = pd.DataFrame(results)

print("\n📊 РЕЗУЛЬТАТЫ ЭКСПЕРИМЕНТА:")
print("=" * 60)
print(df_results.to_string())

# Визуализация результатов
print("\n📈 ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ")
print("=" * 40)

# Создаем графики
fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# 1. Время загрузки от размера изображения
axes[0, 0].plot(df_results['pixels'], df_results['avg_load_time_ms'],
                'o-', linewidth=2, markersize=8, color='blue')
axes[0, 0].set_xlabel('Количество пикселей')
axes[0, 0].set_ylabel('Время загрузки (мс)')
axes[0, 0].set_title('Время загрузки от размера')
axes[0, 0].grid(True, alpha=0.3)

# Добавляем аннотации с размерами
for idx, row in df_results.iterrows():
    axes[0, 0].annotate(row['size'],
                        (row['pixels'], row['avg_load_time_ms']),
                        textcoords="offset points",
                        xytext=(0, 10),
                        ha='center',
                        fontsize=8)

# 2. Время обработки от размера изображения
axes[0, 1].plot(df_results['pixels'], df_results['avg_process_time_ms'],
                's-', linewidth=2, markersize=8, color='green')
axes[0, 1].set_xlabel('Количество пикселей')
axes[0, 1].set_ylabel('Время обработки (мс)')
axes[0, 1].set_title('Время обработки от размера')
axes[0, 1].grid(True, alpha=0.3)

# 3. Общее время от размера изображения
axes[0, 2].plot(df_results['pixels'], df_results['total_time_ms'],
                '^-', linewidth=2, markersize=8, color='red')
axes[0, 2].set_xlabel('Количество пикселей')
axes[0, 2].set_ylabel('Общее время (мс)')
axes[0, 2].set_title('Общее время от размера')
axes[0, 2].grid(True, alpha=0.3)

# 4. Использование памяти от размера
axes[1, 0].plot(df_results['pixels'], df_results['max_memory_mb'],
                'D-', linewidth=2, markersize=8, color='purple')
axes[1, 0].set_xlabel('Количество пикселей')
axes[1, 0].set_ylabel('Память (МБ)')
axes[1, 0].set_title('Использование памяти от размера')
axes[1, 0].grid(True, alpha=0.3)

# 5. Размер одного изображения в памяти
axes[1, 1].bar(df_results['size'], df_results['single_image_mb'],
               color='orange', alpha=0.7)
axes[1, 1].set_xlabel('Размер изображения')
axes[1, 1].set_ylabel('Память (МБ)')
axes[1, 1].set_title('Размер одного изображения в памяти')
axes[1, 1].tick_params(axis='x', rotation=45)
axes[1, 1].grid(True, alpha=0.3, axis='y')

# 6. Соотношение времени загрузки и обработки
x = np.arange(len(df_results))
width = 0.35
axes[1, 2].bar(x - width / 2, df_results['avg_load_time_ms'],
               width, label='Загрузка', color='blue', alpha=0.7)
axes[1, 2].bar(x + width / 2, df_results['avg_process_time_ms'],
               width, label='Обработка', color='green', alpha=0.7)
axes[1, 2].set_xlabel('Размер изображения')
axes[1, 2].set_ylabel('Время (мс)')
axes[1, 2].set_title('Загрузка vs Обработка')
axes[1, 2].set_xticks(x)
axes[1, 2].set_xticklabels(df_results['size'], rotation=45)
axes[1, 2].legend()
axes[1, 2].grid(True, alpha=0.3, axis='y')

plt.suptitle('Эксперимент: зависимость производительности от размера изображений',
             fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

# Дополнительный анализ: логарифмическая шкала
print("\n📊 АНАЛИЗ В ЛОГАРИФМИЧЕСКОЙ ШКАЛЕ")
print("=" * 40)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# Логарифмическая шкала для времени
axes[0].loglog(df_results['pixels'], df_results['total_time_ms'],
               'o-', linewidth=2, markersize=8, color='darkred')
axes[0].set_xlabel('Количество пикселей (log scale)')
axes[0].set_ylabel('Общее время (мс, log scale)')
axes[0].set_title('Время vs Размер (логарифмическая шкала)')
axes[0].grid(True, alpha=0.3, which='both')

# Логарифмическая шкала для памяти
axes[1].loglog(df_results['pixels'], df_results['max_memory_mb'],
               's-', linewidth=2, markersize=8, color='darkblue')
axes[1].set_xlabel('Количество пикселей (log scale)')
axes[1].set_ylabel('Память (МБ, log scale)')
axes[1].set_title('Память vs Размер (логарифмическая шкала)')
axes[1].grid(True, alpha=0.3, which='both')

plt.tight_layout()
plt.show()

# Анализ трендов и выводы
print("\n📈 АНАЛИЗ ТРЕНДОВ И ВЫВОДЫ")
print("=" * 40)


# Вычисляем коэффициенты роста
def calculate_growth_rates(df, column):
    """Вычисляет коэффициент роста между последовательными размерами"""
    rates = []
    for i in range(1, len(df)):
        growth = df[column].iloc[i] / df[column].iloc[i - 1]
        pixel_growth = df['pixels'].iloc[i] / df['pixels'].iloc[i - 1]
        rates.append({
            'from': df['size'].iloc[i - 1],
            'to': df['size'].iloc[i],
            'pixel_growth': f"{pixel_growth:.1f}x",
            f'{column}_growth': f"{growth:.1f}x"
        })
    return pd.DataFrame(rates)


# Анализ роста времени
time_growth = calculate_growth_rates(df_results, 'total_time_ms')
memory_growth = calculate_growth_rates(df_results, 'max_memory_mb')

print("\n📈 РОСТ ВРЕМЕНИ ОБРАБОТКИ:")
print(time_growth.to_string(index=False))

print("\n📈 РОСТ ИСПОЛЬЗОВАНИЯ ПАМЯТИ:")
print(memory_growth.to_string(index=False))

# Практические рекомендации
print("\n💡 ПРАКТИЧЕСКИЕ РЕКОМЕНДАЦИИ:")
print("=" * 40)

# Находим оптимальный размер по критерию производительность/качество
df_results['efficiency_score'] = df_results['pixels'] / df_results['total_time_ms']

best_size_idx = df_results['efficiency_score'].idxmax()
best_size = df_results.loc[best_size_idx]

print(f"\n🎯 ОПТИМАЛЬНЫЙ РАЗМЕР: {best_size['size']}")
print(f"   • Эффективность: {best_size['efficiency_score']:.2f} пикселей/мс")
print(f"   • Общее время: {best_size['total_time_ms']:.2f} мс")
print(f"   • Память: {best_size['max_memory_mb']:.2f} МБ")

# Сохраняем результаты эксперимента
print("\n💾 СОХРАНЕНИЕ РЕЗУЛЬТАТОВ")
print("=" * 40)

import json
from datetime import datetime

# Создаем директорию для результатов
exp_dir = f"size_experiment_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(exp_dir, exist_ok=True)

# Сохраняем результаты в CSV
csv_path = os.path.join(exp_dir, "experiment_results.csv")
df_results.to_csv(csv_path, index=False, encoding='utf-8')

# Сохраняем подробный отчет
report = {
    "experiment_info": {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "dataset_path": DATA_PATH,
        "num_images_per_size": 100,
        "sizes_tested": [f"{w}x{h}" for w, h in sizes_to_test]
    },
    "summary": {
        "fastest_size": df_results.loc[df_results['total_time_ms'].idxmin()]['size'],
        "smallest_memory": df_results.loc[df_results['max_memory_mb'].idxmin()]['size'],
        "most_efficient": best_size['size']
    },
    "detailed_results": df_results.to_dict('records'),
    "recommendations": [
        {
            "use_case": "Быстрое тестирование моделей",
            "recommended_size": "64x64",
            "reason": "Минимальное время обработки"
        },
        {
            "use_case": "Стандартное обучение CNN",
            "recommended_size": "224x224",
            "reason": "Оптимальный баланс качество/производительность"
        },
        {
            "use_case": "Высокая точность распознавания",
            "recommended_size": "384x384",
            "reason": "Хорошая детализация при разумных ресурсах"
        }
    ]
}

# Сохраняем отчет в JSON
json_path = os.path.join(exp_dir, "experiment_report.json")
with open(json_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)
print(f"\n📁 Все результаты сохранены в: {exp_dir}")