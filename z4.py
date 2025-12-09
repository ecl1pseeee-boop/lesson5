from augmentations_basics.datasets import CustomImageDataset

print("\n" + "=" * 60)
print("ЗАДАНИЕ 4: Pipeline аугментаций")
print("=" * 60)

from torchvision import transforms
import json
import numpy as np
import matplotlib.pyplot as plt
import torch


DATA_PATH = "data/train"
class AugmentationPipeline:
    """Гибкий пайплайн для управления аугментациями"""

    def __init__(self, name="default"):
        self.name = name
        self.augmentations = {}
        self.transform_list = []

    def add_augmentation(self, name, aug_func, **params):
        """Добавляет аугментацию в пайплайн"""
        self.augmentations[name] = {
            'function': aug_func,
            'params': params,
            'enabled': True
        }
        print(f"✓ Добавлена аугментация: {name}")

    def remove_augmentation(self, name):
        """Удаляет аугментацию из пайплайна"""
        if name in self.augmentations:
            del self.augmentations[name]
            print(f"✗ Удалена аугментация: {name}")
        else:
            print(f"⚠ Аугментация '{name}' не найдена")

    def enable_augmentation(self, name, enabled=True):
        """Включает/выключает аугментацию"""
        if name in self.augmentations:
            self.augmentations[name]['enabled'] = enabled
            status = "включена" if enabled else "выключена"
            print(f"↻ Аугментация '{name}' {status}")

    def get_augmentations(self):
        """Возвращает список всех аугментаций"""
        return list(self.augmentations.keys())

    def get_augmentation_info(self, name=None):
        """Возвращает информацию об аугментациях"""
        if name:
            if name in self.augmentations:
                return self.augmentations[name]
            return None

        info = {}
        for name, aug in self.augmentations.items():
            info[name] = {
                'enabled': aug['enabled'],
                'params': aug['params']
            }
        return info

    def apply(self, image, return_steps=False):
        """Применяет все включенные аугментации к изображению"""
        if isinstance(image, torch.Tensor):
            # Конвертируем тензор в PIL для применения аугментаций
            image_pil = transforms.ToPILImage()(image)
        else:
            image_pil = image

        steps = []
        result = image_pil.copy()

        # Применяем аугментации в порядке добавления
        for name, aug in self.augmentations.items():
            if aug['enabled']:
                try:
                    result = aug['function'](result, **aug['params'])
                    steps.append(name)
                except Exception as e:
                    print(f"Ошибка при применении '{name}': {e}")

        if return_steps:
            return result, steps
        return result

    def save_config(self, filepath):
        """Сохраняет конфигурацию пайплайна в файл"""
        config = {
            'name': self.name,
            'augmentations': self.augmentations
        }
        # Не можем сохранить функции, только названия и параметры
        config_light = {
            'name': self.name,
            'augmentations': {
                name: {
                    'params': aug['params'],
                    'enabled': aug['enabled']
                }
                for name, aug in self.augmentations.items()
            }
        }

        with open(filepath, 'w') as f:
            json.dump(config_light, f, indent=2)
        print(f"💾 Конфигурация сохранена: {filepath}")

    def load_config(self, filepath):
        """Загружает конфигурацию пайплайна из файла"""
        print(f"⚠ Загрузка конфигураций требует ручной настройки функций")
        print(f"  Используйте load_config как шаблон и определите функции")


# Создаем несколько конфигураций аугментаций
print("\n1. Создание конфигураций аугментаций")

# Конфигурация LIGHT (легкие аугментации)
light_pipeline = AugmentationPipeline(name="light_augs")
light_pipeline.add_augmentation(
    "random_horizontal_flip",
    transforms.RandomHorizontalFlip,
    p=0.3
)
light_pipeline.add_augmentation(
    "random_rotation",
    transforms.RandomRotation,
    degrees=10
)
light_pipeline.add_augmentation(
    "color_jitter_light",
    transforms.ColorJitter,
    brightness=0.1,
    contrast=0.1
)

# Конфигурация MEDIUM (средние аугментации)
medium_pipeline = AugmentationPipeline(name="medium_augs")
medium_pipeline.add_augmentation(
    "random_horizontal_flip",
    transforms.RandomHorizontalFlip,
    p=0.5
)
medium_pipeline.add_augmentation(
    "random_rotation",
    transforms.RandomRotation,
    degrees=15
)
medium_pipeline.add_augmentation(
    "color_jitter",
    transforms.ColorJitter,
    brightness=0.2,
    contrast=0.2,
    saturation=0.2
)
medium_pipeline.add_augmentation(
    "random_crop",
    transforms.RandomResizedCrop,
    size=(224, 224),
    scale=(0.8, 1.0)
)

# Конфигурация HEAVY (сильные аугментации)
heavy_pipeline = AugmentationPipeline(name="heavy_augs")
heavy_pipeline.add_augmentation(
    "random_horizontal_flip",
    transforms.RandomHorizontalFlip,
    p=0.5
)
heavy_pipeline.add_augmentation(
    "random_rotation",
    transforms.RandomRotation,
    degrees=30
)
heavy_pipeline.add_augmentation(
    "color_jitter_strong",
    transforms.ColorJitter,
    brightness=0.3,
    contrast=0.3,
    saturation=0.3,
    hue=0.1
)
heavy_pipeline.add_augmentation(
    "random_crop",
    transforms.RandomResizedCrop,
    size=(224, 224),
    scale=(0.7, 1.0)
)
heavy_pipeline.add_augmentation(
    "random_perspective",
    transforms.RandomPerspective,
    distortion_scale=0.3,
    p=0.5
)
heavy_pipeline.add_augmentation(
    "random_grayscale",
    transforms.RandomGrayscale,
    p=0.2
)

print("\n2. Информация о конфигурациях:")
print(f"   Light pipeline: {light_pipeline.get_augmentations()}")
print(f"   Medium pipeline: {medium_pipeline.get_augmentations()}")
print(f"   Heavy pipeline: {heavy_pipeline.get_augmentations()}")

# Тестируем конфигурации на изображениях
print("\n3. Тестирование конфигураций на изображениях")

# Создаем датасет без аугментаций
basic_dataset = CustomImageDataset(
    root_dir=DATA_PATH,
    transform=None,  # Без аугментаций
    target_size=(224, 224)
)

# Выбираем несколько изображений для демонстрации
demo_images = []
demo_labels = []
for i in range(5):
    img_pil, label = basic_dataset[i]
    demo_images.append(img_pil)
    demo_labels.append(label)

# Применяем разные конфигурации
pipelines = {
    "Light": light_pipeline,
    "Medium": medium_pipeline,
    "Heavy": heavy_pipeline
}

print("\n4. Визуализация результатов аугментаций")
fig, axes = plt.subplots(5, 4, figsize=(16, 18))

for i, (orig_img, label) in enumerate(zip(demo_images, demo_labels)):
    # Оригинал
    axes[i, 0].imshow(orig_img)
    axes[i, 0].set_title(f"Оригинал\nКласс: {basic_dataset.classes[label]}")
    axes[i, 0].axis('off')

    # Применяем каждую конфигурацию
    for j, (pipeline_name, pipeline) in enumerate(pipelines.items()):
        aug_img, steps = pipeline.apply(orig_img, return_steps=True)
        axes[i, j + 1].imshow(aug_img)
        axes[i, j + 1].set_title(f"{pipeline_name}\n({len(steps)} ауг.)")
        axes[i, j + 1].axis('off')

plt.suptitle('Сравнение конфигураций аугментаций', fontsize=20, y=1.02)
plt.tight_layout()
plt.show()

# Сохраняем результаты аугментаций
print("\n5. Сохранение результатов аугментаций")
import os
from datetime import datetime

# Создаем директорию для сохранения
save_dir = f"augmentation_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
os.makedirs(save_dir, exist_ok=True)

# Сохраняем примеры для каждой конфигурации
print(f"Сохранение в директорию: {save_dir}")

for pipeline_name, pipeline in pipelines.items():
    pipeline_dir = os.path.join(save_dir, pipeline_name.lower())
    os.makedirs(pipeline_dir, exist_ok=True)

    # Сохраняем 3 примера
    for i in range(3):
        orig_img, label = basic_dataset[i]

        # Сохраняем оригинал (только один раз)
        if pipeline_name == "Light":
            orig_path = os.path.join(pipeline_dir, f"original_{i}.jpg")
            orig_img.save(orig_path)

        # Применяем аугментации и сохраняем
        aug_img = pipeline.apply(orig_img)
        aug_path = os.path.join(pipeline_dir, f"augmented_{i}.jpg")
        aug_img.save(aug_path)

    # Сохраняем конфигурацию
    config_path = os.path.join(pipeline_dir, "config.json")
    pipeline.save_config(config_path)

    print(f"   ✓ {pipeline_name}: сохранено 3 изображения + конфигурация")

# Создаем сводный отчет
print("\n6. Создание сводного отчета")
report = {
    "dataset_info": {
        "path": DATA_PATH,
        "total_classes": len(basic_dataset.classes),
        "total_images": len(basic_dataset),
        "class_names": basic_dataset.classes
    },
    "pipelines": {}
}

for pipeline_name, pipeline in pipelines.items():
    report["pipelines"][pipeline_name] = {
        "num_augmentations": len(pipeline.get_augmentations()),
        "augmentations": pipeline.get_augmentations()
    }

# Сохраняем отчет
report_path = os.path.join(save_dir, "summary_report.json")
with open(report_path, 'w', encoding='utf-8') as f:
    json.dump(report, f, indent=2, ensure_ascii=False)

print(f"\n📋 СВОДНЫЙ ОТЧЕТ:")
print(f"   Директория с результатами: {save_dir}")
print(f"   Датасет: {report['dataset_info']['total_images']} изображений, "
      f"{report['dataset_info']['total_classes']} классов")
print(f"   Конфигурации: Light, Medium, Heavy")
print(f"   Сохранено: примеры изображений + конфигурации JSON")

# Демонстрация управления пайплайном
print("\n7. Демонстрация управления пайплайном")

# Создаем новый пайплайн
demo_pipeline = AugmentationPipeline(name="demo")
demo_pipeline.add_augmentation("flip", transforms.RandomHorizontalFlip, p=0.5)
demo_pipeline.add_augmentation("rotate", transforms.RandomRotation, degrees=15)
demo_pipeline.add_augmentation("jitter", transforms.ColorJitter, brightness=0.2)

print(f"\n   Исходные аугментации: {demo_pipeline.get_augmentations()}")

# Включаем/выключаем аугментации
demo_pipeline.enable_augmentation("rotate", False)
print(f"   После отключения rotate: {demo_pipeline.get_augmentations()}")

# Удаляем аугментацию
demo_pipeline.remove_augmentation("jitter")
print(f"   После удаления jitter: {demo_pipeline.get_augmentations()}")
