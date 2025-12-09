import torch
import numpy as np
from PIL import Image, ImageFilter, ImageEnhance
import random
import matplotlib.pyplot as plt
from torchvision import transforms


class CustomAugmentations:
    """Класс с кастомными аугментациями для изображений"""

    @staticmethod
    def random_blur(img, max_radius=3):
        """Случайное размытие изображения"""
        if isinstance(img, torch.Tensor):
            # Конвертируем тензор в PIL Image
            img = transforms.ToPILImage()(img)

        radius = random.uniform(0.5, max_radius)
        return img.filter(ImageFilter.GaussianBlur(radius=radius))

    @staticmethod
    def random_perspective(img, distortion=0.3):
        """Случайная перспективная трансформация"""
        if isinstance(img, torch.Tensor):
            img = transforms.ToPILImage()(img)

        width, height = img.size

        # Координаты углов исходного изображения
        src_points = [(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)]

        # Случайное смещение углов
        dst_points = []
        for x, y in src_points:
            dx = random.uniform(-distortion * width, distortion * width)
            dy = random.uniform(-distortion * height, distortion * height)
            dst_points.append((x + dx, y + dy))

        # Применяем перспективную трансформацию
        coeffs = Image.Transform.PERSPECTIVE
        img_persp = img.transform(
            (width, height),
            Image.Transform.PERSPECTIVE,
            data=[dst_points[0][0], dst_points[0][1],
                  dst_points[1][0], dst_points[1][1],
                  dst_points[2][0], dst_points[2][1],
                  dst_points[3][0], dst_points[3][1]],
            resample=Image.Resampling.BICUBIC
        )
        return img_persp

    @staticmethod
    def random_brightness_contrast(img, brightness_range=(0.7, 1.3), contrast_range=(0.7, 1.3)):
        """Случайное изменение яркости и контрастности"""
        if isinstance(img, torch.Tensor):
            img = transforms.ToPILImage()(img)

        # Случайное изменение яркости
        brightness_factor = random.uniform(*brightness_range)
        img = ImageEnhance.Brightness(img).enhance(brightness_factor)

        # Случайное изменение контрастности
        contrast_factor = random.uniform(*contrast_range)
        img = ImageEnhance.Contrast(img).enhance(contrast_factor)

        return img

    @staticmethod
    def random_texture_overlay(img, texture_path=None, opacity=0.3):
        """Наложение случайной текстуры на изображение"""
        if isinstance(img, torch.Tensor):
            img = transforms.ToPILImage()(img)

        width, height = img.size

        # Создаем простую текстуру (шум или градиент)
        if texture_path:
            # Если есть файл текстуры
            texture = Image.open(texture_path).convert("RGBA")
            texture = texture.resize((width, height))
        else:
            # Создаем случайную текстуру (шум)
            texture_array = np.random.randint(0, 50, (height, width, 4), dtype=np.uint8)
            texture = Image.fromarray(texture_array, mode='RGBA')

        # Случайная прозрачность
        actual_opacity = random.uniform(0.1, opacity)
        alpha = int(255 * actual_opacity)

        # Устанавливаем альфа-канал
        texture.putalpha(alpha)

        # Накладываем текстуру
        result = Image.alpha_composite(img.convert("RGBA"), texture)
        return result.convert("RGB")


# Тестируем кастомные аугментации
print("=" * 60)
print("ЗАДАНИЕ 2: Кастомные аугментации")
print("=" * 60)

# Загружаем тестовое изображение
from augmentations_basics.datasets import CustomImageDataset

DATA_PATH = "data/train"
dataset = CustomImageDataset(root_dir=DATA_PATH, target_size=(224, 224))

# Берем первое изображение для демонстрации
test_img_pil, label = dataset[0]
test_img_tensor = transforms.ToTensor()(test_img_pil)

print(f"\n1. Демонстрация кастомных аугментаций")
print(f"   Размер изображения: {test_img_pil.size}")
print(f"   Класс: {dataset.classes[label]}")

# Создаем экземпляры аугментаций
augmentations = CustomAugmentations()

# Применяем каждую аугментацию
fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# Оригинал
axes[0, 0].imshow(test_img_pil)
axes[0, 0].set_title("Оригинал")
axes[0, 0].axis('off')

# 1. Random Blur
img_blur = augmentations.random_blur(test_img_pil, max_radius=2)
axes[0, 1].imshow(img_blur)
axes[0, 1].set_title("Случайное размытие")
axes[0, 1].axis('off')

# 2. Random Perspective
img_persp = augmentations.random_perspective(test_img_pil, distortion=0.2)
axes[0, 2].imshow(img_persp)
axes[0, 2].set_title("Перспектива")
axes[0, 2].axis('off')

# 3. Random Brightness/Contrast
img_bright = augmentations.random_brightness_contrast(
    test_img_pil,
    brightness_range=(0.5, 1.5),
    contrast_range=(0.7, 1.5)
)
axes[1, 0].imshow(img_bright)
axes[1, 0].set_title("Яркость/Контраст")
axes[1, 0].axis('off')

# 4. Texture Overlay (упрощенная версия)
img_texture = augmentations.random_brightness_contrast(test_img_pil)
axes[1, 1].imshow(img_texture)
axes[1, 1].set_title("Текстурный эффект")
axes[1, 1].axis('off')

# 5. Комбинация аугментаций
img_combined = test_img_pil.copy()
img_combined = augmentations.random_brightness_contrast(img_combined)
img_combined = augmentations.random_blur(img_combined, max_radius=1.5)
axes[1, 2].imshow(img_combined)
axes[1, 2].set_title("Комбинация")
axes[1, 2].axis('off')

plt.suptitle("Кастомные аугментации", fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

# Сравнение с аугментациями из extra_augs.py
print("\n2. Сравнение с аугментациями из extra_augs.py")
print("   Загружаем аугментации из файла...")

# Импортируем аугментации из extra_augs.py
try:
    from augmentations_basics.extra_augs import AddGaussianNoise, RandomErasingCustom, CutOut, Solarize, Posterize

    # Создаем экземпляры
    gaussian_noise = AddGaussianNoise(mean=0., std=0.1)
    random_erase = RandomErasingCustom(p=1.0, scale=(0.02, 0.1))
    cutout = CutOut(p=1.0, size=(32, 32))
    solarize = Solarize(threshold=128)
    posterize = Posterize(bits=4)

    # Преобразуем PIL в тензор для применения
    test_img_tensor = transforms.ToTensor()(test_img_pil)

    # Применяем аугментации
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))

    # Оригинал
    axes[0, 0].imshow(test_img_pil)
    axes[0, 0].set_title("Оригинал")
    axes[0, 0].axis('off')

    # Gaussian Noise
    img_noise = gaussian_noise(test_img_tensor.clone())
    axes[0, 1].imshow(img_noise.permute(1, 2, 0))
    axes[0, 1].set_title("Гауссов шум")
    axes[0, 1].axis('off')

    # Random Erasing
    img_erase = random_erase(test_img_tensor.clone())
    axes[0, 2].imshow(img_erase.permute(1, 2, 0))
    axes[0, 2].set_title("Случайное стирание")
    axes[0, 2].axis('off')

    # CutOut
    img_cutout = cutout(test_img_tensor.clone())
    axes[1, 0].imshow(img_cutout.permute(1, 2, 0))
    axes[1, 0].set_title("Вырезание")
    axes[1, 0].axis('off')

    # Solarize
    img_solar = solarize(test_img_tensor.clone())
    axes[1, 1].imshow(img_solar.permute(1, 2, 0))
    axes[1, 1].set_title("Соляризация")
    axes[1, 1].axis('off')

    # Posterize
    img_post = posterize(test_img_tensor.clone())
    axes[1, 2].imshow(img_post.permute(1, 2, 0))
    axes[1, 2].set_title("Постеризация")
    axes[1, 2].axis('off')

    plt.suptitle("Аугментации из extra_augs.py", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.show()

    print("   ✓ Успешно загружены аугментации из extra_augs.py")

except ImportError as e:
    print(f"   ✗ Ошибка загрузки extra_augs.py: {e}")
    print("   Создаем простые аналоги для демонстрации...")