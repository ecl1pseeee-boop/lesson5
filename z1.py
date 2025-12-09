import torch
import matplotlib.pyplot as plt
from torchvision import transforms
from torch.utils.data import DataLoader
from augmentations_basics.datasets import CustomImageDataset
import numpy as np

# Путь к данным
DATA_PATH = "data/train"

# 1. Создаем пайплайн стандартных аугментаций torchvision
basic_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

# Создаем отдельные аугментации для демонстрации
individual_augmentations = {
    "RandomHorizontalFlip": transforms.RandomHorizontalFlip(p=1.0),
    "RandomRotation": transforms.RandomRotation(degrees=30),
    "ColorJitter": transforms.ColorJitter(brightness=0.5, contrast=0.5, saturation=0.5, hue=0.3),
    "RandomCrop": transforms.RandomCrop(size=(180, 180)),
    "RandomGrayscale": transforms.RandomGrayscale(p=1.0),
    "RandomAffine": transforms.RandomAffine(degrees=0, translate=(0.2, 0.2)),
    "RandomPerspective": transforms.RandomPerspective(distortion_scale=0.5, p=1.0)
}

# Комбинированный пайплайн аугментаций
combined_augmentation = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
    transforms.ToTensor()
])

# 2. Загружаем датасет
print(f"Загрузка датасета из {DATA_PATH}...")
dataset = CustomImageDataset(
    root_dir=DATA_PATH,
    transform=basic_transform,
    target_size=(224, 224)
)

print(f"Найдено классов: {len(dataset.classes)}")
print(f"Классы: {dataset.classes}")
print(f"Всего изображений: {len(dataset)}")

# 3. Выбираем по одному изображению из разных классов
class_images = {}
class_indices = {}

for idx, (img, label) in enumerate(dataset):
    if label not in class_images and len(class_images) < 5:
        class_images[label] = img
        class_indices[label] = idx
    if len(class_images) >= 5:
        break

print(f"\nВыбраны изображения из {len(class_images)} классов")

# 4. Визуализация оригинальных изображений
print("\n1. Оригинальные изображения:")
fig, axes = plt.subplots(1, 5, figsize=(15, 3))
for i, (label, img) in enumerate(class_images.items()):
    img_np = img.numpy().transpose(1, 2, 0)
    img_np = np.clip(img_np, 0, 1)
    axes[i].imshow(img_np)
    axes[i].set_title(f"Class: {dataset.classes[label]}")
    axes[i].axis('off')
plt.suptitle("Оригинальные изображения из разных классов", fontsize=16, y=1.05)
plt.tight_layout()
plt.show()

# 5. Применяем и визуализируем каждую аугментацию отдельно
print("\n2. Демонстрация отдельных аугментаций:")
selected_img = list(class_images.values())[0]  # Берем первое изображение для демонстрации

for aug_name, augmentation in individual_augmentations.items():
    # Применяем аугментацию
    if isinstance(augmentation, (transforms.RandomCrop, transforms.RandomResizedCrop)):
        # Для кропа сначала нужно преобразовать в PIL
        from PIL import Image

        img_pil = transforms.ToPILImage()(selected_img)
        augmented_img = transforms.ToTensor()(augmentation(img_pil))
    else:
        augmented_img = augmentation(selected_img)

    # Визуализируем
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    # Оригинал
    orig_np = selected_img.numpy().transpose(1, 2, 0)
    orig_np = np.clip(orig_np, 0, 1)
    axes[0].imshow(orig_np)
    axes[0].set_title("Оригинал")
    axes[0].axis('off')

    # Аугментированное
    aug_np = augmented_img.numpy().transpose(1, 2, 0)
    aug_np = np.clip(aug_np, 0, 1)
    axes[1].imshow(aug_np)
    axes[1].set_title(f"{aug_name}")
    axes[1].axis('off')

    plt.suptitle(f"Аугментация: {aug_name}", fontsize=14, y=0.98)
    plt.tight_layout()
    plt.show()

# 6. Применяем все аугментации вместе
print("\n3. Применение всех аугментаций вместе:")
print("Пайплайн аугментаций:")
for i, transform in enumerate(combined_augmentation.transforms):
    print(f"  {i + 1}. {transform}")

# Применяем комбинированные аугментации к нескольким изображениям
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, (label, original_img) in enumerate(list(class_images.items())[:5]):
    # Оригинал
    orig_np = original_img.numpy().transpose(1, 2, 0)
    orig_np = np.clip(orig_np, 0, 1)
    axes[0, i].imshow(orig_np)
    axes[0, i].set_title(f"Оригинал\n{dataset.classes[label]}")
    axes[0, i].axis('off')

    # Применяем комбинированные аугментации
    # Нужно преобразовать тензор в PIL для применения трансформаций
    img_pil = transforms.ToPILImage()(original_img)
    augmented_img = combined_augmentation(img_pil)

    # Визуализируем результат
    aug_np = augmented_img.numpy().transpose(1, 2, 0)
    aug_np = np.clip(aug_np, 0, 1)
    axes[1, i].imshow(aug_np)
    axes[1, i].set_title("Все аугментации")
    axes[1, i].axis('off')

plt.suptitle("Сравнение оригинальных и аугментированных изображений", fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

# 7. Демонстрация случайности аугментаций (применяем к одному изображению несколько раз)
print("\n4. Демонстрация случайности аугментаций (5 разных применений к одному изображению):")
test_img = list(class_images.values())[0]

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

# Оригинал
orig_np = test_img.numpy().transpose(1, 2, 0)
orig_np = np.clip(orig_np, 0, 1)
axes[0, 0].imshow(orig_np)
axes[0, 0].set_title("Оригинал")
axes[0, 0].axis('off')

# 5 разных аугментированных версий
for i in range(5):
    row = (i + 1) // 3
    col = (i + 1) % 3

    # Применяем аугментации
    img_pil = transforms.ToPILImage()(test_img)
    augmented_img = combined_augmentation(img_pil)

    # Визуализируем
    aug_np = augmented_img.numpy().transpose(1, 2, 0)
    aug_np = np.clip(aug_np, 0, 1)
    axes[row, col].imshow(aug_np)
    axes[row, col].set_title(f"Версия {i + 1}")
    axes[row, col].axis('off')

plt.suptitle("Случайность аугментаций: 5 разных применений к одному изображению",
             fontsize=16, y=1.02)
plt.tight_layout()
plt.show()

# 8. Создаем DataLoader с аугментациями для тренировки
print("\n5. Создание DataLoader с аугментациями:")
train_dataset = CustomImageDataset(
    root_dir=DATA_PATH,
    transform=combined_augmentation,
    target_size=(224, 224)
)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=2
)

# Визуализируем батч из DataLoader
print("Визуализация батча из DataLoader с аугментациями:")
for batch_idx, (images, labels) in enumerate(train_loader):
    if batch_idx == 0:
        fig, axes = plt.subplots(2, 4, figsize=(12, 6))
        for i in range(min(8, len(images))):
            row = i // 4
            col = i % 4

            img_np = images[i].numpy().transpose(1, 2, 0)
            img_np = np.clip(img_np, 0, 1)
            axes[row, col].imshow(img_np)
            axes[row, col].set_title(f"Label: {labels[i].item()}")
            axes[row, col].axis('off')

        plt.suptitle("Батч из DataLoader с примененными аугментациями", fontsize=16, y=1.02)
        plt.tight_layout()
        plt.show()
        break
