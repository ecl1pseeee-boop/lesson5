import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np

import os
import shutil
import random

from lesson5.augmentations_basics.datasets import CustomImageDataset


def create_validation_split(source_dir='data/train', val_ratio=0.2):
    """
    Создает валидационную выборку из тренировочной
    """
    val_dir = 'data/val'

    # Удаляем старую val папку если существует
    if os.path.exists(val_dir):
        shutil.rmtree(val_dir)

    os.makedirs(val_dir)

    # Получаем список классов
    classes = [d for d in os.listdir(source_dir)
               if os.path.isdir(os.path.join(source_dir, d))]

    print(f"Найдено классов: {len(classes)}")

    for class_name in classes:
        print(f"\nОбработка класса: {class_name}")

        # Создаем папки для класса
        os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

        # Получаем список изображений
        class_dir = os.path.join(source_dir, class_name)
        images = [f for f in os.listdir(class_dir)
                  if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff'))]

        if not images:
            print(f"  Внимание: В классе {class_name} нет изображений!")
            continue

        # Выбираем случайные изображения для валидации
        num_val = max(1, int(len(images) * val_ratio))  # минимум 1 изображение
        val_images = random.sample(images, num_val)

        print(f"  Всего изображений: {len(images)}, для валидации: {num_val}")

        # Перемещаем изображения в val
        for img in val_images:
            src = os.path.join(class_dir, img)
            dst = os.path.join(val_dir, class_name, img)
            shutil.move(src, dst)  # или copy2 если хотите сохранить в train

    print(f"\nВалидационная выборка создана в {val_dir}")
    return val_dir


def train_pretrained_model(model_name='resnet18', num_epochs=10, batch_size=32):
    """
    Дообучение предобученной модели

    Args:
        model_name: имя модели ('resnet18', 'efficientnet_b0', 'mobilenet_v3_small')
        num_epochs: количество эпох
        batch_size: размер батча
    """

    print(f"ОБУЧЕНИЕ МОДЕЛИ: {model_name.upper()}")

    # Проверяем наличие данных
    if not os.path.exists('data/train'):
        raise FileNotFoundError("Папка '../data/train' не найдена!")

    # Проверяем валидационную выборку
    if not os.path.exists('data/val'):
        print("Валидационная выборка не найдена, создаем...")
        create_validation_split('data/train', val_ratio=0.2)

    # Устройство (GPU/CPU)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Используемое устройство: {device}")

    # Аугментации для тренировки
    transform_train = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Преобразования для валидации (без аугментаций)
    transform_val = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Загрузка датасетов
    print("\nЗагрузка датасетов...")
    train_dataset = CustomImageDataset(
        root_dir='data/train',
        transform=transform_train
    )

    val_dataset = CustomImageDataset(
        root_dir='data/val',
        transform=transform_val,
    )

    # Информация о датасетах
    num_classes = len(train_dataset.get_class_names())
    print(f"Количество классов: {num_classes}")
    print(f"Тренировочных изображений: {len(train_dataset)}")
    print(f"Валидационных изображений: {len(val_dataset)}")

    # Создаем DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    # Инициализация модели
    print(f"\nИнициализация модели {model_name}...")

    if model_name == 'resnet18':
        model = models.resnet18(weights='IMAGENET1K_V1')
        model.fc = nn.Linear(model.fc.in_features, num_classes)

    elif model_name == 'efficientnet_b0':
        model = models.efficientnet_b0(weights='IMAGENET1K_V1')
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

    elif model_name == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights='IMAGENET1K_V1')
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, num_classes)

    else:
        raise ValueError(f"Модель {model_name} не поддерживается")

    # Перенос модели на устройство
    model = model.to(device)

    # Функция потерь и оптимизатор
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.1)

    # Логи для визуализации
    train_losses = []
    val_losses = []
    train_accuracies = []
    val_accuracies = []

    # Обучение
    print(f"\nНачало обучения на {num_epochs} эпох...")

    for epoch in range(num_epochs):
        print(f"\nЭпоха {epoch + 1}/{num_epochs}")
        print("-" * 40)

        # Тренировка
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        train_bar = tqdm(train_loader, desc='Тренировка', leave=False)
        for batch_idx, (inputs, labels) in enumerate(train_bar):
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Статистика
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()

            # Обновляем прогресс-бар
            train_bar.set_postfix({
                'loss': loss.item(),
                'acc': 100. * predicted.eq(labels).sum().item() / labels.size(0)
            })

        # Средние значения за эпоху
        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = 100. * train_correct / train_total
        train_losses.append(avg_train_loss)
        train_accuracies.append(train_accuracy)

        # Валидация
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            val_bar = tqdm(val_loader, desc='Валидация', leave=False)
            for inputs, labels in val_bar:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()

                val_bar.set_postfix({
                    'loss': loss.item(),
                    'acc': 100. * predicted.eq(labels).sum().item() / labels.size(0)
                })

        # Средние значения валидации
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100. * val_correct / val_total
        val_losses.append(avg_val_loss)
        val_accuracies.append(val_accuracy)

        # Обновление learning rate
        scheduler.step(avg_val_loss)

        # Вывод статистики
        print(f"Тренировка: Loss: {avg_train_loss:.4f}, Accuracy: {train_accuracy:.2f}%")
        print(f"Валидация:  Loss: {avg_val_loss:.4f}, Accuracy: {val_accuracy:.2f}%")

        # Сохранение лучшей модели
        if epoch == 0 or val_accuracy > max(val_accuracies[:-1]):
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_accuracy': val_accuracy,
            }, f'best_model_{model_name}.pth')

    # Сохранение финальной модели
    torch.save({
        'epoch': num_epochs,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_losses': train_losses,
        'val_losses': val_losses,
        'train_accuracies': train_accuracies,
        'val_accuracies': val_accuracies,
    }, f'final_model_{model_name}.pth')

    print(f"Лучшая точность на валидации: {max(val_accuracies):.2f}%")

    return model, train_losses, val_losses, train_accuracies, val_accuracies


def plot_training_history(train_losses, val_losses, train_accs, val_accs, model_name):
    """Визуализация процесса обучения"""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # График потерь
    epochs = range(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, 'b-', label='Тренировка', linewidth=2)
    axes[0].plot(epochs, val_losses, 'r-', label='Валидация', linewidth=2)
    axes[0].set_xlabel('Эпоха', fontsize=12)
    axes[0].set_ylabel('Loss', fontsize=12)
    axes[0].set_title(f'Loss - {model_name}', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Отмечаем минимальный loss
    min_val_loss_idx = np.argmin(val_losses)
    axes[0].scatter(min_val_loss_idx + 1, val_losses[min_val_loss_idx],
                    color='red', s=100, zorder=5)
    axes[0].text(min_val_loss_idx + 1, val_losses[min_val_loss_idx] + 0.02,
                 f'Min: {val_losses[min_val_loss_idx]:.3f}',
                 ha='center', fontsize=10)

    # График точности
    axes[1].plot(epochs, train_accs, 'b-', label='Тренировка', linewidth=2)
    axes[1].plot(epochs, val_accs, 'r-', label='Валидация', linewidth=2)
    axes[1].set_xlabel('Эпоха', fontsize=12)
    axes[1].set_ylabel('Accuracy (%)', fontsize=12)
    axes[1].set_title(f'Accuracy - {model_name}', fontsize=14)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Отмечаем максимальную точность
    max_val_acc_idx = np.argmax(val_accs)
    axes[1].scatter(max_val_acc_idx + 1, val_accs[max_val_acc_idx],
                    color='red', s=100, zorder=5)
    axes[1].text(max_val_acc_idx + 1, val_accs[max_val_acc_idx] - 5,
                 f'Max: {val_accs[max_val_acc_idx]:.1f}%',
                 ha='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(f'training_history_{model_name}.png', dpi=150, bbox_inches='tight')
    plt.show()


def compare_models(models_to_train=['resnet18', 'efficientnet_b0', 'mobilenet_v3_small']):
    """Сравнение нескольких моделей"""

    results = {}

    for model_name in models_to_train:
        print(f"\n{'=' * 60}")
        print(f"ОБУЧЕНИЕ: {model_name}")
        print('=' * 60)

        try:
            model, train_losses, val_losses, train_accs, val_accs = train_pretrained_model(
                model_name=model_name,
                num_epochs=10,
                batch_size=16  # Меньший batch_size для сравнения
            )

            results[model_name] = {
                'train_losses': train_losses,
                'val_losses': val_losses,
                'train_accs': train_accs,
                'val_accs': val_accs,
                'best_val_acc': max(val_accs) if val_accs else 0
            }

            # Визуализация для каждой модели
            plot_training_history(train_losses, val_losses, train_accs, val_accs, model_name)

        except Exception as e:
            print(f"❌ Ошибка при обучении {model_name}: {e}")
            continue

    # Сравнительная визуализация
    if results:
        plot_comparison(results)

    return results


def plot_comparison(results):
    """Визуализация сравнения моделей"""

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors = {'resnet18': 'blue', 'efficientnet_b0': 'green', 'mobilenet_v3_small': 'red'}

    # Сравнение точности
    for model_name, data in results.items():
        epochs = range(1, len(data['val_accs']) + 1)
        axes[0].plot(epochs, data['val_accs'],
                     color=colors.get(model_name, 'black'),
                     linewidth=2,
                     label=model_name,
                     marker='o', markersize=4)

    axes[0].set_xlabel('Эпоха', fontsize=12)
    axes[0].set_ylabel('Accuracy (%)', fontsize=12)
    axes[0].set_title('Сравнение точности на валидации', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Bar plot финальной точности
    model_names = list(results.keys())
    best_accs = [results[m]['best_val_acc'] for m in model_names]

    bars = axes[1].bar(model_names, best_accs,
                       color=[colors.get(m, 'gray') for m in model_names])
    axes[1].set_xlabel('Модель', fontsize=12)
    axes[1].set_ylabel('Лучшая точность (%)', fontsize=12)
    axes[1].set_title('Сравнение лучшей точности', fontsize=14)
    axes[1].grid(True, alpha=0.3, axis='y')

    # Добавляем значения на столбцах
    for bar, acc in zip(bars, best_accs):
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f'{acc:.2f}%', ha='center', va='bottom', fontsize=10)

    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
    plt.show()

    # Вывод результатов в таблицу
    print("\n" + "=" * 60)
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ:")
    print("=" * 60)
    print(f"{'Модель':<25} {'Лучшая точность (%)':<20}")
    print("-" * 50)
    for model_name, data in results.items():
        print(f"{model_name:<25} {data['best_val_acc']:<20.2f}")


# Запуск обучения одной модели
print("ЗАПУСК ОБУЧЕНИЯ RESNET18")
model, train_losses, val_losses, train_accs, val_accs = train_pretrained_model(
    model_name='resnet18',
    num_epochs=10,
    batch_size=32
)

# Визуализация результатов
plot_training_history(train_losses, val_losses, train_accs, val_accs, 'resnet18')

# Для сравнения всех моделей раскомментируйте:
# results = compare_models(['resnet18', 'efficientnet_b0', 'mobilenet_v3_small'])