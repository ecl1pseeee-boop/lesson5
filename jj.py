import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import models, transforms
from augmentations_basics.datasets import CustomImageDataset
import matplotlib.pyplot as plt
from tqdm import tqdm
import numpy as np
import warnings

warnings.filterwarnings('ignore')


class FineTuningModel:
    def __init__(self, model_name='resnet50', num_classes=None):
        """
        Класс для тонкой настройки предобученных моделей

        Args:
            model_name: имя модели ('resnet18', 'resnet50', 'efficientnet_b0', 'mobilenet_v3_small')
            num_classes: количество классов (определится автоматически из датасета)
        """
        self.model_name = model_name
        self.num_classes = num_classes
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.transform = None
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []

    def create_transforms(self):
        """Создает трансформации для обучения и валидации"""
        # Трансформации для обучения с аугментацией
        train_transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        # Трансформации для валидации (без аугментации)
        val_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        return train_transform, val_transform

    def create_model(self):
        """Создает и настраивает предобученную модель"""

        if self.model_name == 'resnet18':
            model = models.resnet18(weights='IMAGENET1K_V1')
            in_features = model.fc.in_features
        elif self.model_name == 'resnet50':
            model = models.resnet50(weights='IMAGENET1K_V1')
            in_features = model.fc.in_features
        elif self.model_name == 'efficientnet_b0':
            model = models.efficientnet_b0(weights='IMAGENET1K_V1')
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Linear(in_features, self.num_classes)
            model = model.to(self.device)
            return model
        elif self.model_name == 'mobilenet_v3_small':
            model = models.mobilenet_v3_small(weights='IMAGENET1K_V1')
            in_features = model.classifier[3].in_features
            model.classifier[3] = nn.Linear(in_features, self.num_classes)
            model = model.to(self.device)
            return model
        else:
            raise ValueError(f"Модель {self.model_name} не поддерживается")

        # Заменяем последний слой для ResNet
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, self.num_classes)
        )

        model = model.to(self.device)
        return model

    def freeze_layers(self, num_layers_to_freeze=10):
        """Замораживает начальные слои модели"""
        if 'resnet' in self.model_name:
            # Замораживаем все слои кроме последних
            child_counter = 0
            for child in self.model.children():
                if child_counter < num_layers_to_freeze:
                    for param in child.parameters():
                        param.requires_grad = False
                else:
                    for param in child.parameters():
                        param.requires_grad = True
                child_counter += 1

            # Всегда размораживаем последний слой
            for param in self.model.fc.parameters():
                param.requires_grad = True

        print(f"Заморожено {num_layers_to_freeze} начальных слоев")

    def train_epoch(self, train_loader, optimizer, criterion, scheduler=None):
        """Обучение на одной эпохе"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f'Training')
        for batch_idx, (inputs, labels) in enumerate(pbar):
            inputs, labels = inputs.to(self.device), labels.to(self.device)

            # MixUp аугментация (дополнительно)
            if np.random.random() < 0.5:
                lam = np.random.beta(0.2, 0.2)
                batch_size = inputs.size(0)
                index = torch.randperm(batch_size).to(self.device)

                mixed_inputs = lam * inputs + (1 - lam) * inputs[index]
                labels_a, labels_b = labels, labels[index]

                optimizer.zero_grad()
                outputs = self.model(mixed_inputs)
                loss = lam * criterion(outputs, labels_a) + (1 - lam) * criterion(outputs, labels_b)

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (lam * (predicted == labels_a).float() +
                            (1 - lam) * (predicted == labels_b).float()).sum().item()
            else:
                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if scheduler:
                scheduler.step()

            # Обновляем progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100 * correct / total:.2f}%'
            })

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = 100 * correct / total

        return epoch_loss, epoch_acc

    def validate(self, val_loader, criterion):
        """Валидация модели"""
        self.model.eval()
        running_loss = 0.0
        correct = 0
        total = 0

        with torch.no_grad():
            pbar = tqdm(val_loader, desc=f'Validation')
            for inputs, labels in pbar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)

                outputs = self.model(inputs)
                loss = criterion(outputs, labels)

                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                running_loss += loss.item()

                pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * correct / total:.2f}%'
                })

        epoch_loss = running_loss / len(val_loader)
        epoch_acc = 100 * correct / total

        return epoch_loss, epoch_acc

    def train(self, train_loader, val_loader, epochs=20, lr=0.001):
        """Основной цикл обучения"""
        print(f"Начинаем обучение {self.model_name} на {self.device}")
        print(f"Количество классов: {self.num_classes}")
        print(f"Размер батча: {train_loader.batch_size}")

        # Создаем модель
        self.model = self.create_model()

        # Замораживаем слои
        self.freeze_layers(num_layers_to_freeze=15 if 'resnet50' in self.model_name else 10)

        # Оптимизатор и функция потерь
        optimizer = optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr,
            weight_decay=1e-4
        )

        # Scheduler с warmup
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=lr,
            epochs=epochs,
            steps_per_epoch=len(train_loader),
            pct_start=0.1
        )

        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)  # Label smoothing для регуляризации

        best_val_acc = 0
        best_model_state = None

        # Цикл обучения
        for epoch in range(epochs):
            print(f"\n{'=' * 50}")
            print(f"Эпоха {epoch + 1}/{epochs}")
            print(f"{'=' * 50}")

            # Обучение
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion, scheduler)
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_acc)

            # Валидация
            val_loss, val_acc = self.validate(val_loader, criterion)
            self.val_losses.append(val_loss)
            self.val_accuracies.append(val_acc)

            print(f"\nЭпоха {epoch + 1}:")
            print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # Сохраняем лучшую модель
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': best_model_state,
                    'val_acc': val_acc,
                }, f'best_{self.model_name}.pth')

                if val_acc >= 92:  # Достигли целевой точности
                    print(f"\n🎯 Достигнута целевая точность {val_acc:.2f}%!")
                    break

        # Загружаем лучшую модель
        if best_model_state:
            self.model.load_state_dict(best_model_state)

        return best_val_acc

    def plot_training_history(self):
        """Визуализация процесса обучения"""
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))

        # График потерь
        axes[0].plot(self.train_losses, label='Train Loss', linewidth=2)
        axes[0].plot(self.val_losses, label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].set_title('Training and Validation Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # График точности
        axes[1].plot(self.train_accuracies, label='Train Accuracy', linewidth=2)
        axes[1].plot(self.val_accuracies, label='Val Accuracy', linewidth=2)
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy (%)')
        axes[1].set_title('Training and Validation Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        # Добавляем целевую линию 92%
        axes[1].axhline(y=92, color='r', linestyle='--', alpha=0.5, label='Target 92%')
        axes[1].legend()

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
        plt.show()

    def test_accuracy(self, test_loader):
        """Тестирование модели"""
        self.model.eval()
        correct = 0
        total = 0

        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        print(f"\n📊 Итоговая точность на тесте: {accuracy:.2f}%")

        if accuracy >= 92:
            print("🎉 Поздравляем! Точность превышает 92%!")
        else:
            print("⚠️ Точность ниже 92%, попробуйте:")
            print("   - Увеличить количество эпох")
            print("   - Использовать более мощную модель (resnet50)")
            print("   - Добавить больше аугментаций")
            print("   - Использовать ensemble моделей")

        return accuracy


def main():
    """Основная функция для выполнения задания"""

    # 1. Подготовка данных
    print("1. Подготовка данных...")
    finetuner = FineTuningModel(model_name='resnet50')
    train_transform, val_transform = finetuner.create_transforms()

    # Загружаем датасеты
    train_dataset = CustomImageDataset('data/train', transform=train_transform)
    val_dataset = CustomImageDataset('data/test', transform=val_transform)

    # Определяем количество классов
    finetuner.num_classes = len(train_dataset.get_class_names())
    print(f"Найдено классов: {finetuner.num_classes}")

    # Создаем DataLoader
    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    print(f"Train samples: {len(train_dataset)}, Val samples: {len(val_dataset)}")

    # 2. Обучение модели
    print("\n2. Начинаем обучение...")
    best_val_acc = finetuner.train(
        train_loader,
        val_loader,
        epochs=25,  # Больше эпох для лучшего обучения
        lr=0.001
    )

    # 3. Визуализация
    print("\n3. Визуализация процесса обучения...")
    finetuner.plot_training_history()

    # 4. Финальное тестирование
    print("\n4. Финальное тестирование...")

    # Тестовая трансформация (без аугментаций)
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    test_dataset = CustomImageDataset('data/val', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    final_accuracy = finetuner.test_accuracy(test_loader)

    return final_accuracy


def ensemble_predict(models_list, dataloader, device):
    """Ensemble предсказаний нескольких моделей"""
    all_predictions = []
    all_labels = []

    for model in models_list:
        model.eval()
        predictions = []
        labels_list = []

        with torch.no_grad():
            for inputs, labels in dataloader:
                inputs = inputs.to(device)
                outputs = model(inputs)
                _, preds = torch.max(outputs, 1)
                predictions.extend(preds.cpu().numpy())
                labels_list.extend(labels.numpy())

        all_predictions.append(predictions)
        if not all_labels:
            all_labels = labels_list

    # Голосование большинством
    all_predictions = np.array(all_predictions)
    final_predictions = []

    for i in range(len(all_predictions[0])):
        votes = all_predictions[:, i]
        final_predictions.append(np.bincount(votes).argmax())

    # Вычисляем точность
    correct = sum([1 for i in range(len(final_predictions))
                   if final_predictions[i] == all_labels[i]])
    accuracy = 100 * correct / len(final_predictions)

    return accuracy


if __name__ == "__main__":
    # Вариант 1: Одна модель
    print("=" * 60)
    print("Задание 6: Дообучение предобученных моделей")
    print("Цель: Точность > 92%")
    print("=" * 60)

    accuracy = main()

    # Если точность < 92%, пробуем ensemble
    if accuracy < 92:
        print("\n" + "=" * 60)
        print("Пробуем Ensemble моделей для повышения точности...")
        print("=" * 60)

        # Создаем несколько разных моделей
        model_names = ['resnet50', 'efficientnet_b0', 'mobilenet_v3_small']
        models_list = []

        for model_name in model_names:
            print(f"\nОбучение {model_name}...")
            finetuner = FineTuningModel(model_name=model_name)
            finetuner.num_classes = 10  # Укажите актуальное количество классов

            # Быстрое обучение для ensemble
            train_transform, val_transform = finetuner.create_transforms()
            train_dataset = CustomImageDataset('data/train', transform=train_transform)
            val_dataset = CustomImageDataset('data/val', transform=val_transform)

            train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)

            finetuner.train(train_loader, val_loader, epochs=15, lr=0.0005)
            models_list.append(finetuner.model)

        # Тестируем ensemble
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

        test_dataset = CustomImageDataset('data/val', transform=test_transform)
        test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

        ensemble_acc = ensemble_predict(models_list, test_loader,
                                        torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

        print(f"\n📊 Ensemble точность: {ensemble_acc:.2f}%")