# Задание 6: Дообучение с улучшениями
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, models
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

from augmentations_basics.datasets import CustomImageDataset

# 1. ПОДГОТОВКА ДАННЫХ С АУГМЕНТАЦИЯМИ
print("1. Подготовка данных с аугментациями...")

# Аугментации для тренировки
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Только ресайз для валидации
val_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# Загрузка датасета
dataset = CustomImageDataset('data/train', transform=None)  # Без трансформаций

# Разделяем на train/val
from torch.utils.data import random_split

train_size = int(0.8 * len(dataset))
val_size = len(dataset) - train_size
train_indices, val_indices = random_split(
    range(len(dataset)),
    [train_size, val_size]
)


# Применяем разные трансформации к train и val
class TransformedSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform

    def __getitem__(self, idx):
        img, label = self.dataset[self.indices[idx]]
        if self.transform:
            img = self.transform(img)
        return img, label

    def __len__(self):
        return len(self.indices)


train_dataset = TransformedSubset(dataset, train_indices, train_transform)
val_dataset = TransformedSubset(dataset, val_indices, val_transform)

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=2)
val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=2)

print(f"Классы: {dataset.classes}")
print(f"Train: {len(train_dataset)} изображений")
print(f"Val: {len(val_dataset)} изображений")
print(f"Размер батча: 16")

# 2. МОДЕЛЬ С ПРЕДОБУЧЕННЫМИ ВЕСАМИ (если доступны)
print("\n2. Настройка модели...")

try:
    # Пробуем загрузить с весами
    import ssl

    ssl._create_default_https_context = ssl._create_unverified_context
    model = models.resnet18(weights='IMAGENET1K_V1')
    print("✓ Используем предобученные веса ImageNet")
except:
    # Если не получается, создаем с случайными весами
    print("⚠ Используем случайную инициализацию")
    model = models.resnet18(weights=None)

# Заменяем последний слой
num_classes = len(dataset.classes)
model.fc = nn.Linear(model.fc.in_features, num_classes)

# Перенос на GPU если есть
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f"Устройство: {device}")

# 3. ОБУЧЕНИЕ С ПЛАНИРОВЩИКОМ
print("\n3. Обучение модели...")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam([
    {'params': model.layer1.parameters(), 'lr': 0.0001},  # Меньший LR для старых слоев
    {'params': model.layer2.parameters(), 'lr': 0.0001},
    {'params': model.layer3.parameters(), 'lr': 0.0001},
    {'params': model.layer4.parameters(), 'lr': 0.0001},
    {'params': model.fc.parameters(), 'lr': 0.001},  # Больший LR для нового слоя
])

# История обучения
history = {
    'train_loss': [], 'train_acc': [],
    'val_loss': [], 'val_acc': []
}

# Обучение
epochs = 10
best_val_acc = 0

for epoch in range(epochs):
    # ===== TRAIN =====
    model.train()
    train_loss = 0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    train_acc = 100. * correct / total
    train_loss = train_loss / len(train_loader)

    # ===== VALIDATION =====
    model.eval()
    val_loss = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(val_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)

            val_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()

    val_acc = 100. * correct / total
    val_loss = val_loss / len(val_loader)

    # Сохраняем историю
    history['train_loss'].append(train_loss)
    history['train_acc'].append(train_acc)
    history['val_loss'].append(val_loss)
    history['val_acc'].append(val_acc)

    # Сохраняем лучшую модель
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), 'best_model.pth')

    # Вывод прогресса
    print(f'Epoch {epoch + 1:2d}/{epochs} | '
          f'Train Loss: {train_loss:.4f} | Train Acc: {train_acc:6.2f}% | '
          f'Val Loss: {val_loss:.4f} | Val Acc: {val_acc:6.2f}%')

# 4. ВИЗУАЛИЗАЦИЯ
print("\n4. Визуализация результатов...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Loss график
axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Loss over epochs')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Accuracy график
axes[1].plot(history['train_acc'], label='Train Accuracy', linewidth=2)
axes[1].plot(history['val_acc'], label='Val Accuracy', linewidth=2)
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Accuracy (%)')
axes[1].set_title('Accuracy over epochs')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.suptitle(f'Обучение ResNet18 на {num_classes} классах ({len(train_dataset)} train, {len(val_dataset)} val)',
             fontsize=14, y=1.02)
plt.tight_layout()
plt.show()

# 5. ТЕСТИРОВАНИЕ ЛУЧШЕЙ МОДЕЛИ
print("\n5. Тестирование лучшей модели...")

# Загружаем лучшую модель
model.load_state_dict(torch.load('best_model.pth'))
model.eval()

# Confusion matrix
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

all_preds = []
all_labels = []

with torch.no_grad():
    for inputs, targets in val_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, preds = outputs.max(1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(targets.cpu().numpy())

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=dataset.classes,
            yticklabels=dataset.classes)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('True')
plt.show()

# Classification Report
print("\nClassification Report:")
print(classification_report(all_labels, all_preds, target_names=dataset.classes))

# 6. ФИНАЛЬНЫЕ РЕЗУЛЬТАТЫ
print("\n6. Финальные результаты:")
print(f"Лучшая точность на валидации: {best_val_acc:.2f}%")
print(f"Финальная точность на валидации: {history['val_acc'][-1]:.2f}%")

# Анализ результатов по классам
print("\nРезультаты по классам:")
class_correct = np.zeros(num_classes)
class_total = np.zeros(num_classes)

with torch.no_grad():
    for inputs, targets in val_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        _, preds = outputs.max(1)

        for i in range(len(targets)):
            label = targets[i]
            class_correct[label] += preds[i].eq(label).item()
            class_total[label] += 1

for i in range(num_classes):
    if class_total[i] > 0:
        print(f"{dataset.classes[i]:15s}: {100 * class_correct[i] / class_total[i]:5.1f}% "
              f"({int(class_correct[i])}/{int(class_total[i])})")

# Сохранение полной модели
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'history': history,
    'classes': dataset.classes,
    'best_val_acc': best_val_acc
}, 'final_model.pth')

print("\n✅ Обучение завершено!")
print(f"📁 Модель сохранена как 'final_model.pth'")
print(f"🏆 Лучшая точность: {best_val_acc:.2f}%")