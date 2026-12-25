"""
Скрипт дообучения (Transfer Learning) модели ResNet18 для детекции ИИ-видео.
Ожидаемая структура датасета:
    dataset/
        train/
            real/
            fake/
        val/
            real/
            fake/
"""
import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

import config


def build_model(device: torch.device) -> nn.Module:
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    # Замораживаем базовые слои экстрактора признаков
    for param in model.parameters():
        param.requires_grad = False
    # Заменяем и размораживаем последний блок и классификатор
    for param in model.layer4.parameters():
        param.requires_grad = True
    model.fc = nn.Linear(model.fc.in_features, 1)
    return model.to(device)


def train(data_dir: str, epochs: int = 10, batch_size: int = 32, lr: float = 1e-4, output_path: str = config.MODEL_WEIGHTS_PATH):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Используется устройство: {device}")

    train_tf = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])
    val_tf = transforms.Compose([
        transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD)
    ])

    train_ds = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_tf)
    val_ds = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_tf)
    print(f"[*] Классы: {train_ds.class_to_idx} (train={len(train_ds)}, val={len(val_ds)})")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = build_model(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    best_acc = 0.0

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device)
            labels = labels.float().unsqueeze(1).to(device)

            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)

        train_loss = running_loss / len(train_ds)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device)
                labels = labels.float().unsqueeze(1).to(device)
                probs = torch.sigmoid(model(imgs))
                preds = (probs >= 0.5).float()
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total if total > 0 else 0.0
        print(f"Эпоха {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Acc: {val_acc * 100:.2f}%")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), output_path)
            print(f"[+] Сохранена лучшая модель: {output_path} ({best_acc * 100:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Обучение ResNet18 для детекции дипфейков")
    parser.add_argument("--data_dir", required=True, help="Путь к папке датасета (train/val)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--out", default=config.MODEL_WEIGHTS_PATH)
    args = parser.parse_args()
    train(args.data_dir, args.epochs, args.batch_size, args.lr, args.out)
