from tqdm import tqdm
import json
import torch
import torch.nn as nn
import torch.optim as optim
import os
from torch.utils.data import DataLoader
import modules.ButterflyDataset as bds

class TrainingModule:
    def __init__(self, DEVICE, MODELS, OUTPUT_DIR, BATCH_SIZE, TRAIN_CSV, TRAIN_DIR):
        self.DEVICE = DEVICE
        self.MODELS = MODELS
        self.OUTPUT_DIR = OUTPUT_DIR
        self.BATCH_SIZE = BATCH_SIZE
        self.TRAIN_CSV = TRAIN_CSV
        self.TRAIN_DIR = TRAIN_DIR

    def train_one_epoch(self, model, dataloader, optimizer, criterion):
        model.train()
        total_loss, total_correct = 0, 0
        for inputs, labels in tqdm(dataloader, desc="Training"):
            inputs, labels = inputs.to(self.DEVICE), labels.to(self.DEVICE)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(dim=1)
            total_correct += (preds == labels).sum().item()
        return total_loss / len(dataloader), total_correct / len(dataloader.dataset)

    def evaluate(self, model, dataloader, criterion):
        model.eval()
        total_loss, total_correct = 0, 0
        with torch.no_grad():
            for inputs, labels in tqdm(dataloader, desc="Validation"):
                inputs, labels = inputs.to(self.DEVICE), labels.to(self.DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                total_loss += loss.item()
                preds = outputs.argmax(dim=1)
                total_correct += (preds == labels).sum().item()
        return total_loss / len(dataloader), total_correct / len(dataloader.dataset)
    
    def run_training(self, epochs=5, augmented=False):
        # --- Загрузка данных ---
        dataset = bds.ButterflyDataset(self.TRAIN_CSV, self.TRAIN_DIR)
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
        train_loader = DataLoader(train_ds, batch_size=self.BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_ds, batch_size=self.BATCH_SIZE, shuffle=False, num_workers=0)

        results = {}

        for name, model in self.MODELS.items():
            print(f"\n=== Training {name} ===")
            num_classes = len(dataset.classes)
            # Замена последнего слоя
            if "resnet" in name:
                model.fc = nn.Linear(model.fc.in_features, num_classes)
            elif "mobilenet" in name:
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
            elif "efficientnet" in name:
                model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

            model = model.to(self.DEVICE)
            criterion = nn.CrossEntropyLoss()
            optimizer = optim.Adam(model.parameters(), lr=1e-4)

            best_acc = 0
            for epoch in range(epochs):  
                print(f"\nEpoch {epoch+1}/5")
                train_loss, train_acc = self.train_one_epoch(model, train_loader, optimizer, criterion)
                val_loss, val_acc = self.evaluate(model, val_loader, criterion)
                print(f"Train Acc: {train_acc:.4f}, Val Acc: {val_acc:.4f}")
                print("====================")
                print(f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

                # Сохраняем лучшую модель
                if val_acc > best_acc:
                    best_acc = val_acc
                    if augmented:
                        torch.save(model.state_dict(), os.path.join(self.OUTPUT_DIR, f"{name}_best_augmented.pth"))
                    
                    else:
                        torch.save(model.state_dict(), os.path.join(self.OUTPUT_DIR, f"{name}_best.pth"))

            results[name] = {
                "best_val_acc": best_acc,
                "epochs": epochs,
                "train_size": len(train_ds),
                "val_size": len(val_ds)
            }

        # --- 6. Сохраняем результаты экспериментов ---
        with open(os.path.join(self.OUTPUT_DIR, "results.json"), "w") as f:
            json.dump(results, f, indent=4)

        print("Обучение завершено. Результаты - models/results.json")

