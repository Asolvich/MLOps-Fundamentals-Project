import os
import pandas as pd
import torch
from torch import nn
from tqdm import tqdm
from torchvision import models
from torch.utils.data import DataLoader
import modules.ButterflyDataset as bds

class EvaluationModule:
    def __init__(self, TEST_CSV, TEST_DIR, BATCH_SIZE, MODEL_DIRS, RESULTS_PATH):
        self.TEST_CSV = TEST_CSV
        self.TEST_DIR = TEST_DIR
        self.BATCH_SIZE = BATCH_SIZE
        self.MODEL_DIRS = MODEL_DIRS
        self.RESULTS_PATH = RESULTS_PATH

    # Оценка модели 
    def evaluate(self, model, dataloader, device):
        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in tqdm(dataloader, desc="Evaluating", leave=False):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)
        return correct / total


    # Загрузка модели 
    def load_model(self, model_name, num_classes):
        if "resnet18" in model_name:
            model = models.resnet18(weights=None)
            model.fc = nn.Linear(model.fc.in_features, num_classes)
        elif "mobilenetv2" in model_name:
            model = models.mobilenet_v2(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        elif "efficientnet_b0" in model_name:
            model = models.efficientnet_b0(weights=None)
            model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        else:
            raise ValueError(f"Неизвестная модель: {model_name}")
        return model


    # Основная логика 
    def run_evaluation(self):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        dataset = bds.ButterflyDataset(self.TEST_CSV, self.TEST_DIR)
        dataloader = DataLoader(dataset, batch_size=self.BATCH_SIZE, shuffle=False)
        num_classes = len(dataset.classes)

        results = []

        for models_dir in self.MODEL_DIRS:
            if not os.path.exists(models_dir):
                print(f"Папка {models_dir} не найдена, пропускаю.")
                continue

            print(f"\n=== Evaluating models in: {models_dir} ===")
            for model_file in os.listdir(models_dir):
                if not model_file.endswith(".pth"):
                    continue

                model_path = os.path.join(models_dir, model_file)
                model_name = os.path.splitext(model_file)[0]

                model = self.load_model(model_name, num_classes)
                model.load_state_dict(torch.load(model_path, map_location=device))
                model = model.to(device)

                acc = self.evaluate(model, dataloader, device)
                print(f"{model_name}: Accuracy = {acc:.4f}")

                results.append({
                    "model": model_name,
                    "source": models_dir,
                    "accuracy": round(acc, 4)
                })

        # Сохранение метрик
        os.makedirs(os.path.dirname(self.RESULTS_PATH), exist_ok=True)
        results_df = pd.DataFrame(results)
        results_df.to_csv(self.RESULTS_PATH, index=False)

        print("\n=== Итоговые результаты ===")
        print(results_df)
        print(f"\nРезультаты сохранены в {self.RESULTS_PATH}")

