import os
import torch
from torchvision import models
import modules.TrainingModule as tr

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_CSV = "data/augmented/train_aug.csv"
TRAIN_DIR = "data/augmented/images"
BATCH_SIZE = 32

# Путь к корню проекта
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = OUTPUT_DIR = os.path.join(PROJECT_ROOT, "models_augmented")
os.makedirs(OUTPUT_DIR, exist_ok=True)

MODELS = {
    "resnet18": models.resnet18(weights="IMAGENET1K_V1"),
    "mobilenetv2": models.mobilenet_v2(weights="IMAGENET1K_V1"),
    "efficientnet_b0": models.efficientnet_b0(weights="IMAGENET1K_V1")
}

augmented_training = tr.TrainingModule(DEVICE, MODELS, OUTPUT_DIR, BATCH_SIZE, TRAIN_CSV, TRAIN_DIR)
augmented_training.run_training(augmented=True)
