# Класс ButterflyDataset работает с csv и изображениями для создания датасета 
from torch.utils.data import Dataset
from torchvision import transforms
import pandas as pd
import os
from PIL import Image

class ButterflyDataset(Dataset):
    def __init__(self, csv_path, img_dir, transform=None, image_size=(224,224)):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir
        self.image_size = image_size
        self.transform = transform or self.get_transforms(self.image_size)
        self.classes = sorted(self.df['label'].unique())
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = os.path.join(self.img_dir, row['filename'])
        image = Image.open(img_path).convert("RGB")
        label = self.class_to_idx[row['label']] 
        image = self.transform(image)
        return image, label
    
    def get_transforms(self, image_size):
        return transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225]),
        ])
