import os
import random
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps, ImageFilter
from tqdm import tqdm

# Пути
RAW_DIR = "data/processed/train/images"
CSV_PATH = "data/processed/train/train.csv"
OUTPUT_DIR = "data/augmented/images"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Сколько новых изображений создавать на одно оригинальное
AUG_PER_IMAGE = 3

# Загружаем исходный CSV
df = pd.read_csv(CSV_PATH)
df = df.dropna(subset=["filename", "label"])  # убираем пустые строки

def augment_image(image: Image.Image):
    """Применяет случайную аугментацию к изображению"""
    choice = random.choice([
        "flip", "rotate", "brightness", "contrast", "sharpness", "blur"
    ])
    if choice == "flip":
        image = ImageOps.mirror(image)
    elif choice == "rotate":
        image = image.rotate(random.randint(-25, 25))
    elif choice == "brightness":
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.7, 1.3))
    elif choice == "contrast":
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.7, 1.3))
    elif choice == "sharpness":
        image = ImageEnhance.Sharpness(image).enhance(random.uniform(0.5, 2.0))
    elif choice == "blur":
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
    return image

new_rows = []

print("Выполняется аугментация изображений...")
for _, row in tqdm(df.iterrows(), total=len(df)):
    file_name = row["filename"].strip()
    label = row["label"].strip()
    src_path = os.path.join(RAW_DIR, file_name)

    if not os.path.exists(src_path):
        print(f"Пропущен отсутствующий файл: {file_name}")
        continue

    try:
        image = Image.open(src_path).convert("RGB")
    except Exception as e:
        print(f"Ошибка чтения {file_name}: {e}")
        continue

    # Сохраняем оригинал в новую папку
    dst_path = os.path.join(OUTPUT_DIR, file_name)
    image.save(dst_path)
    new_rows.append({"filename": file_name, "label": label})

    # Создаём аугментированные версии
    for i in range(AUG_PER_IMAGE):
        aug_img = augment_image(image)
        aug_name = f"aug_{i}_{file_name}"
        aug_img.save(os.path.join(OUTPUT_DIR, aug_name))
        new_rows.append({"filename": aug_name, "label": label})

# Формируем итоговый CSV
aug_df = pd.DataFrame(new_rows)
aug_csv_path = "data/augmented/train_aug.csv"
aug_df.to_csv(aug_csv_path, index=False)

print(f"\nАугментация завершена! Сохранено {len(aug_df)} записей.")
print(f"Папка с изображениями: {OUTPUT_DIR}")
print(f"CSV сохранён: {aug_csv_path}")
