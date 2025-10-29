import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split

# Пути
RAW_DATA_DIR = "data/raw/train"
OUTPUT_TRAIN_DIR = "data/processed/train"
OUTPUT_TEST_DIR = "data/processed/test_local"
CSV_PATH = "data/raw/Training_set.csv"

# Загружаем CSV
df = pd.read_csv(CSV_PATH)
print(f"Всего изображений: {len(df)}")

# Разделяем на train и test 
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"], random_state=42)

# Создаем выходные папки
os.makedirs(os.path.join(OUTPUT_TRAIN_DIR, "images"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_TEST_DIR, "images"), exist_ok=True)

# Копируем изображения
def copy_images(subset_df, dest_dir):
    for _, row in subset_df.iterrows():
        src = os.path.join(RAW_DATA_DIR, row["filename"])
        dst = os.path.join(dest_dir, "images", row["filename"])
        if os.path.exists(src):
            shutil.copy(src, dst)
        else:
            print(f"Внимание, файл {src} не найден")

last_part = OUTPUT_TRAIN_DIR.split("/")[-1]
print(f"Копируем изображения для {last_part}")
copy_images(train_df, OUTPUT_TRAIN_DIR)

last_part = OUTPUT_TEST_DIR.split("/")[-1]
print(f"Копируем изображения для {last_part}")
copy_images(test_df, OUTPUT_TEST_DIR)

# Сохраняем CSV
train_df.to_csv(os.path.join(OUTPUT_TRAIN_DIR, "train.csv"), index=False)
test_df.to_csv(os.path.join(OUTPUT_TEST_DIR, "test.csv"), index=False)

print(f"Train: {len(train_df)} изображений - {OUTPUT_TRAIN_DIR}")
print(f"Test:  {len(test_df)} изображений - {OUTPUT_TEST_DIR}")
