import os, random, shutil

labels_train = "labels/train"
images_src = "images"

all_files = [f for f in os.listdir(labels_train) if f.endswith(".txt")]
random.shuffle(all_files)

split = int(len(all_files) * 0.8)
train_files = all_files[:split]
val_files = all_files[split:]

os.makedirs("labels/val", exist_ok=True)
os.makedirs("images/train", exist_ok=True)
os.makedirs("images/val", exist_ok=True)

for f in val_files:
    shutil.move(f"{labels_train}/{f}", f"labels/val/{f}")
    img = f.replace(".txt", ".png")
    shutil.move(f"{images_src}/{img}", f"images/val/{img}")

for f in train_files:
    img = f.replace(".txt", ".png")
    shutil.move(f"{images_src}/{img}", f"images/train/{img}")

print(f"Train: {len(train_files)}, Val: {len(val_files)}")