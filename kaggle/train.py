
import csv
import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

SEED = 96
BATCH_SIZE = 64
EPOCHS = 5
NUM_WORKERS = 4
ORIGINAL_IMAGES_TO_USE = 30000

INPUT_ROOT = Path("/kaggle/input/datasets")
OUTPUT_DIR = Path("/kaggle/working")

random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# --------------------------------------------------
# 2. Find Food-101 dataset
# --------------------------------------------------

food_parent = INPUT_ROOT / "dansbecker" / "food-101"
class_files = list(food_parent.rglob("classes.txt"))

if not class_files:
    raise FileNotFoundError("Food-101 meta/classes.txt was not found.")

FOOD_DIR = class_files[0].parent.parent
IMAGE_DIR = FOOD_DIR / "images"
META_DIR = FOOD_DIR / "meta"

print("Food-101 directory:", FOOD_DIR)


# --------------------------------------------------
# 3. Load instructor configuration and split
# --------------------------------------------------

BATCH_DIR = INPUT_ROOT / "rubaaab" / "pdc-a2-batch"
CKPT_DIR = INPUT_ROOT / "rubaaab" / "pdc-a2-ckpt"

config_file = BATCH_DIR / "config.json"
split_file = BATCH_DIR / "split.py"

if not config_file.exists() or not split_file.exists():
    raise FileNotFoundError("Batch dataset must contain config.json and split.py.")

with open(config_file, "r") as f:
    config = json.load(f)

sys.path.insert(0, str(BATCH_DIR))
from split import split

train_ids, test_ids, reserved_ids = split(
    config["seed"],
    str(FOOD_DIR),
    config["train_frac"],
    config["test_frac"]
)

print("Original training images:", len(train_ids))
print("Original testing images:", len(test_ids))
print("Reserved images:", len(reserved_ids))


# --------------------------------------------------
# 4. Load class names
# --------------------------------------------------

with open(META_DIR / "classes.txt", "r") as f:
    classes = [line.strip() for line in f if line.strip()]

class_to_idx = {name: i for i, name in enumerate(classes)}

print("Number of classes:", len(classes))


# --------------------------------------------------
# 5. Load original checkpoint and metrics
# --------------------------------------------------

checkpoint_files = list(CKPT_DIR.rglob("latest_checkpoint.pt"))
metrics_files = list(CKPT_DIR.rglob("metrics.json"))

if not checkpoint_files or not metrics_files:
    raise FileNotFoundError("Checkpoint dataset is missing required files.")

checkpoint = torch.load(
    checkpoint_files[0],
    map_location="cpu",
    weights_only=False
)

if "model" not in checkpoint:
    raise KeyError("Checkpoint does not contain model weights.")

state_dict = checkpoint["model"]

clean_state_dict = {
    key.removeprefix("module."): value
    for key, value in state_dict.items()
}

with open(metrics_files[0], "r") as f:
    original_metrics = json.load(f)

previous_accuracy = float(original_metrics["accuracy"])
original_gpus = original_metrics["gpus"]
original_train_minutes = original_metrics["train_minutes"]

print("Loaded checkpoint:", checkpoint_files[0])
print("Original model accuracy:", previous_accuracy)


# --------------------------------------------------
# 6. Locate and read instructor batch CSV
# --------------------------------------------------

batch_files = sorted(BATCH_DIR.rglob("batch_*.csv"))

if not batch_files:
    raise FileNotFoundError(
        "No batch_*.csv found. Upload the instructor's CSV before retraining."
    )

batch_csv = batch_files[-1]
batch_name = batch_csv.stem

print("New batch:", batch_name)

batch_rows = []
batch_image_ids = set()

with open(batch_csv, "r", newline="", encoding="utf-8-sig") as f:
    reader = csv.DictReader(f)

    required_columns = {"image_id", "label"}

    if not reader.fieldnames or not required_columns.issubset(reader.fieldnames):
        raise ValueError("CSV must contain image_id and label columns.")

    for row in reader:
        image_id = row["image_id"].strip().replace("\\", "/").strip("/")
        label = row["label"].strip()

        if image_id.lower().endswith(".jpg"):
            image_id = image_id[:-4]

        if not image_id or not label:
            raise ValueError("Batch CSV contains an empty image_id or label.")

        if label not in class_to_idx:
            raise ValueError("Unknown batch label: " + label)

        image_path = (IMAGE_DIR / (image_id + ".jpg")).resolve()

        if not image_path.is_relative_to(IMAGE_DIR.resolve()):
            raise ValueError("Invalid image path in batch CSV: " + image_id)

        if not image_path.is_file():
            raise FileNotFoundError("Batch image not found: " + str(image_path))

        if image_id in batch_image_ids:
            print("Skipping duplicate batch image:", image_id)
            continue

        batch_image_ids.add(image_id)
        batch_rows.append((str(image_path), class_to_idx[label]))

if not batch_rows:
    raise ValueError("The instructor batch contains no usable images.")

print("Unique batch images:", len(batch_rows))


# --------------------------------------------------
# 7. Select 30,000 original training images
#    Exclude images already present in the new batch
# --------------------------------------------------

test_id_set = set(test_ids)

if batch_image_ids.intersection(test_id_set):
    raise ValueError("Batch contains test-set images. Refusing data leakage.")

eligible_train_ids = [
    image_id for image_id in train_ids
    if image_id not in batch_image_ids
]

random.Random(SEED).shuffle(eligible_train_ids)

if len(eligible_train_ids) < ORIGINAL_IMAGES_TO_USE:
    raise ValueError("Not enough unique original training images.")

selected_original_ids = eligible_train_ids[:ORIGINAL_IMAGES_TO_USE]

training_samples = []

for image_id in selected_original_ids:
    class_name = image_id.split("/")[0]

    if class_name not in class_to_idx:
        raise ValueError("Unknown original training class: " + class_name)

    image_path = IMAGE_DIR / (image_id + ".jpg")

    if not image_path.is_file():
        raise FileNotFoundError("Original image not found: " + str(image_path))

    training_samples.append(
        (str(image_path), class_to_idx[class_name])
    )

training_samples.extend(batch_rows)

print("Original images selected:", len(selected_original_ids))
print("New batch images:", len(batch_rows))
print("Total unique training images:", len(training_samples))


# --------------------------------------------------
# 8. Image transformations and datasets
# --------------------------------------------------

train_transform = transforms.Compose([
    transforms.RandomResizedCrop(224),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

test_transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


class FoodDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        image_path, label = self.samples[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image, label


test_samples = []

for image_id in test_ids:
    class_name = image_id.split("/")[0]
    image_path = IMAGE_DIR / (image_id + ".jpg")

    test_samples.append(
        (str(image_path), class_to_idx[class_name])
    )

train_dataset = FoodDataset(training_samples, train_transform)
test_dataset = FoodDataset(test_samples, test_transform)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=NUM_WORKERS,
    pin_memory=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=NUM_WORKERS,
    pin_memory=True
)


# --------------------------------------------------
# 9. Configure two or more GPUs
# --------------------------------------------------

if not torch.cuda.is_available():
    raise RuntimeError("Kaggle GPU is not enabled.")

gpu_count = torch.cuda.device_count()

if gpu_count < 2:
    raise RuntimeError(
        "Two GPUs are required. This Kaggle session has fewer than two."
    )

device = torch.device("cuda")

print("GPUs available:", gpu_count)

for i in range(gpu_count):
    print("GPU", i, ":", torch.cuda.get_device_name(i))


# --------------------------------------------------
# 10. Load ResNet50 checkpoint
# --------------------------------------------------

model = models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(clean_state_dict)

model = model.to(device)
model = nn.DataParallel(model)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.SGD(
    model.parameters(),
    lr=0.001,
    momentum=0.9,
    weight_decay=0.0001
)

scheduler = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=3,
    gamma=0.1
)

scaler = torch.amp.GradScaler("cuda")


# --------------------------------------------------
# 11. Train for five epochs
# --------------------------------------------------

start_time = time.time()
history = []

for epoch in range(EPOCHS):
    model.train()

    running_loss = 0.0
    correct = 0
    total = 0

    epoch_start = time.time()

    for images, labels in train_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    scheduler.step()

    epoch_seconds = time.time() - epoch_start

    record = {
        "epoch": epoch + 1,
        "train_loss": running_loss / total,
        "train_accuracy": correct / total,
        "time_seconds": epoch_seconds
    }

    history.append(record)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Loss: {record['train_loss']:.4f} | "
        f"Train Acc: {record['train_accuracy']:.4f} | "
        f"Time: {epoch_seconds:.1f}s"
    )


# --------------------------------------------------
# 12. Evaluate final model on the original test set
# --------------------------------------------------

model.eval()

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.autocast(device_type="cuda"):
            outputs = model(images)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

final_accuracy = correct / total
training_seconds = time.time() - start_time

print("Final test accuracy:", final_accuracy)


# --------------------------------------------------
# 13. Save model and checkpoint
# --------------------------------------------------

base_model = model.module

torch.save(
    base_model.state_dict(),
    OUTPUT_DIR / "model.pt"
)

torch.save(
    {
        "model": base_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "best_accuracy": final_accuracy,
        "history": history,
        "epoch": EPOCHS
    },
    OUTPUT_DIR / "latest_checkpoint.pt"
)


# --------------------------------------------------
# 14. Save metrics for Flask API
# --------------------------------------------------

new_metrics = dict(original_metrics)

new_metrics.update({
    "accuracy": final_accuracy,
    "model_version": batch_name,
    "trained_on_batch": batch_name,
    "gpus": original_gpus,
    "student_id": "FA23-BCS-096",
    "retraining_minutes": round(training_seconds / 60, 2),
    "previous_accuracy": previous_accuracy,
    "retraining_epochs": EPOCHS,
    "retraining_history": history
})

# Preserve initial full-training measurements.
new_metrics["train_minutes"] = original_train_minutes

with open(OUTPUT_DIR / "metrics.json", "w") as f:
    json.dump(new_metrics, f, indent=4)


print("\nRetraining completed!")
print("Batch:", batch_name)
print("Previous accuracy:", previous_accuracy)
print("New accuracy:", final_accuracy)
print("Retraining minutes:", round(training_seconds / 60, 2))
print("Initial training minutes:", original_train_minutes)
print("Original training GPUs:", original_gpus)
print("Output files:", OUTPUT_DIR)
