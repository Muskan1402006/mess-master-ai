
from pathlib import Path
import json
import csv
import copy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from torchvision.models import ResNet18_Weights

# -----------------------------
# CONFIGURATION
# -----------------------------

DATA_DIR = Path("datasets/mess_food_dataset/split")
MODEL_DIR = Path("models")
OUTPUT_DIR = Path("outputs/mess_classifier")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "mess_food_classifier_resnet18.pth"
HISTORY_PATH = OUTPUT_DIR / "training_history.csv"
CLASS_PATH = OUTPUT_DIR / "food_classes.json"

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 15
LEARNING_RATE = 0.0001

DEVICE = torch.device("cpu")

torch.manual_seed(42)

print("Device:", DEVICE)
print("Loading dataset...")

# -----------------------------
# IMAGE TRANSFORMS
# -----------------------------

train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

eval_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# -----------------------------
# LOAD DATASETS
# -----------------------------

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=eval_transform
)

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test",
    transform=eval_transform
)

class_names = train_dataset.classes
num_classes = len(class_names)

if val_dataset.classes != class_names:
    raise ValueError("Validation classes do not match training classes!")

if test_dataset.classes != class_names:
    raise ValueError("Test classes do not match training classes!")

print("\nFood classes:")
for index, name in enumerate(class_names):
    print(index, "=", name)

print("\nTrain images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Test images:", len(test_dataset))
print("Number of classes:", num_classes)

# Save class mapping
with open(CLASS_PATH, "w", encoding="utf-8") as file:
    json.dump(class_names, file, indent=4)

# -----------------------------
# DATA LOADERS
# -----------------------------

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# -----------------------------
# LOAD PRETRAINED RESNET18
# -----------------------------

print("\nLoading pretrained ResNet18...")

model = models.resnet18(weights=ResNet18_Weights.DEFAULT)

# Freeze all existing layers
for parameter in model.parameters():
    parameter.requires_grad = False

# Fine-tune the last feature block
for parameter in model.layer4.parameters():
    parameter.requires_grad = True

# Replace final layer for our 9 food classes
input_features = model.fc.in_features

model.fc = nn.Linear(input_features, num_classes)

model = model.to(DEVICE)

# -----------------------------
# LOSS AND OPTIMIZER
# -----------------------------

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE
)

# -----------------------------
# TRAINING AND VALIDATION
# -----------------------------

best_val_accuracy = 0.0
best_model_state = copy.deepcopy(model.state_dict())

history = []

print("\nStarting training...\n")

for epoch in range(EPOCHS):

    model.train()

    train_loss_total = 0.0
    train_correct = 0
    train_total = 0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss_total += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)

        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    train_loss = train_loss_total / train_total
    train_accuracy = train_correct / train_total

    # Validation
    model.eval()

    val_loss_total = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss_total += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)

            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    val_loss = val_loss_total / val_total
    val_accuracy = val_correct / val_total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.2%} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.2%}"
    )

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "val_loss": val_loss,
        "val_accuracy": val_accuracy
    })

    # Save best model based on validation accuracy
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_model_state = copy.deepcopy(model.state_dict())

        torch.save({
            "model_state_dict": best_model_state,
            "class_names": class_names,
            "image_size": IMAGE_SIZE,
            "best_val_accuracy": best_val_accuracy
        }, MODEL_PATH)

        print("Best model saved!")

# Save training history
with open(HISTORY_PATH, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=[
            "epoch",
            "train_loss",
            "train_accuracy",
            "val_loss",
            "val_accuracy"
        ]
    )

    writer.writeheader()
    writer.writerows(history)

# -----------------------------
# FINAL TEST EVALUATION
# -----------------------------

print("\nLoading best model for final test evaluation...")

model.load_state_dict(best_model_state)
model.eval()

test_correct = 0
test_total = 0

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        test_correct += (predictions == labels).sum().item()
        test_total += labels.size(0)

test_accuracy = test_correct / test_total

print("\n" + "=" * 40)
print("TRAINING COMPLETED")
print("=" * 40)

print(f"Best validation accuracy: {best_val_accuracy:.2%}")
print(f"Final test accuracy: {test_accuracy:.2%}")

print("\nModel saved at:")
print(MODEL_PATH.resolve())

print("\nClass mapping saved at:")
print(CLASS_PATH.resolve())

print("\nTraining history saved at:")
print(HISTORY_PATH.resolve())
