
from pathlib import Path
import csv

import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

# Paths
DATA_DIR = Path("datasets/mess_food_dataset/split/test")
MODEL_PATH = Path("models/mess_food_classifier_resnet18.pth")
OUTPUT_DIR = Path("outputs/mess_classifier")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 224
BATCH_SIZE = 16

# Transform
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Dataset
dataset = datasets.ImageFolder(DATA_DIR, transform=transform)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

# Load checkpoint
checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

class_names = checkpoint["class_names"]

# Model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(class_names))

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

# Predictions
actual = []
predicted = []

print("Evaluating test dataset...")

with torch.no_grad():
    for images, labels in loader:
        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        actual.extend(labels.tolist())
        predicted.extend(predictions.tolist())

# Report
print("\nCLASSIFICATION REPORT\n")

report = classification_report(
    actual,
    predicted,
    labels=list(range(len(class_names))),
    target_names=class_names,
    zero_division=0
)

print(report)

# Save report
report_path = OUTPUT_DIR / "classification_report.txt"

with open(report_path, "w", encoding="utf-8") as file:
    file.write(report)

# Confusion matrix
matrix = confusion_matrix(
    actual,
    predicted,
    labels=list(range(len(class_names)))
)

matrix_path = OUTPUT_DIR / "confusion_matrix.csv"

with open(matrix_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Actual / Predicted"] + class_names)

    for class_name, row in zip(class_names, matrix):
        writer.writerow([class_name] + row.tolist())

print("\nConfusion matrix:")
print(matrix)

print("\nReports saved:")
print(report_path.resolve())
print(matrix_path.resolve())
