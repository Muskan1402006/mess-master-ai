
from pathlib import Path
import argparse

import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms, models

MODEL_PATH = Path("models/mess_food_classifier_resnet18.pth")
DEVICE = torch.device("cpu")
IMAGE_SIZE = 224

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

parser = argparse.ArgumentParser(
    description="Mess Master AI Food Prediction"
)

parser.add_argument("image", help="Path to food image")
args = parser.parse_args()

image_path = Path(args.image)

if not image_path.exists():
    print("ERROR: Image not found:", image_path)
    raise SystemExit

print("Loading Mess Master AI model...")

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=False
)

class_names = checkpoint["class_names"]

model = models.resnet18(weights=None)
model.fc = nn.Linear(
    model.fc.in_features,
    len(class_names)
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

try:
    image = Image.open(image_path).convert("RGB")
except Exception as error:
    print("Unable to open image:", error)
    raise SystemExit

input_tensor = transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    outputs = model(input_tensor)
    probabilities = torch.softmax(outputs, dim=1)[0]

top_values, top_indices = torch.topk(
    probabilities,
    k=min(3, len(class_names))
)

print("\n" + "=" * 40)
print("MESS MASTER AI FOOD PREDICTION")
print("=" * 40)

print("Image:", image_path.name)

for rank, (value, index) in enumerate(
    zip(top_values.tolist(), top_indices.tolist()),
    start=1
):
    print(
        f"{rank}. {class_names[index]} "
        f"Confidence: {value:.2%}"
    )

if top_values[0].item() < 0.60:
    print("\nWARNING: Prediction confidence is low.")

print("\nPrediction completed.")
