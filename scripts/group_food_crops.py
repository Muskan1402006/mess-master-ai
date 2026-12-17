
from pathlib import Path
import csv
import shutil

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
from sklearn.cluster import KMeans
from tqdm import tqdm


# ==============================
# PATHS AND SETTINGS
# ==============================

INPUT_FOLDER = Path("outputs/food_crops_test/crops")
OUTPUT_FOLDER = Path("outputs/food_crop_groups")
CSV_FOLDER = Path("outputs/image_groups")

NUMBER_OF_GROUPS = 30
BATCH_SIZE = 16


# ==============================
# DEVICE
# ==============================

device = torch.device("cpu")
print("Using device:", device)


# ==============================
# LOAD RESNET50
# ==============================

print("\nLoading pretrained ResNet50 model...")

weights = models.ResNet50_Weights.DEFAULT
model = models.resnet50(weights=weights)

model.fc = nn.Identity()
model.eval()
model.to(device)

print("Model loaded successfully.")


# ==============================
# IMAGE TRANSFORM
# ==============================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==============================
# COLLECT IMAGES
# ==============================

image_paths = sorted(INPUT_FOLDER.rglob("*.jpg"))

print("\nTotal crops found:", len(image_paths))

if len(image_paths) == 0:
    raise FileNotFoundError(
        f"No JPG crops found in {INPUT_FOLDER}"
    )


# ==============================
# EXTRACT FEATURES
# ==============================

features = []

print("\nExtracting image features...")

with torch.no_grad():

    for start in tqdm(range(0, len(image_paths), BATCH_SIZE)):

        batch_paths = image_paths[start:start + BATCH_SIZE]
        batch_images = []

        for image_path in batch_paths:

            try:
                image = Image.open(image_path).convert("RGB")
                image_tensor = transform(image)
                batch_images.append(image_tensor)

            except Exception as error:
                print("Skipping image:", image_path)
                print("Reason:", error)

        if not batch_images:
            continue

        batch_tensor = torch.stack(batch_images).to(device)

        output = model(batch_tensor)

        features.extend(output.cpu().numpy())


# ==============================
# CLUSTER IMAGES
# ==============================

print("\nGrouping visually similar food crops...")

kmeans = KMeans(
    n_clusters=NUMBER_OF_GROUPS,
    random_state=42,
    n_init=10
)

labels = kmeans.fit_predict(features)


# ==============================
# CREATE GROUP FOLDERS
# ==============================

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
CSV_FOLDER.mkdir(parents=True, exist_ok=True)

csv_path = CSV_FOLDER / "food_crop_groups.csv"

print("\nCopying crops into group folders...")

with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:

    writer = csv.writer(csv_file)

    writer.writerow([
        "filename",
        "original_path",
        "group",
        "food_name_manual",
        "verified"
    ])

    for image_path, group_id in zip(image_paths, labels):

        group_name = f"group_{group_id + 1:02d}"

        group_folder = OUTPUT_FOLDER / group_name
        group_folder.mkdir(parents=True, exist_ok=True)

        destination = group_folder / image_path.name

        # Avoid overwriting if filenames repeat
        if destination.exists():
            destination = group_folder / (
                image_path.parent.name + "_" + image_path.name
            )

        shutil.copy2(image_path, destination)

        writer.writerow([
            image_path.name,
            str(image_path),
            group_name,
            "",
            "No"
        ])


# ==============================
# FINISHED
# ==============================

print("\n====================================")
print("FOOD CROP GROUPING COMPLETED")
print("====================================")

print("Total crops grouped:", len(image_paths))
print("Number of groups:", NUMBER_OF_GROUPS)
print("Group folders:", OUTPUT_FOLDER.resolve())
print("CSV file:", csv_path.resolve())

print("\nOriginal crops remain unchanged.")
