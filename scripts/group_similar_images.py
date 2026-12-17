
from pathlib import Path
import shutil

import torch
import numpy as np
import pandas as pd

from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize
from tqdm import tqdm


# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

IMAGE_DIR = (
    PROJECT_DIR
    / "datasets"
    / "mess_food_dataset"
    / "raw_images"
    / "Mess_images"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "datasets"
    / "mess_food_dataset"
    / "grouped_images"
)

CSV_PATH = (
    PROJECT_DIR
    / "outputs"
    / "image_groups"
    / "image_groups.csv"
)

NUMBER_OF_GROUPS = 12
BATCH_SIZE = 8

DEVICE = torch.device("cpu")


# --------------------------------------------------
# 2. CHECK IMAGE FOLDER
# --------------------------------------------------

if not IMAGE_DIR.exists():
    raise FileNotFoundError(
        f"Image folder not found: {IMAGE_DIR}"
    )

image_paths = sorted(
    [
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]
)

print(f"\nTotal images found: {len(image_paths)}")

if len(image_paths) < NUMBER_OF_GROUPS:
    raise ValueError("Not enough images for clustering.")


# --------------------------------------------------
# 3. LOAD PRETRAINED RESNET50
# --------------------------------------------------

print("\nLoading pretrained ResNet50 model...")

weights = ResNet50_Weights.DEFAULT

model = resnet50(weights=weights)

# Remove the final classification layer.
# The remaining model extracts visual features.
model.fc = torch.nn.Identity()

model = model.to(DEVICE)
model.eval()

preprocess = weights.transforms()

print("Model loaded successfully.")


# --------------------------------------------------
# 4. EXTRACT FEATURES FROM IMAGES
# --------------------------------------------------

all_features = []
valid_image_paths = []

print("\nExtracting image features...")

with torch.no_grad():

    for start in tqdm(
        range(0, len(image_paths), BATCH_SIZE)
    ):

        batch_paths = image_paths[
            start:start + BATCH_SIZE
        ]

        batch_images = []
        batch_valid_paths = []

        for image_path in batch_paths:

            try:
                image = Image.open(image_path).convert("RGB")

                image_tensor = preprocess(image)

                batch_images.append(image_tensor)
                batch_valid_paths.append(image_path)

            except Exception as error:
                print(
                    f"\nSkipping {image_path.name}: {error}"
                )

        if not batch_images:
            continue

        image_batch = torch.stack(batch_images).to(DEVICE)

        features = model(image_batch)

        features = features.cpu().numpy()

        all_features.extend(features)
        valid_image_paths.extend(batch_valid_paths)


if len(valid_image_paths) < NUMBER_OF_GROUPS:
    raise ValueError(
        "Too few valid images were available for clustering."
    )

features_array = np.array(all_features)

print(f"\nFeatures extracted: {len(features_array)}")


# --------------------------------------------------
# 5. NORMALIZE FEATURES
# --------------------------------------------------

features_array = normalize(features_array)


# --------------------------------------------------
# 6. GROUP SIMILAR IMAGES USING K-MEANS
# --------------------------------------------------

print("\nCreating image groups...")

kmeans = KMeans(
    n_clusters=NUMBER_OF_GROUPS,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(features_array)


# --------------------------------------------------
# 7. CREATE OUTPUT FOLDERS
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CSV_PATH.parent.mkdir(parents=True, exist_ok=True)

records = []

print("\nCopying images into their groups...")


# --------------------------------------------------
# 8. COPY IMAGES AND PREPARE CSV
# --------------------------------------------------

for image_path, cluster_id in tqdm(
    zip(valid_image_paths, cluster_labels),
    total=len(valid_image_paths)
):

    group_name = f"group_{cluster_id + 1:02d}"

    group_folder = OUTPUT_DIR / group_name

    group_folder.mkdir(parents=True, exist_ok=True)

    destination = group_folder / image_path.name

    # Copy; do not move or delete originals.
    shutil.copy2(image_path, destination)

    records.append({
        "filename": image_path.name,
        "original_path": str(image_path),
        "group": group_name,
        "food_name_manual": "",
        "verified": "No"
    })


# --------------------------------------------------
# 9. SAVE CSV
# --------------------------------------------------

df = pd.DataFrame(records)

df = df.sort_values(
    by=["group", "filename"]
)

df.to_csv(CSV_PATH, index=False)


# --------------------------------------------------
# 10. DISPLAY SUMMARY
# --------------------------------------------------

print("\n" + "=" * 50)
print("IMAGE GROUPING COMPLETED")
print("=" * 50)

print(f"Original images: {len(image_paths)}")
print(f"Successfully grouped: {len(records)}")
print(f"Number of groups: {NUMBER_OF_GROUPS}")

print("\nImages per group:")

print(
    df.groupby("group").size().to_string()
)

print("\nGrouped images folder:")
print(OUTPUT_DIR)

print("\nCSV file:")
print(CSV_PATH)

print("\nOriginal images have not been modified.")
