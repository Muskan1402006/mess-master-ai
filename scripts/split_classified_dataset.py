from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit
from collections import Counter
import shutil
import random

SOURCE = Path("datasets/mess_food_dataset/classified")
DEST = Path("datasets/mess_food_dataset/split")

random.seed(42)

# Supported image types
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

images = []
groups = []

print("Loading classified food images...")

for class_folder in sorted(SOURCE.iterdir()):
    if not class_folder.is_dir():
        continue

    for image in class_folder.iterdir():
        if image.suffix.lower() not in EXTENSIONS:
            continue

        # Extract original WhatsApp photo ID
        if "_detection_" in image.stem:
            group_id = image.stem.split("_detection_")[0]
        else:
            group_id = image.stem

        images.append(image)
        groups.append(group_id)

print("Total images:", len(images))
print("Unique original photos:", len(set(groups)))

# First split: 70% train, 30% temporary
split1 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.30,
    random_state=42
)

train_idx, temp_idx = next(
    split1.split(images, groups=groups)
)

train_images = [images[i] for i in train_idx]
temp_images = [images[i] for i in temp_idx]

temp_groups = [groups[i] for i in temp_idx]

# Second split: temporary set into 15% validation and 15% test
split2 = GroupShuffleSplit(
    n_splits=1,
    test_size=0.50,
    random_state=42
)

val_idx, test_idx = next(
    split2.split(temp_images, groups=temp_groups)
)

val_images = [temp_images[i] for i in val_idx]
test_images = [temp_images[i] for i in test_idx]

splits = {
    "train": train_images,
    "val": val_images,
    "test": test_images
}

# Remove previous split if it exists
if DEST.exists():
    shutil.rmtree(DEST)

# Copy images into split folders
for split_name, split_images in splits.items():

    print(f"\nCreating {split_name} dataset...")

    for image in split_images:

        class_name = image.parent.name

        output_folder = DEST / split_name / class_name
        output_folder.mkdir(parents=True, exist_ok=True)

        shutil.copy2(image, output_folder / image.name)

# Print counts
print("\n" + "=" * 40)
print("DATASET SPLIT COMPLETED")
print("=" * 40)

for split_name, split_images in splits.items():

    print(f"\n{split_name.upper()}: {len(split_images)} images")

    counts = Counter(image.parent.name for image in split_images)

    for class_name, count in sorted(counts.items()):
        print(f"{class_name}: {count}")

print("\nDataset saved at:")
print(DEST.resolve())