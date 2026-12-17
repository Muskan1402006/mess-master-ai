
from pathlib import Path
import csv
import shutil
import re


# =====================================
# PATHS
# =====================================

LABEL_FILE = Path("outputs/image_groups/group_food_labels.csv")

SOURCE_FOLDER = Path("outputs/food_crop_groups")

DESTINATION_FOLDER = Path("datasets/mess_food_dataset/classified")

REPORT_FILE = Path("outputs/image_groups/dataset_organization_report.csv")


# =====================================
# HELPER FUNCTION
# =====================================

def clean_folder_name(food_name):
    food_name = food_name.strip()
    food_name = re.sub(r'[<>:"/\\|?*]', "_", food_name)
    food_name = food_name.rstrip(". ")
    return food_name


# =====================================
# VALIDATE INPUT
# =====================================

if not LABEL_FILE.exists():
    raise FileNotFoundError(
        f"Label file not found: {LABEL_FILE}"
    )

if not SOURCE_FOLDER.exists():
    raise FileNotFoundError(
        f"Source folder not found: {SOURCE_FOLDER}"
    )


DESTINATION_FOLDER.mkdir(parents=True, exist_ok=True)
REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)


# =====================================
# READ LABELS
# =====================================

print("Reading food label mapping...")

with open(LABEL_FILE, "r", encoding="utf-8-sig") as file:
    reader = csv.DictReader(file)
    labels = list(reader)


# =====================================
# ORGANIZE VERIFIED GROUPS
# =====================================

total_copied = 0
skipped_groups = 0
report_rows = []

print("\nOrganizing verified food crops...\n")

for row in labels:

    group_name = row["group_name"].strip()
    food_name = row["food_name"].strip()
    verified = row["verified"].strip().lower()

    if not food_name or verified not in ("yes", "true", "1"):
        print(f"Skipping unverified group: {group_name}")
        skipped_groups += 1
        continue

    source_group = SOURCE_FOLDER / group_name

    if not source_group.exists():
        print(f"WARNING: Group folder missing: {source_group}")
        continue

    folder_name = clean_folder_name(food_name)

    if not folder_name:
        print(f"WARNING: Invalid food name in {group_name}")
        continue

    food_folder = DESTINATION_FOLDER / folder_name
    food_folder.mkdir(parents=True, exist_ok=True)

    image_paths = list(source_group.glob("*.jpg"))

    copied_count = 0

    for image_path in image_paths:

        destination = food_folder / image_path.name

        if destination.exists():
            destination = food_folder / (
                f"{group_name}_{image_path.name}"
            )

        shutil.copy2(image_path, destination)

        copied_count += 1
        total_copied += 1

    print(
        f"{group_name} -> {food_name}: "
        f"{copied_count} images"
    )

    report_rows.append([
        group_name,
        food_name,
        copied_count,
        "Verified"
    ])


# =====================================
# SAVE REPORT
# =====================================

with open(REPORT_FILE, "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "group_name",
        "food_name",
        "images_copied",
        "status"
    ])

    writer.writerows(report_rows)


# =====================================
# FINISHED
# =====================================

print("\n====================================")
print("DATASET ORGANIZATION COMPLETED")
print("====================================")

print("Verified groups:", len(report_rows))
print("Skipped groups:", skipped_groups)
print("Total images copied:", total_copied)

print("Dataset folder:", DESTINATION_FOLDER.resolve())
print("Report:", REPORT_FILE.resolve())

print("\nOriginal crops remain unchanged.")

