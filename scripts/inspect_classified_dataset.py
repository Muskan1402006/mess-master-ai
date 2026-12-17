
from pathlib import Path
from PIL import Image
import hashlib
import csv

# Project paths
DATASET_DIR = Path("datasets/mess_food_dataset/classified")
REPORT_DIR = Path("outputs/image_groups")

REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

image_records = []
class_counts = {}
duplicate_hashes = {}
broken_images = 0

print("\nInspecting classified food dataset...\n")

if not DATASET_DIR.exists():
    print("ERROR: Dataset folder not found!")
    print(DATASET_DIR.resolve())
    raise SystemExit

food_classes = sorted(
    folder for folder in DATASET_DIR.iterdir()
    if folder.is_dir()
)

for food_class in food_classes:

    class_name = food_class.name
    class_counts[class_name] = 0

    images = sorted(
        file for file in food_class.iterdir()
        if file.is_file()
        and file.suffix.lower() in IMAGE_EXTENSIONS
    )

    print(f"\nChecking class: {class_name}")
    print(f"Images found: {len(images)}")

    for image_path in images:

        record = {
            "class_name": class_name,
            "image_name": image_path.name,
            "image_path": str(image_path),
            "width": "",
            "height": "",
            "file_size_kb": round(image_path.stat().st_size / 1024, 2),
            "sha256": "",
            "duplicate": "No",
            "status": "OK"
        }

        try:
            # Verify image integrity
            with Image.open(image_path) as img:
                img.verify()

            # Read dimensions after verification
            with Image.open(image_path) as img:
                width, height = img.size

            record["width"] = width
            record["height"] = height

            # Calculate file hash
            file_hash = hashlib.sha256(
                image_path.read_bytes()
            ).hexdigest()

            record["sha256"] = file_hash

            if file_hash in duplicate_hashes:
                record["duplicate"] = "Yes"
                duplicate_hashes[file_hash].append(
                    str(image_path)
                )
            else:
                duplicate_hashes[file_hash] = [
                    str(image_path)
                ]

            class_counts[class_name] += 1

        except Exception as error:
            record["status"] = f"ERROR: {error}"
            broken_images += 1

        image_records.append(record)

# Save detailed image report
details_csv = REPORT_DIR / "classified_dataset_details.csv"

with open(details_csv, "w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=image_records[0].keys()
        if image_records else [
            "class_name", "image_name", "image_path",
            "width", "height", "file_size_kb",
            "sha256", "duplicate", "status"
        ]
    )

    writer.writeheader()
    writer.writerows(image_records)

# Save class summary
summary_csv = REPORT_DIR / "classified_dataset_summary.csv"

with open(summary_csv, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["Food Class", "Valid Images"])

    for class_name, count in class_counts.items():
        writer.writerow([class_name, count])

# Print final results
total_valid = sum(class_counts.values())
total_duplicates = sum(
    1 for record in image_records
    if record["duplicate"] == "Yes"
)

print("\n" + "=" * 40)
print("DATASET QUALITY CHECK COMPLETED")
print("=" * 40)

print(f"\nTotal classes: {len(class_counts)}")
print(f"Valid images: {total_valid}")
print(f"Broken images: {broken_images}")
print(f"Duplicate files: {total_duplicates}")

print("\nImages per class:")

for class_name, count in class_counts.items():
    print(f"{class_name}: {count}")

print("\nReports saved:")
print(details_csv.resolve())
print(summary_csv.resolve())
