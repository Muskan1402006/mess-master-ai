
from pathlib import Path
import csv

from ultralytics import YOLO
from PIL import Image


# -----------------------------------------
# 1. PROJECT PATHS
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_DIR / "models" / "best.pt"

IMAGE_DIR = (
    PROJECT_DIR
    / "datasets"
    / "mess_food_dataset"
    / "raw_images"
    / "Mess_images"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "food_crops_test"
)

CROP_DIR = OUTPUT_DIR / "crops"
PREVIEW_DIR = OUTPUT_DIR / "previews"

NUMBER_OF_IMAGES = 200
CONFIDENCE = 0.25
PADDING_RATIO = 0.30


# -----------------------------------------
# 2. CHECK PATHS
# -----------------------------------------

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not IMAGE_DIR.exists():
    raise FileNotFoundError(f"Image folder not found: {IMAGE_DIR}")

CROP_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------
# 3. LOAD YOLO MODEL
# -----------------------------------------

print("\nLoading YOLO model...")

model = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")


# -----------------------------------------
# 4. SELECT FIRST FIVE PHOTOS
# -----------------------------------------

image_paths = sorted(
    [
        path
        for path in IMAGE_DIR.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    ]
)[:NUMBER_OF_IMAGES]

print(f"\nImages selected: {len(image_paths)}")

if not image_paths:
    raise ValueError("No images found.")


# -----------------------------------------
# 5. DETECT AND CROP FOOD REGIONS
# -----------------------------------------

csv_records = []
total_crops = 0

for image_number, image_path in enumerate(image_paths, start=1):

    print(
        f"\nProcessing image {image_number}/{len(image_paths)}: "
        f"{image_path.name}"
    )

    image = Image.open(image_path).convert("RGB")

    width, height = image.size

    results = model.predict(
        source=str(image_path),
        imgsz=640,
        conf=CONFIDENCE,
        iou=0.5,
        device="cpu",
        verbose=False
    )

    result = results[0]

    # Save annotated image for visual inspection
    annotated_image = result.plot()

    from PIL import Image as PILImage

    preview = PILImage.fromarray(annotated_image[:, :, ::-1])

    preview_path = PREVIEW_DIR / f"preview_{image_number:02d}.jpg"
    preview.save(preview_path)

    if result.boxes is None or len(result.boxes) == 0:
        print("No food regions detected.")
        continue

    detection_count = 0

    for detection_number, box in enumerate(result.boxes, start=1):

        x1, y1, x2, y2 = box.xyxy[0].tolist()

        confidence = float(box.conf[0])
        class_id = int(box.cls[0])

        # Add padding around the detected serving
        box_width = x2 - x1
        box_height = y2 - y1

        pad_x = box_width * PADDING_RATIO
        pad_y = box_height * PADDING_RATIO

        x1 = max(0, int(x1 - pad_x))
        y1 = max(0, int(y1 - pad_y))
        x2 = min(width, int(x2 + pad_x))
        y2 = min(height, int(y2 + pad_y))

        # Ignore extremely small detections
        if x2 - x1 < 20 or y2 - y1 < 20:
            continue

        # Crop the complete detected region
        food_crop = image.crop((x1, y1, x2, y2))

        class_folder = CROP_DIR / f"class_{class_id:02d}"
        class_folder.mkdir(parents=True, exist_ok=True)

        crop_filename = (
            f"{image_path.stem}_detection_{detection_number:02d}.jpg"
        )

        crop_path = class_folder / crop_filename

        food_crop.save(crop_path, quality=95)

        csv_records.append({
            "source_image": image_path.name,
            "crop_filename": crop_filename,
            "class_id": class_id,
            "confidence": round(confidence, 4),
            "crop_path": str(crop_path),
            "food_name_manual": ""
        })

        detection_count += 1
        total_crops += 1

    print(f"Food regions detected: {detection_count}")


# -----------------------------------------
# 6. SAVE DETECTION DETAILS
# -----------------------------------------

csv_path = OUTPUT_DIR / "crop_details.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as file:

    fieldnames = [
        "source_image",
        "crop_filename",
        "class_id",
        "confidence",
        "crop_path",
        "food_name_manual"
    ]

    writer = csv.DictWriter(file, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(csv_records)


# -----------------------------------------
# 7. FINAL SUMMARY
# -----------------------------------------

print("\n" + "=" * 45)
print("FOOD CROPPING TEST COMPLETED")
print("=" * 45)

print(f"Original photos tested: {len(image_paths)}")
print(f"Total food crops created: {total_crops}")
print(f"Crop folders: {CROP_DIR}")
print(f"Annotated previews: {PREVIEW_DIR}")
print(f"CSV file: {csv_path}")

print("\nOriginal photos remain unchanged.")

