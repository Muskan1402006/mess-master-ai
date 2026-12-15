
from pathlib import Path
from ultralytics import YOLO

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load trained model
model = YOLO(str(PROJECT_ROOT / "models" / "best.pt"))

# Input image
image_path = PROJECT_ROOT / "test_images" / "food.jpg"

# Output directory inside this project
output_dir = PROJECT_ROOT / "runs" / "predictions"

# Check input image
if not image_path.exists():
    raise FileNotFoundError(f"Image not found: {image_path}")

# Run prediction
results = model.predict(
    source=str(image_path),
    imgsz=416,
    conf=0.25,
    device="cpu",
    save=True,
    project=str(output_dir),
    name="food_test",
    exist_ok=True
)

# Display detections
for result in results:
    print("\nDetected objects:")

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        print(f"Class ID: {class_id}")
        print(f"Confidence: {confidence:.3f}")

print("\nPrediction completed!")
print("Open this folder:")
print(output_dir / "food_test")
