
from pathlib import Path
from collections import defaultdict
import cv2

# Dataset folders
images_folder = Path(
    "datasets/Indian Food.v2i.yolov8/train/images"
)

labels_folder = Path(
    "datasets/Indian Food.v2i.yolov8/train/labels"
)

# Where cropped examples will be saved
output_folder = Path("runs/class_id_examples")

# Store up to 10 examples for each class
class_examples = defaultdict(int)
MAX_EXAMPLES = 10

image_extensions = ["*.jpg", "*.jpeg", "*.png"]

image_files = []

for extension in image_extensions:
    image_files.extend(images_folder.glob(extension))

print("Images found:", len(image_files))

# Process images and their annotations
for image_path in image_files:

    label_path = labels_folder / (image_path.stem + ".txt")

    if not label_path.exists():
        continue

    image = cv2.imread(str(image_path))

    if image is None:
        continue

    height, width = image.shape[:2]

    with open(label_path, "r") as file:
        annotations = file.readlines()

    for annotation in annotations:

        values = annotation.strip().split()

        if len(values) != 5:
            continue

        class_id = int(values[0])

        if class_examples[class_id] >= MAX_EXAMPLES:
            continue

        # Convert normalized YOLO coordinates to pixels
        x_center = float(values[1]) * width
        y_center = float(values[2]) * height
        box_width = float(values[3]) * width
        box_height = float(values[4]) * height

        x1 = max(0, int(x_center - box_width / 2))
        y1 = max(0, int(y_center - box_height / 2))
        x2 = min(width, int(x_center + box_width / 2))
        y2 = min(height, int(y_center + box_height / 2))

        # Crop the annotated object
        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        # Create a folder for this class
        class_folder = output_folder / f"class_{class_id}"
        class_folder.mkdir(parents=True, exist_ok=True)

        # Save the cropped example
        filename = f"example_{class_examples[class_id] + 1}.jpg"

        cv2.imwrite(str(class_folder / filename), crop)

        class_examples[class_id] += 1

# Print final results
print("\nCLASS EXAMPLES SAVED")
print("--------------------")

for class_id in sorted(class_examples):
    print(
        f"Class {class_id}: "
        f"{class_examples[class_id]} examples"
    )

print("\nSaved inside:", output_folder)
