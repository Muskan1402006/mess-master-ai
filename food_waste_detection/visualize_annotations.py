
from pathlib import Path
import cv2

images_folder = Path(
    "datasets/Indian Food.v2i.yolov8/train/images"
)

labels_folder = Path(
    "datasets/Indian Food.v2i.yolov8/train/labels"
)

image_files = sorted(
    list(images_folder.glob("*.jpg")) +
    list(images_folder.glob("*.jpeg")) +
    list(images_folder.glob("*.png"))
)

print("Total images:", len(image_files))

index = 0

while index < len(image_files):

    image_path = image_files[index]

    label_path = labels_folder / (image_path.stem + ".txt")

    image = cv2.imread(str(image_path))

    if image is None:
        index += 1
        continue

    height, width = image.shape[:2]

    if label_path.exists():

        with open(label_path, "r") as file:
            annotations = file.readlines()

        for annotation in annotations:

            values = annotation.strip().split()

            if len(values) != 5:
                continue

            class_id = int(values[0])

            x_center = float(values[1]) * width
            y_center = float(values[2]) * height
            box_width = float(values[3]) * width
            box_height = float(values[4]) * height

            x1 = int(x_center - box_width / 2)
            y1 = int(y_center - box_height / 2)
            x2 = int(x_center + box_width / 2)
            y2 = int(y_center + box_height / 2)

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image,
                f"Class ID: {class_id}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.putText(
        image,
        f"Image {index + 1}/{len(image_files)}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.imshow("Dataset Inspection - Press N for Next, Q to Quit", image)

    key = cv2.waitKey(0) & 0xFF

    if key == ord("n"):
        index += 1

    elif key == ord("q"):
        break

cv2.destroyAllWindows()
