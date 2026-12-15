
from pathlib import Path
import cv2
import numpy as np

# Folder containing class_0 to class_13
source_folder = Path("runs/class_id_examples")

# Where contact sheets will be saved
output_folder = Path("runs/contact_sheets")
output_folder.mkdir(parents=True, exist_ok=True)

# Each class gets a row of 10 food images
thumbnail_width = 110
thumbnail_height = 85
label_width = 100

def create_contact_sheet(class_ids, output_name):

    rows = len(class_ids)
    columns = 10

    sheet = np.full(
        (rows * 115, label_width + columns * thumbnail_width, 3),
        255,
        dtype=np.uint8
    )

    for row, class_id in enumerate(class_ids):

        class_folder = source_folder / f"class_{class_id}"

        image_files = sorted(class_folder.glob("*.jpg"))

        # Write class ID on the left
        cv2.putText(
            sheet,
            f"CLASS {class_id}",
            (10, row * 115 + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )

        for column, image_path in enumerate(image_files[:10]):

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            thumbnail = cv2.resize(
                image,
                (thumbnail_width, thumbnail_height)
            )

            x = label_width + column * thumbnail_width
            y = row * 115 + 15

            sheet[
                y:y + thumbnail_height,
                x:x + thumbnail_width
            ] = thumbnail

    output_path = output_folder / output_name
    cv2.imwrite(str(output_path), sheet)

    print("Saved:", output_path)


create_contact_sheet(range(0, 7), "classes_00_06.jpg")
create_contact_sheet(range(7, 14), "classes_07_13.jpg")

print("\nContact sheets created successfully!")
