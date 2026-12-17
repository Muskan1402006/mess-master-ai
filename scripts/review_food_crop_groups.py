
from pathlib import Path
import math

from PIL import Image, ImageDraw, ImageFont


# =================================
# PATHS AND SETTINGS
# =================================

INPUT_FOLDER = Path("outputs/food_crop_groups")
OUTPUT_FOLDER = Path("outputs/food_crop_groups/contact_sheets")

THUMB_WIDTH = 150
THUMB_HEIGHT = 130
LABEL_HEIGHT = 30
COLUMNS = 5


# =================================
# CREATE OUTPUT FOLDER
# =================================

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

group_folders = sorted(
    folder for folder in INPUT_FOLDER.iterdir()
    if folder.is_dir() and folder.name.startswith("group_")
    and folder.name != "contact_sheets"
)

print("Groups found:", len(group_folders))


# =================================
# CREATE CONTACT SHEETS
# =================================

for group_folder in group_folders:

    image_paths = sorted(group_folder.glob("*.jpg"))

    if not image_paths:
        continue

    rows = math.ceil(len(image_paths) / COLUMNS)

    sheet_width = COLUMNS * THUMB_WIDTH
    sheet_height = rows * (THUMB_HEIGHT + LABEL_HEIGHT)

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    print(f"Creating sheet: {group_folder.name}")
    print("Images:", len(image_paths))

    for index, image_path in enumerate(image_paths):

        try:
            image = Image.open(image_path).convert("RGB")
            image.thumbnail((THUMB_WIDTH - 10, THUMB_HEIGHT - 10))

            column = index % COLUMNS
            row = index // COLUMNS

            x = column * THUMB_WIDTH
            y = row * (THUMB_HEIGHT + LABEL_HEIGHT)

            image_x = x + (THUMB_WIDTH - image.width) // 2
            image_y = y + (THUMB_HEIGHT - image.height) // 2

            sheet.paste(image, (image_x, image_y))

            draw.text(
                (x + 5, y + THUMB_HEIGHT),
                image_path.name[:22],
                fill="black"
            )

        except Exception as error:
            print("Error reading:", image_path)
            print(error)

    output_path = OUTPUT_FOLDER / f"{group_folder.name}.jpg"

    sheet.save(output_path, quality=90)

    print("Saved:", output_path)


# =================================
# FINISHED
# =================================

print("\n=================================")
print("CONTACT SHEETS CREATED")
print("=================================")

print("Output folder:", OUTPUT_FOLDER.resolve())
print("Total groups:", len(group_folders))
