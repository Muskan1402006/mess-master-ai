
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps
import math

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent

GROUPS_DIR = (
    PROJECT_DIR
    / "datasets"
    / "mess_food_dataset"
    / "grouped_images"
)

OUTPUT_DIR = (
    PROJECT_DIR
    / "outputs"
    / "image_groups"
    / "contact_sheets"
)

# Contact sheet settings
COLUMNS = 4
THUMB_WIDTH = 220
THUMB_HEIGHT = 170
LABEL_HEIGHT = 35
PADDING = 12

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not GROUPS_DIR.exists():
    raise FileNotFoundError(
        f"Grouped images folder not found: {GROUPS_DIR}"
    )

group_folders = sorted(
    folder
    for folder in GROUPS_DIR.iterdir()
    if folder.is_dir()
)

print(f"Groups found: {len(group_folders)}")

for group_folder in group_folders:

    image_paths = sorted(
        path
        for path in group_folder.iterdir()
        if path.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    if not image_paths:
        print(f"Skipping empty folder: {group_folder.name}")
        continue

    rows = math.ceil(len(image_paths) / COLUMNS)

    tile_width = THUMB_WIDTH + 2 * PADDING
    tile_height = THUMB_HEIGHT + LABEL_HEIGHT + 2 * PADDING

    sheet_width = COLUMNS * tile_width
    sheet_height = rows * tile_height

    sheet = Image.new(
        "RGB",
        (sheet_width, sheet_height),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    try:
        font = ImageFont.truetype("arial.ttf", 15)
    except OSError:
        font = ImageFont.load_default()

    successful = 0

    for index, image_path in enumerate(image_paths):

        try:
            image = Image.open(image_path)
            image = ImageOps.exif_transpose(image).convert("RGB")

            image.thumbnail((THUMB_WIDTH, THUMB_HEIGHT))

            column = index % COLUMNS
            row = index // COLUMNS

            x = column * tile_width + PADDING
            y = row * tile_height + PADDING

            # Center the thumbnail in its tile
            image_x = x + (THUMB_WIDTH - image.width) // 2
            image_y = y + (THUMB_HEIGHT - image.height) // 2

            sheet.paste(image, (image_x, image_y))

            # Write filename below the thumbnail
            filename = image_path.name

            draw.text(
                (x, y + THUMB_HEIGHT + 5),
                filename,
                fill="black",
                font=font
            )

            successful += 1

        except Exception as error:
            print(f"Could not process {image_path.name}: {error}")

    output_path = OUTPUT_DIR / f"{group_folder.name}.jpg"

    sheet.save(output_path, quality=90)

    print(
        f"{group_folder.name}: "
        f"{successful}/{len(image_paths)} images -> {output_path.name}"
    )

print("\nCONTACT SHEETS CREATED")
print(f"Output folder: {OUTPUT_DIR}")
