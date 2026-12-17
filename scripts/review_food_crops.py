
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import math

PROJECT_DIR = Path(__file__).resolve().parent.parent

CROP_DIR = PROJECT_DIR / "outputs" / "food_crops_test" / "crops"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "food_crops_test" / "review"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

COLUMNS = 4
THUMB_W = 240
THUMB_H = 190
LABEL_H = 45
PADDING = 12

try:
    font = ImageFont.truetype("arial.ttf", 14)
except OSError:
    font = ImageFont.load_default()

for class_folder in sorted(CROP_DIR.iterdir()):

    if not class_folder.is_dir():
        continue

    images = sorted(
        p for p in class_folder.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    if not images:
        continue

    rows = math.ceil(len(images) / COLUMNS)

    tile_w = THUMB_W + PADDING * 2
    tile_h = THUMB_H + LABEL_H + PADDING * 2

    sheet = Image.new(
        "RGB",
        (COLUMNS * tile_w, rows * tile_h),
        "white"
    )

    draw = ImageDraw.Draw(sheet)

    for i, path in enumerate(images):

        try:
            img = Image.open(path).convert("RGB")
            img.thumbnail((THUMB_W, THUMB_H))

            col = i % COLUMNS
            row = i // COLUMNS

            x = col * tile_w + PADDING
            y = row * tile_h + PADDING

            img_x = x + (THUMB_W - img.width) // 2
            img_y = y + (THUMB_H - img.height) // 2

            sheet.paste(img, (img_x, img_y))

            draw.text(
                (x, y + THUMB_H + 5),
                path.name,
                fill="black",
                font=font
            )

        except Exception as error:
            print(f"Error: {path.name}: {error}")

    output_path = OUTPUT_DIR / f"{class_folder.name}.jpg"
    sheet.save(output_path, quality=90)

    print(f"Created: {output_path.name}")

print("\nAll crop contact sheets created.")
print(f"Review folder: {OUTPUT_DIR}")
