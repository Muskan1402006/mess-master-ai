
import csv
from pathlib import Path

output_path = Path("outputs/image_groups/group_food_labels.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)

    writer.writerow([
        "group_name",
        "food_name",
        "verified",
        "notes"
    ])

    for i in range(1, 31):
        writer.writerow([
            f"group_{i:02d}",
            "",
            "No",
            ""
        ])

print("Food label template created:")
print(output_path.resolve())
print("Total groups: 30")
