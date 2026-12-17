from pathlib import Path
import csv

LABEL_FILE = Path("outputs/image_groups/group_food_labels.csv")
SHEET_FOLDER = Path("outputs/food_crop_groups/contact_sheets")
GROUP_COUNT = 30


def load_labels():
    labels = {}

    if LABEL_FILE.exists():
        with open(LABEL_FILE, "r", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)

            for row in reader:
                labels[row["group_name"]] = row

    return labels


def save_labels(labels):
    LABEL_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(LABEL_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "group_name",
            "food_name",
            "verified",
            "notes"
        ])

        for i in range(1, GROUP_COUNT + 1):
            group_name = f"group_{i:02d}"
            row = labels.get(group_name, {})

            writer.writerow([
                group_name,
                row.get("food_name", ""),
                row.get("verified", "No"),
                row.get("notes", "")
            ])


def main():
    labels = load_labels()

    print("\nMESS MASTER AI FOOD LABELING")
    print("Enter food name, MIXED, UNKNOWN, SKIP, or EXIT")

    for i in range(1, GROUP_COUNT + 1):
        group_name = f"group_{i:02d}"
        row = labels.get(group_name, {})

        print("\n----------------------------")
        print("Group:", group_name)
        print("Current label:", row.get("food_name", ""))

        sheet_path = SHEET_FOLDER / f"{group_name}.jpg"

        if sheet_path.exists():
            print("Contact sheet:", sheet_path.resolve())

        food_name = input(
            "Food name / MIXED / UNKNOWN / SKIP / EXIT: "
        ).strip()

        if food_name.upper() == "EXIT":
            save_labels(labels)
            print("Progress saved.")
            return

        if food_name.upper() == "SKIP":
            continue

        if food_name.upper() == "MIXED":
            labels[group_name] = {
                "group_name": group_name,
                "food_name": "",
                "verified": "No",
                "notes": "Mixed food group"
            }

        elif food_name.upper() == "UNKNOWN":
            labels[group_name] = {
                "group_name": group_name,
                "food_name": "",
                "verified": "No",
                "notes": "Food unidentified"
            }

        elif food_name:
            confirm = input(
                "Are you confident about this label? (yes/no): "
            ).strip().lower()

            labels[group_name] = {
                "group_name": group_name,
                "food_name": food_name,
                "verified": "Yes" if confirm == "yes" else "No",
                "notes": ""
            }

        save_labels(labels)
        print("Saved.")

    print("\nAll groups reviewed.")
    save_labels(labels)


if __name__ == "__main__":
    main()