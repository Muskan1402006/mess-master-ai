
from pathlib import Path

# Step 1: Locate the actual training labels folder
labels_folder = Path(
    "datasets/Indian Food.v2i.yolov8/train/labels"
)

# Step 2: Check whether the folder exists
if not labels_folder.exists():
    print("ERROR: Labels folder not found!")
    print("Checked path:", labels_folder.resolve())

else:
    print("Labels folder found:", labels_folder)

    # Step 3: Find all annotation files
    label_files = list(labels_folder.glob("*.txt"))

    print("Total annotation files:", len(label_files))

    # Step 4: Store unique class IDs
    class_ids = set()

    # Step 5: Read every annotation file
    for file in label_files:

        with open(file, "r") as f:

            for line in f:
                values = line.strip().split()

                if values:
                    class_id = int(values[0])
                    class_ids.add(class_id)

    # Step 6: Display results
    print("Class IDs found:", sorted(class_ids))
    print("Number of classes found:", len(class_ids))
