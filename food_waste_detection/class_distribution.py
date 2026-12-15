
from pathlib import Path
from collections import Counter

# Locate training annotation files
labels_folder = Path(
    "datasets/Indian Food.v2i.yolov8/train/labels"
)

# Store the frequency of each class
class_counts = Counter()

# Read every annotation file
for label_file in labels_folder.glob("*.txt"):

    with open(label_file, "r") as file:

        for line in file:

            values = line.strip().split()

            if values:
                class_id = int(values[0])
                class_counts[class_id] += 1

# Display results
print("\nFOOD CLASS DISTRIBUTION")
print("-----------------------")

for class_id, count in sorted(class_counts.items()):

    print(f"Class ID {class_id}: {count} annotations")

print("-----------------------")
print("Total annotations:", sum(class_counts.values()))
print("Total classes:", len(class_counts))
