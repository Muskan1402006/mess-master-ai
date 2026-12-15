
from pathlib import Path
import yaml

yaml_path = Path("data_test.yaml")

with open(yaml_path, "r") as file:
    config = yaml.safe_load(file)

dataset_path = Path(config["path"])

print("DATASET VALIDATION")
print("------------------")

for split in ["train", "val", "test"]:

    image_folder = dataset_path / config[split]

    # Labels are in the same split folder as images
    label_folder = image_folder.parent / "labels"

    images = list(image_folder.glob("*"))
    labels = list(label_folder.glob("*.txt"))

    print(f"\n{split.upper()}")
    print("Image folder exists:", image_folder.exists())
    print("Images found:", len(images))
    print("Label folder exists:", label_folder.exists())
    print("Labels found:", len(labels))

    if len(images) == len(labels):
        print("Image-label count: MATCH")
    else:
        print("Image-label count: CHECK REQUIRED")

print("\nNumber of classes:", config["nc"])
print("Class names:", config["names"])
