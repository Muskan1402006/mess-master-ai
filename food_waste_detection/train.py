
from ultralytics import YOLO

# Step 1: Load the YOLOv8 Nano model
model = YOLO("yolov8n.pt")

# Step 2: Start model training
results = model.train(
    data="data_test.yaml",
    epochs=20,
    imgsz=416,
    batch=4,
    device="cpu",
    workers=0,
    project="runs/food_detection",
    name="yolov8n_experiment_01",
    exist_ok=True,
    plots=True
)

print("\nTraining completed!")
print("Best model saved at:")
print("runs/food_detection/yolov8n_experiment_01/weights/best.pt")
