from ultralytics import YOLO

# Load your already trained model
model = YOLO("runs/detect/train-5/weights/best.pt")

# Train again (only few epochs needed)
model.train(
    data="dataset/data.yaml",
    epochs=5,
    imgsz=512
)