from ultralytics import YOLO

model = YOLO("yolov8n.pt")  # downloads pretrained nano weights

model.train(
    data="data.yaml",
    epochs=50,
    imgsz=640,
    batch=8,
    device="mps",
    project="runs",
    name="robomasters",
)