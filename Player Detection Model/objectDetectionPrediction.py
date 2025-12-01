from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

model.predict(
    source="1.mp4",
    conf=0.25,
    save=True,
    show=False
)
