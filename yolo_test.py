from ultralytics import YOLO
import os

model = YOLO("yolov8n.pt")

# Get any image from test folder
img_path = os.path.join("data/test/low", os.listdir("data/test/low")[0])

print("Using image:", img_path)

results = model(img_path, save=True)

print("YOLO test done")