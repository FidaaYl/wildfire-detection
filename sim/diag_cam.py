import sys
sys.path.insert(0, "D:/wildfire-detection")
import glob
import cv2
from ultralytics import YOLO

test_imgs = glob.glob("D:/wildfire-detection/data/prepared/images/test/*.jpg")[:5]
model = YOLO("D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt")

for img_path in test_imgs:
    frame = cv2.imread(img_path)
    res = model.predict(frame, conf=0.25, verbose=False)[0]
    print(f"Image: {img_path.split('\\')[-1]} | Detections: {len(res.boxes)}")
    for b in res.boxes:
        cls_id = int(b.cls[0].item())
        conf = float(b.conf[0].item())
        print(f"   -> Class: {model.names[cls_id]} | Conf: {conf:.4f} | Box: {b.xyxy[0].tolist()}")