import sys
sys.path.insert(0, "D:/wildfire-detection")
import glob
from ultralytics import YOLO

model = YOLO("D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt")
test_imgs = glob.glob("D:/wildfire-detection/data/prepared/images/test/*.jpg")

smoke_imgs = []
for p in test_imgs:
    res = model.predict(p, conf=0.25, verbose=False)[0]
    for b in res.boxes:
        cls_id = int(b.cls[0].item())
        if model.names[cls_id] == "smoke":
            smoke_imgs.append((p, float(b.conf[0].item())))
            break
    if len(smoke_imgs) >= 3:
        break

print("Smoke Detections Found:")
for p, c in smoke_imgs:
    print(f"  {p} | Smoke Conf: {c:.4f}")