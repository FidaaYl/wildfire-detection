import sys
sys.path.insert(0, "D:/wildfire-detection")
import glob
import cv2
from ultralytics import YOLO

test_imgs = glob.glob("D:/wildfire-detection/data/prepared/images/test/*.jpg")[:100]
model = YOLO("D:/wildfire-detection/runs/detect/wildfire_yolo11n/weights/best.pt")

best_imgs = []
for p in test_imgs:
    frame = cv2.imread(p)
    if frame is None:
        continue
    res = model.predict(frame, conf=0.35, verbose=False)[0]
    if len(res.boxes) > 0:
        top_conf = max(b.conf[0].item() for b in res.boxes)
        best_imgs.append((p, top_conf))

best_imgs.sort(key=lambda x: x[1], reverse=True)
print("Top 5 Fire Test Images:")
for p, c in best_imgs[:5]:
    print(f"  {p} | Top Conf: {c:.4f}")