from ultralytics import YOLO
import cv2
import random

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    person = 0

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            label = model.names[cls]

            if label == "person":
                person += 1

    helmet_missing = True if person > 0 else False

    # Simulated sensor
    heart = random.randint(60,120)
    fall = random.choice([0,1])

    risk = 0
    if helmet_missing: risk += 3
    if heart > 100: risk += 2
    if fall == 1: risk += 5

    print("Risk:", risk)

    if risk > 5:
        print("🚨 ALERT!")

    cv2.imshow("Detection", results[0].plot())

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()