from ultralytics import YOLO
import random

model = YOLO("runs/detect/train-5/weights/best.pt")

def detect_frame(frame):
    results = model(frame, verbose=False)

    helmet = False
    vest = False
    person = 0

    for r in results:
        for box in r.boxes:
            label = model.names[int(box.cls[0])]

            if "person" in label:
                person += 1
            elif "helmet" in label:
                helmet = True
            elif "vest" in label:
                vest = True

    # Simulated heart rate
    heart = random.randint(70, 110)

    risk = 0
    if person > 0 and not helmet:
        risk += 4
    if person > 0 and not vest:
        risk += 3
    if heart > 100:
        risk += 2

    stats = {
        "person": person,
        "helmet": helmet,
        "vest": vest,
        "risk": risk,
        "heart": heart
    }

    return results[0].plot(), stats