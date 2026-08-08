from ultralytics import YOLO
import cv2
import time
from datetime import datetime

# -------------------------------
# LOAD MODEL
# -------------------------------
model = YOLO("runs/detect/train-5/weights/best.pt")

# -------------------------------
# CAMERA
# -------------------------------
cap = cv2.VideoCapture(0)
cap.set(3, 480)
cap.set(4, 360)

print("System Started... Press ESC to exit")

# -------------------------------
# VARIABLES
# -------------------------------
frame_count = 0
skip_frames = 2
last_frame = None

prev_positions = {}
person_id_counter = 0
tracked_objects = {}

# Dangerous objects (basic detection list)
dangerous_items = ["knife", "scissors", "fire", "hammer"]

# -------------------------------
# LOG FILE
# -------------------------------
log_file = "alerts.txt"

def log_alert(message):
    with open(log_file, "a") as f:
        f.write(f"{datetime.now()} - {message}\n")

# -------------------------------
# MAIN LOOP
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1
    frame = cv2.resize(frame, (480, 360))

    if frame_count % skip_frames == 0:

        results = model(frame, verbose=False)

        helmet = False
        vest = False
        person_count = 0
        fall_detected = False
        restricted = False
        danger_detected = False

        zone_y = 250

        for r in results:
            for i, box in enumerate(r.boxes):

                cls = int(box.cls[0])
                label = model.names[cls]

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # -------------------------------
                # PPE
                # -------------------------------
                if "person" in label:
                    person_count += 1

                    # Simple tracking (ID)
                    if i not in tracked_objects:
                        tracked_objects[i] = person_id_counter
                        person_id_counter += 1

                    cv2.putText(frame, f"ID:{tracked_objects[i]}", (x1, y1-10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 2)

                elif "helmet" in label:
                    helmet = True

                elif "vest" in label or "jacket" in label:
                    vest = True

                # -------------------------------
                # DANGEROUS OBJECT
                # -------------------------------
                if label in dangerous_items:
                    danger_detected = True

                # -------------------------------
                # RESTRICTED AREA
                # -------------------------------
                if y2 > zone_y:
                    restricted = True

                # -------------------------------
                # FALL DETECTION
                # -------------------------------
                if i in prev_positions:
                    if cy - prev_positions[i] > 40:
                        fall_detected = True

                prev_positions[i] = cy

        # -------------------------------
        # RISK CALCULATION
        # -------------------------------
        risk = 0

        if person_count > 0 and not helmet:
            risk += 4

        if person_count > 0 and not vest:
            risk += 3

        if restricted:
            risk += 4

        if fall_detected:
            risk += 5

        if danger_detected:
            risk += 4

        # -------------------------------
        # ALERT LEVEL
        # -------------------------------
        if risk >= 7:
            alert = "HIGH RISK"
            color = (0, 0, 255)
            log_alert("HIGH RISK DETECTED")
        elif risk >= 4:
            alert = "MEDIUM RISK"
            color = (0, 165, 255)
        else:
            alert = "SAFE"
            color = (0, 255, 0)

        # -------------------------------
        # DRAW OUTPUT
        # -------------------------------
        frame_out = results[0].plot()

        # Restricted area box
        cv2.rectangle(frame_out, (0, zone_y), (480, 360), (0,0,255), 2)
        cv2.putText(frame_out, "RESTRICTED AREA", (10, zone_y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)

        # Display info
        cv2.putText(frame_out, f"Persons: {person_count}", (10,30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(frame_out, f"Helmet: {helmet}", (10,60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(frame_out, f"Vest: {vest}", (10,90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(frame_out, f"Restricted: {restricted}", (10,120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(frame_out, f"Fall Risk: {fall_detected}", (10,150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(frame_out, f"Danger: {danger_detected}", (10,180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        cv2.putText(frame_out, f"Risk: {risk}", (10,210),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.putText(frame_out, alert, (10,240),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)

        last_frame = frame_out

    # -------------------------------
    # DISPLAY
    # -------------------------------
    if last_frame is not None:
        cv2.imshow("Smart Safety System", last_frame)
    else:
        cv2.imshow("Smart Safety System", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()