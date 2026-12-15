from flask import Flask, render_template, Response, jsonify, request, redirect, session, send_file

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

import cv2
import os
import requests
import time
import csv
import smtplib
import threading

from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from collections import deque
from email.mime.text import MIMEText

from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet


# =========================================================
# FLASK APP
# =========================================================

app = Flask(__name__)

app.secret_key = "construction_safety_secret_key"


# =========================================================
# ADMIN LOGIN
# =========================================================

ADMIN_USER = "admin"

ADMIN_PASS_HASH = generate_password_hash("1234")


# =========================================================
# ALERT CONFIG
# =========================================================
# Use environment variables for your credentials.
#
# Example .env:
#
# BOT_TOKEN=your_token
# CHAT_ID=your_chat_id
# EMAIL_SENDER=your_email
# EMAIL_PASSWORD=your_app_password
# EMAIL_RECEIVER=receiver_email
#
# Do NOT put passwords directly into GitHub.

BOT_TOKEN = os.getenv(
    "BOT_TOKEN",
    ""
)

CHAT_ID = os.getenv(
    "CHAT_ID",
    ""
)

EMAIL_SENDER = os.getenv(
    "EMAIL_SENDER",
    ""
)

EMAIL_PASSWORD = os.getenv(
    "EMAIL_PASSWORD",
    ""
)

EMAIL_RECEIVER = os.getenv(
    "EMAIL_RECEIVER",
    ""
)


# =========================================================
# TELEGRAM ALERT
# =========================================================

def send_alert(message):

    if not BOT_TOKEN or not CHAT_ID:
        return

    try:

        requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
            data={
                "chat_id": CHAT_ID,
                "text": message
            },
            timeout=5
        )

    except Exception as e:

        print(
            "Telegram error:",
            e
        )


# =========================================================
# EMAIL ALERT
# =========================================================

def send_email_alert(message):

    if (
        not EMAIL_SENDER
        or not EMAIL_PASSWORD
        or not EMAIL_RECEIVER
    ):

        return

    try:

        email = MIMEText(
            message
        )

        email["Subject"] = (
            "Construction Safety Alert"
        )

        email["From"] = (
            EMAIL_SENDER
        )

        email["To"] = (
            EMAIL_RECEIVER
        )


        server = smtplib.SMTP(
            "smtp.gmail.com",
            587
        )

        server.starttls()

        server.login(
            EMAIL_SENDER,
            EMAIL_PASSWORD
        )

        server.sendmail(
            EMAIL_SENDER,
            EMAIL_RECEIVER,
            email.as_string()
        )

        server.quit()


    except Exception as e:

        print(
            "Email error:",
            e
        )


# =========================================================
# LOAD YOLO MODELS
# =========================================================

print("")
print(
    "Loading YOLO models..."
)

person_model = YOLO(
    "yolov8n.pt"
)

ppe_model = YOLO(
    "runs/detect/train-5/weights/best.pt"
)

print(
    "YOLO models loaded."
)


# =========================================================
# DEEPSORT
# =========================================================

tracker = DeepSort(

    max_age=30,

    n_init=2,

    max_cosine_distance=0.3
)


# =========================================================
# CAMERA
# =========================================================

cap = cv2.VideoCapture(0)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)

cap.set(
    cv2.CAP_PROP_BUFFERSIZE,
    1


)


# =========================================================
# GLOBAL STATS
# =========================================================

stats = {

    "person": 0,

    "helmet": False,

    "vest": False,

    "risk": 0,

    "heart": 0,

    "confidence": 0,

    "workers": 0,

    "danger": False,

    "zone": False,

    # IoT
    "iot_heart": 0,

    "iot_average_bpm": 0,

    "iot_acceleration": 0,

    "iot_accel_x": 0,

    "iot_accel_y": 0,

    "iot_accel_z": 0,

    "iot_status": "NO DATA",

    "iot_connected": False

}


# =========================================================
# ESP32 IoT DATA
# =========================================================

iot_data = {

    "worker_id": "Worker_01",

    "heart_rate": 0,

    "average_bpm": 0,

    "acceleration": 0,

    "accel_x": 0,

    "accel_y": 0,

    "accel_z": 0,

    "status": "NO DATA",

    "last_update": 0
}


# =========================================================
# HISTORY
# =========================================================

risk_history = []

heart_history = []


# =========================================================
# TRACKING
# =========================================================

id_memory = {}

track_paths = {}

fall_state = {}


# =========================================================
# PERFORMANCE
# =========================================================

fps = 0

fps_last = 0

last_alert_time = 0

frame_count = 0


# =========================================================
# CACHED PERSON DETECTIONS
# =========================================================

cached_person_detections = []


# =========================================================
# CACHED PPE DETECTIONS
# =========================================================

cached_ppe_detections = []


# =========================================================
# LOG FILE
# =========================================================

LOG_FILE = "alerts.txt"

if not os.path.exists(LOG_FILE):

    open(
        LOG_FILE,
        "w"
    ).close()


# =========================================================
# LOG
# =========================================================

def log_alert(message):

    try:

        with open(
            LOG_FILE,
            "a"
        ) as file:

            file.write(
                f"{datetime.now()} - {message}\n"
            )

    except Exception as e:

        print(
            "Log error:",
            e
        )


# =========================================================
# CHECK PPE DETECTION
# =========================================================

def run_ppe_detection(frame):

    detections = []

    try:

        results = ppe_model(

            frame,

            verbose=False,

            conf=0.25,

            imgsz=416

        )


        for result in results:

            for box in result.boxes:

                class_id = int(
                    box.cls[0]
                )

                confidence = float(
                    box.conf[0]
                )

                label = str(
                    ppe_model.names[
                        class_id
                    ]
                ).lower()


                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )


                detections.append({

                    "label": label,

                    "confidence":
                        confidence,

                    "box": (
                        x1,
                        y1,
                        x2,
                        y2
                    )

                })


        return detections


    except Exception as e:

        print(
            "PPE detection error:",
            e
        )

        return []


# =========================================================
# CHECK WHETHER PPE BELONGS TO WORKER
# =========================================================

def get_worker_ppe(
    worker_box,
    ppe_detections
):

    left, top, right, bottom = (
        worker_box
    )


    worker_width = max(
        1,
        right - left
    )

    worker_height = max(
        1,
        bottom - top
    )


    helmet = False

    vest = False

    helmet_confidence = 0

    vest_confidence = 0


    for detection in ppe_detections:

        label = detection[
            "label"
        ]

        confidence = detection[
            "confidence"
        ]

        px1, py1, px2, py2 = (
            detection["box"]
        )


        # =================================================
        # PPE CENTER
        # =================================================

        ppe_center_x = (
            px1 + px2
        ) // 2

        ppe_center_y = (
            py1 + py2
        ) // 2


        # =================================================
        # CHECK CENTER INSIDE WORKER
        # =================================================

        inside_worker = (

            left
            <=
            ppe_center_x
            <=
            right

            and

            top
            <=
            ppe_center_y
            <=
            bottom

        )


        if not inside_worker:

            continue


        # =================================================
        # HELMET
        # =================================================

        is_helmet = (

            "helmet" in label

            or

            "hardhat" in label

            or

            "hard_hat" in label

        )


        if is_helmet:

            # Helmet should be in upper
            # half of worker.

            helmet_region = (

                top
                +
                int(
                    worker_height
                    *
                    0.55
                )

            )


            if (
                ppe_center_y
                <=
                helmet_region
            ):

                if (
                    confidence
                    >
                    helmet_confidence
                ):

                    helmet = True

                    helmet_confidence = (
                        confidence
                    )


        # =================================================
        # VEST
        # =================================================

        is_vest = (

            "vest" in label

            or

            "jacket" in label

        )


        if is_vest:

            vest_region = (

                top
                +
                int(
                    worker_height
                    *
                    0.25
                )

            )


            if (
                ppe_center_y
                >=
                vest_region
            ):

                if (
                    confidence
                    >
                    vest_confidence
                ):

                    vest = True

                    vest_confidence = (
                        confidence
                    )


    return (
        helmet,
        vest,
        helmet_confidence,
        vest_confidence
    )


# =========================================================
# VIDEO STREAM
# =========================================================

def generate_frames():

    global stats

    global last_alert_time

    global fps

    global fps_last

    global frame_count

    global cached_person_detections

    global cached_ppe_detections


    while True:

        # =================================================
        # CAMERA READ
        # =================================================

        ret, frame = cap.read()


        if not ret:

            time.sleep(
                0.01
            )

            continue


        frame_count += 1


        # =================================================
        # RESIZE
        # =================================================

        frame = cv2.resize(

            frame,

            (
                480,
                360
            )

        )


        # =================================================
        # PERSON YOLO
        # =================================================
        #
        # Run every 2nd frame.
        # DeepSORT handles tracking between detections.
        #

        if (
            frame_count % 2
            == 0
        ):

            cached_person_detections = []


            try:

                person_results = (
                    person_model(

                        frame,

                        verbose=False,

                        conf=0.35,

                        imgsz=416

                    )
                )


                for result in person_results:

                    for box in result.boxes:

                        class_id = int(
                            box.cls[0]
                        )

                        label = (
                            person_model
                            .names[
                                class_id
                            ]
                            .lower()
                        )


                        if label != "person":

                            continue


                        confidence = float(
                            box.conf[0]
                        )


                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0]
                        )


                        width = (
                            x2 - x1
                        )

                        height = (
                            y2 - y1
                        )


                        # Ignore tiny detections

                        if height < 50:

                            continue


                        cached_person_detections.append(

                            (

                                [
                                    x1,
                                    y1,
                                    width,
                                    height
                                ],

                                confidence,

                                "person"

                            )

                        )


            except Exception as e:

                print(
                    "Person detection error:",
                    e
                )


        # =================================================
        # PPE YOLO
        # =================================================
        #
        # Run every 2nd frame.
        #

        if (
            frame_count % 2
            == 0
        ):

            cached_ppe_detections = (
                run_ppe_detection(
                    frame
                )
            )


        # =================================================
        # DEEPSORT
        # =================================================

        tracks = tracker.update_tracks(

            cached_person_detections,

            frame=frame

        )


        person_count = 0

        fall_any = False

        any_helmet = False

        any_vest = False

        confidence_list = []


        # =================================================
        # WORKERS
        # =================================================

        for track in tracks:

            if not track.is_confirmed():

                continue


            track_id = track.track_id


            # =================================================
            # WORKER BOX
            # =================================================

            left, top, right, bottom = map(

                int,

                track.to_ltrb()

            )


            width = max(

                1,

                right - left

            )


            height = max(

                1,

                bottom - top

            )


            # =================================================
            # SMOOTH POSITION
            # =================================================

            if track_id in id_memory:

                old_left, old_top = (
                    id_memory[
                        track_id
                    ]
                )


                left = int(

                    0.75
                    *
                    old_left

                    +

                    0.25
                    *
                    left

                )


                top = int(

                    0.75
                    *
                    old_top

                    +

                    0.25
                    *
                    top

                )


            id_memory[
                track_id
            ] = (

                left,

                top

            )


            # =================================================
            # CENTER
            # =================================================

            center_x = (
                left
                +
                width // 2
            )

            center_y = (
                top
                +
                height // 2
            )


            # =================================================
            # TRACK PATH
            # =================================================

            if track_id not in track_paths:

                track_paths[
                    track_id
                ] = deque(
                    maxlen=15
                )


            track_paths[
                track_id
            ].append(

                (
                    center_x,
                    center_y
                )

            )


            path = track_paths[
                track_id
            ]


            for i in range(
                1,
                len(path)
            ):

                cv2.line(

                    frame,

                    path[i - 1],

                    path[i],

                    (255, 200, 0),

                    1

                )


            # =================================================
            # WORKER-SPECIFIC PPE
            # =================================================

            (
                worker_helmet,
                worker_vest,
                helmet_conf,
                vest_conf
            ) = get_worker_ppe(

                (
                    left,
                    top,
                    right,
                    bottom
                ),

                cached_ppe_detections

            )


            # =================================================
            # FRAME PPE STATUS
            # =================================================

            if worker_helmet:

                any_helmet = True


            if worker_vest:

                any_vest = True


            if helmet_conf > 0:

                confidence_list.append(
                    helmet_conf
                )


            if vest_conf > 0:

                confidence_list.append(
                    vest_conf
                )


            # =================================================
            # FALL DETECTION
            # =================================================

            if track_id not in fall_state:

                fall_state[
                    track_id
                ] = {

                    "y":
                        center_y,

                    "count":
                        0

                }


            previous_y = fall_state[
                track_id
            ]["y"]


            movement_y = (

                previous_y
                -
                center_y

            )


            fall_state[
                track_id
            ]["y"] = center_y


            aspect_ratio = (

                width
                /
                max(
                    height,
                    1
                )

            )


            if (

                aspect_ratio
                >
                1.35

                or

                movement_y
                >
                30

            ):

                fall_state[
                    track_id
                ]["count"] += 1


            else:

                fall_state[
                    track_id
                ]["count"] = max(

                    0,

                    fall_state[
                        track_id
                    ]["count"]
                    -
                    1

                )


            falling = (

                fall_state[
                    track_id
                ]["count"]
                >=
                4

            )


            if falling:

                fall_any = True


            person_count += 1


            # =================================================
            # BOX COLOR
            # =================================================
            #
            # GREEN = HELMET
            # RED   = NO HELMET
            #
            # Fall always overrides to RED.
            #

            if falling:

                box_color = (
                    0,
                    0,
                    255
                )

            elif worker_helmet:

                box_color = (
                    0,
                    255,
                    0
                )

            else:

                box_color = (
                    0,
                    0,
                    255
                )


            # =================================================
            # DRAW WORKER BOX
            # =================================================

            cv2.rectangle(

                frame,

                (
                    left,
                    top
                ),

                (
                    right,
                    bottom
                ),

                box_color,

                2

            )


            # =================================================
            # ID
            # =================================================

            cv2.putText(

                frame,

                f"ID {track_id}",

                (
                    left,
                    max(
                        20,
                        top - 10
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                box_color,

                2

            )


            # =================================================
            # HELMET TEXT
            # =================================================

            if worker_helmet:

                helmet_text = (
                    "HELMET: YES"
                )

            else:

                helmet_text = (
                    "HELMET: NO"
                )


            cv2.putText(

                frame,

                helmet_text,

                (
                    left,
                    min(
                        335,
                        bottom + 18
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.43,

                box_color,

                1

            )


            # =================================================
            # VEST TEXT
            # =================================================

            if worker_vest:

                vest_text = (
                    "VEST: YES"
                )

            else:

                vest_text = (
                    "VEST: NO"
                )


            cv2.putText(

                frame,

                vest_text,

                (
                    left,
                    min(
                        355,
                        bottom + 35
                    )
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.43,

                box_color,

                1

            )


            # =================================================
            # FALL WARNING
            # =================================================

            if falling:

                cv2.putText(

                    frame,

                    "FALL DETECTED",

                    (
                        left,
                        max(
                            20,
                            top - 30
                        )
                    ),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.5,

                    (
                        0,
                        0,
                        255
                    ),

                    2

                )


        # =================================================
        # ZONE
        # =================================================

        zone = False


        for detection in cached_person_detections:

            bbox = detection[0]

            y1 = bbox[1]


            if y1 < 100:

                zone = True

                break


        # =================================================
        # HEART RATE
        # =================================================

        heart = 0


        if (
            iot_data[
                "heart_rate"
            ]
            >
            0
        ):

            heart = (
                iot_data[
                    "heart_rate"
                ]
            )


        # =================================================
        # IOT CONNECTION
        # =================================================

        if (

            iot_data[
                "last_update"
            ]
            >
            0

            and

            (
                time.time()
                -
                iot_data[
                    "last_update"
                ]
            )
            <
            10

        ):

            iot_connected = True

        else:

            iot_connected = False


        stats[
            "iot_connected"
        ] = iot_connected


        # =================================================
        # RISK SCORE
        # =================================================

        risk = 0


        # No helmet
        if (

            person_count
            >
            0

            and

            not any_helmet

        ):

            risk += 3


        # No vest
        if (

            person_count
            >
            0

            and

            not any_vest

        ):

            risk += 3


        # High heart rate
        if heart > 100:

            risk += 2


        # Zone
        if zone:

            risk += 3


        # Camera fall
        if fall_any:

            risk += 5


        # IoT fall
        if (

            iot_data[
                "status"
            ]
            ==
            "POSSIBLE FALL"

        ):

            risk += 5


        risk = min(
            risk,
            10
        )


        # =================================================
        # ALERT
        # =================================================

        current_time = time.time()


        if (

            risk >= 7

            and

            current_time
            -
            last_alert_time
            >
            10

        ):

            alert_message = (

                "🚨 CONSTRUCTION SAFETY ALERT\n\n"

                f"Risk Score: {risk}/10\n"

                f"Workers: {person_count}\n"

                f"Helmet detected: "
                f"{'YES' if any_helmet else 'NO'}\n"

                f"Vest detected: "
                f"{'YES' if any_vest else 'NO'}\n"

                f"Heart Rate: "
                f"{heart:.1f} BPM\n"

                f"Fall detected: "
                f"{'YES' if fall_any else 'NO'}\n"

                f"IoT Status: "
                f"{iot_data['status']}"

            )


            log_alert(
                alert_message
            )


            threading.Thread(

                target=send_alert,

                args=(
                    alert_message,
                ),

                daemon=True

            ).start()


            threading.Thread(

                target=send_email_alert,

                args=(
                    alert_message,
                ),

                daemon=True

            ).start()


            last_alert_time = (
                current_time
            )


        # =================================================
        # HISTORY
        # =================================================

        risk_history.append(
            risk
        )

        heart_history.append(
            heart
        )


        if len(
            risk_history
        ) > 30:

            risk_history.pop(0)

            heart_history.pop(0)


        # =================================================
        # CONFIDENCE
        # =================================================

        if confidence_list:

            average_confidence = (

                sum(
                    confidence_list
                )
                /
                len(
                    confidence_list
                )

            )

        else:

            average_confidence = 0


        # =================================================
        # UPDATE STATS
        # =================================================

        stats.update({

            "person":
                person_count,

            "helmet":
                any_helmet,

            "vest":
                any_vest,

            "risk":
                risk,

            "heart":
                heart,

            "confidence":
                int(
                    average_confidence
                    *
                    100
                ),

            "workers":
                person_count,

            "danger":
                (
                    fall_any
                    or
                    iot_data[
                        "status"
                    ]
                    ==
                    "POSSIBLE FALL"
                ),

            "zone":
                zone,

            "iot_heart":
                iot_data[
                    "heart_rate"
                ],

            "iot_average_bpm":
                iot_data[
                    "average_bpm"
                ],

            "iot_acceleration":
                iot_data[
                    "acceleration"
                ],

            "iot_accel_x":
                iot_data[
                    "accel_x"
                ],

            "iot_accel_y":
                iot_data[
                    "accel_y"
                ],

            "iot_accel_z":
                iot_data[
                    "accel_z"
                ],

            "iot_status":
                iot_data[
                    "status"
                ]

        })


        # =================================================
        # FPS
        # =================================================

        current_time = time.time()


        if fps_last > 0:

            dt = (

                current_time
                -
                fps_last

            )


            if dt > 0:

                current_fps = (
                    1 / dt
                )


                if fps == 0:

                    fps = current_fps

                else:

                    fps = (

                        0.8 * fps

                        +

                        0.2 * current_fps

                    )


        fps_last = (
            current_time
        )


        # =================================================
        # DISPLAY FPS
        # =================================================

        cv2.putText(

            frame,

            f"FPS: {int(fps)}",

            (
                10,
                22
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.6,

            (
                0,
                255,
                0
            ),

            2

        )


        # =================================================
        # DISPLAY WORKERS
        # =================================================

        cv2.putText(

            frame,

            f"Workers: {person_count}",

            (
                10,
                48
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (
                255,
                255,
                255
            ),

            2

        )


        # =================================================
        # DISPLAY PPE
        # =================================================

        if (

            person_count > 0

            and

            any_helmet

        ):

            ppe_text = (
                "HELMET DETECTED"
            )

        elif person_count > 0:

            ppe_text = (
                "NO HELMET"
            )

        else:

            ppe_text = (
                "NO WORKER"
            )


        cv2.putText(

            frame,

            ppe_text,

            (
                10,
                73
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.55,

            (

                0,
                255,
                0

            )
            if any_helmet

            else (

                0,
                0,
                255

            ),

            2

        )


        # =================================================
        # IOT DISPLAY
        # =================================================

        if iot_connected:

            cv2.putText(

                frame,

                f"IoT BPM: {heart:.1f}",

                (
                    10,
                    98
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                (
                    255,
                    255,
                    255
                ),

                2

            )

        else:

            cv2.putText(

                frame,

                "IoT: DISCONNECTED",

                (
                    10,
                    98
                ),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                (
                    0,
                    0,
                    255
                ),

                2

            )


        # =================================================
        # JPEG ENCODE
        # =================================================

        success, buffer = cv2.imencode(

            ".jpg",

            frame,

            [

                cv2.IMWRITE_JPEG_QUALITY,

                70

            ]

        )


        if not success:

            continue


        frame_bytes = (
            buffer.tobytes()
        )


        # =================================================
        # STREAM FRAME
        # =================================================

        yield (

            b"--frame\r\n"

            b"Content-Type: image/jpeg\r\n\r\n"

            +

            frame_bytes

            +

            b"\r\n"

        )


        time.sleep(
            0.005
        )


# =========================================================
# HOME
# =========================================================

@app.route("/")
def home():

    return render_template(
        "index.html"
    )


# =========================================================
# ANALYTICS
# =========================================================

@app.route("/analytics")
def analytics():

    if "user" not in session:

        return redirect(
            "/login"
        )


    return render_template(
        "analytics.html"
    )


# =========================================================
# LOGS
# =========================================================

@app.route("/logs")
def logs():

    if "user" not in session:

        return redirect(
            "/login"
        )


    try:

        with open(
            LOG_FILE
        ) as file:

            lines = file.readlines()

    except:

        lines = []


    return render_template(

        "logs.html",

        lines=lines[::-1]

    )


# =========================================================
# GRAPH
# =========================================================

@app.route("/graph")
def graph():

    def smooth(data):

        result = []


        for i in range(
            len(data)
        ):

            values = data[
                max(
                    0,
                    i - 2
                ):
                i + 1
            ]


            if values:

                result.append(

                    sum(values)
                    /
                    len(values)

                )


        return result


    return jsonify({

        "risk":
            smooth(
                risk_history
            ),

        "heart":
            smooth(
                heart_history
            )

    })


# =========================================================
# DOWNLOAD REPORT
# =========================================================

@app.route("/download_report")
def download_report():

    return send_file(

        LOG_FILE,

        as_attachment=True

    )


# =========================================================
# EXPORT CSV
# =========================================================

@app.route("/export_csv")
def export_csv():

    try:

        with open(
            LOG_FILE
        ) as file:

            lines = file.readlines()

    except:

        lines = []


    with open(

        "logs.csv",

        "w",

        newline=""

    ) as file:

        writer = csv.writer(
            file
        )


        writer.writerow(
            [
                "Time",
                "Message"
            ]
        )


        for line in lines:

            parts = line.split(
                " - ",
                1
            )


            if len(parts) == 2:

                writer.writerow(
                    parts
                )


    return send_file(

        "logs.csv",

        as_attachment=True

    )


# =========================================================
# PDF REPORT
# =========================================================

@app.route("/download_pdf")
def download_pdf():

    pdf = "report.pdf"


    document = SimpleDocTemplate(
        pdf
    )


    styles = (
        getSampleStyleSheet()
    )


    content = []


    try:

        with open(
            LOG_FILE
        ) as file:

            lines = file.readlines()

    except:

        lines = []


    for line in lines:

        content.append(

            Paragraph(

                line,

                styles[
                    "Normal"
                ]

            )

        )


    document.build(
        content
    )


    return send_file(

        pdf,

        as_attachment=True

    )


# =========================================================
# LOGIN
# =========================================================

@app.route(
    "/login",
    methods=[
        "GET",
        "POST"
    ]
)

def login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        )

        password = request.form.get(
            "password",
            ""
        )


        if (

            username
            ==
            ADMIN_USER

            and

            check_password_hash(

                ADMIN_PASS_HASH,

                password

            )

        ):

            session[
                "user"
            ] = ADMIN_USER


            return redirect(
                "/"
            )


    return render_template(
        "login.html"
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.pop(
        "user",
        None
    )


    return redirect(
        "/login"
    )


# =========================================================
# VIDEO
# =========================================================

@app.route("/video")
def video():

    return Response(

        generate_frames(),

        mimetype=
        "multipart/x-mixed-replace; boundary=frame"

    )


# =========================================================
# STATS
# =========================================================

@app.route("/stats")
def stats_api():

    return jsonify(
        stats
    )


# =========================================================
# ESP32 IOT API
# =========================================================

@app.route(
    "/iot_data",
    methods=["POST"]
)

def iot_data_api():

    global iot_data


    try:

        data = request.get_json(
            force=True
        )


        if not data:

            return jsonify({

                "success":
                    False,

                "error":
                    "No JSON data received"

            }), 400


        # =================================================
        # RECEIVE ESP32 DATA
        # =================================================

        iot_data[
            "worker_id"
        ] = str(

            data.get(

                "worker_id",

                "Worker_01"

            )

        )


        iot_data[
            "heart_rate"
        ] = float(

            data.get(

                "heart_rate",

                0

            )

        )


        iot_data[
            "average_bpm"
        ] = float(

            data.get(

                "average_bpm",

                0

            )

        )


        iot_data[
            "acceleration"
        ] = float(

            data.get(

                "acceleration",

                0

            )

        )


        iot_data[
            "accel_x"
        ] = float(

            data.get(

                "accel_x",

                0

            )

        )


        iot_data[
            "accel_y"
        ] = float(

            data.get(

                "accel_y",

                0

            )

        )


        iot_data[
            "accel_z"
        ] = float(

            data.get(

                "accel_z",

                0

            )

        )


        iot_data[
            "status"
        ] = str(

            data.get(

                "status",

                "NORMAL"

            )

        )


        iot_data[
            "last_update"
        ] = time.time()


        # =================================================
        # UPDATE DASHBOARD STATS
        # =================================================

        stats[
            "iot_heart"
        ] = iot_data[
            "heart_rate"
        ]


        stats[
            "iot_average_bpm"
        ] = iot_data[
            "average_bpm"
        ]


        stats[
            "iot_acceleration"
        ] = iot_data[
            "acceleration"
        ]


        stats[
            "iot_accel_x"
        ] = iot_data[
            "accel_x"
        ]


        stats[
            "iot_accel_y"
        ] = iot_data[
            "accel_y"
        ]


        stats[
            "iot_accel_z"
        ] = iot_data[
            "accel_z"
        ]


        stats[
            "iot_status"
        ] = iot_data[
            "status"
        ]


        stats[
            "iot_connected"
        ] = True


        if (
            iot_data[
                "heart_rate"
            ]
            >
            0
        ):

            stats[
                "heart"
            ] = iot_data[
                "heart_rate"
            ]


        if (

            iot_data[
                "status"
            ]

            ==

            "POSSIBLE FALL"

        ):

            stats[
                "danger"
            ] = True


        # =================================================
        # TERMINAL OUTPUT
        # =================================================

        print("")
        print(
            "========== IoT DATA =========="
        )

        print(
            "Worker:",
            iot_data[
                "worker_id"
            ]
        )

        print(
            "Heart Rate:",
            iot_data[
                "heart_rate"
            ]
        )

        print(
            "Average BPM:",
            iot_data[
                "average_bpm"
            ]
        )

        print(
            "Acceleration:",
            iot_data[
                "acceleration"
            ]
        )

        print(
            "Status:",
            iot_data[
                "status"
            ]
        )

        print(
            "=============================="
        )

        print("")


        return jsonify({

            "success":
                True,

            "message":
                "IoT data received"

        })


    except Exception as e:

        print(
            "IoT data error:",
            e
        )


        return jsonify({

            "success":
                False,

            "error":
                str(e)

        }), 400


# =========================================================
# SWITCH CAMERA
# =========================================================

@app.route(
    "/switch_camera"
)

def switch_camera():

    global cap


    cap.release()


    cap = cv2.VideoCapture(
        1
    )


    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        640
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        480
    )

    cap.set(
        cv2.CAP_PROP_BUFFERSIZE,
        1
    )


    return "switched"


# =========================================================
# RUN
# =========================================================

if __name__ == "__main__":

    print("")
    print(
        "=============================================="
    )

    print(
        " CONSTRUCTION WORKER SAFETY MONITORING SYSTEM"
    )

    print(
        "=============================================="
    )

    print(
        "Dashboard:"
    )

    print(
        "http://127.0.0.1:5000"
    )

    print("")
    print(
        "Network:"
    )

    print(
        "http://10.63.157.105:5000"
    )

    print("")
    print(
        "IoT endpoint:"
    )

    print(
        "http://10.63.157.105:5000/iot_data"
    )

    print(
        "=============================================="
    )

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=False,

        threaded=True

    )