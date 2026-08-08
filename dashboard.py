from flask import (
    Flask,
    render_template,
    Response,
    jsonify,
    request,
    redirect,
    session,
    send_file
)

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

import cv2
import random
import os
import requests
import time
import csv
import smtplib

from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
from collections import deque
from email.mime.text import MIMEText

# Optional PDF support
try:
    from reportlab.platypus import SimpleDocTemplate, Paragraph
    from reportlab.lib.styles import getSampleStyleSheet
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    print("python-dotenv not installed. Run: pip install python-dotenv")


# =========================================================
# APP CONFIG
# =========================================================

app = Flask(__name__)

app.secret_key = os.getenv(
    "FLASK_SECRET_KEY",
    "change-this-secret-key"
)

ADMIN_USER = os.getenv("ADMIN_USER", "admin")

ADMIN_PASSWORD = os.getenv(
    "ADMIN_PASSWORD",
    "change-this-admin-password"
)

ADMIN_PASS_HASH = generate_password_hash(ADMIN_PASSWORD)


# =========================================================
# TELEGRAM / EMAIL CONFIG
# =========================================================

BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

EMAIL_SENDER = os.getenv("EMAIL_SENDER", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_RECEIVER = os.getenv("EMAIL_RECEIVER", "")


# =========================================================
# ALERT FUNCTIONS
# =========================================================

def send_alert(msg):
    """
    Send Telegram alert.
    """

    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials not configured.")
        return

    try:
        url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

        response = requests.post(
            url,
            data={
                "chat_id": CHAT_ID,
                "text": msg
            },
            timeout=10
        )

        if response.status_code != 200:
            print("Telegram error:", response.text)

    except Exception as e:
        print("Telegram error:", e)


def send_email_alert(msg):
    """
    Send email alert.
    """

    if not EMAIL_SENDER or not EMAIL_PASSWORD or not EMAIL_RECEIVER:
        print("Email credentials not configured.")
        return

    try:
        message = MIMEText(msg)

        message["Subject"] = "🚨 Construction Safety Alert"
        message["From"] = EMAIL_SENDER
        message["To"] = EMAIL_RECEIVER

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
            message.as_string()
        )

        server.quit()

    except Exception as e:
        print("Email error:", e)


# =========================================================
# MODELS
# =========================================================

print("Loading YOLO models...")

person_model = YOLO("yolov8n.pt")

ppe_model = YOLO(
    "runs/detect/train-5/weights/best.pt"
)

tracker = DeepSort(
    max_age=50,
    n_init=3,
    max_cosine_distance=0.3
)

print("Models loaded successfully.")


# =========================================================
# CAMERA
# =========================================================

camera_index = 0

cap = cv2.VideoCapture(camera_index)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


# =========================================================
# GLOBAL VARIABLES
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
    "zone": False
}

risk_history = []
heart_history = []

id_memory = {}

track_paths = {}

fall_state = {}

fps = 0

fps_last = 0

last_alert_time = 0

frame_count = 0

LOG_FILE = "alerts.txt"


# =========================================================
# LOG FILE
# =========================================================

if not os.path.exists(LOG_FILE):

    with open(LOG_FILE, "w") as f:
        pass


def log_alert(msg):

    try:

        with open(
            LOG_FILE,
            "a",
            encoding="utf-8"
        ) as f:

            f.write(
                f"{datetime.now()} - {msg}\n"
            )

    except Exception as e:

        print("Log error:", e)


# =========================================================
# VIDEO GENERATION
# =========================================================

def generate_frames():

    global stats
    global last_alert_time
    global fps
    global fps_last
    global frame_count

    while True:

        start_time = time.time()

        ret, frame = cap.read()

        if not ret:

            print("Camera frame could not be read.")

            time.sleep(0.2)

            continue


        frame_count += 1


        # -----------------------------------------
        # Resize for faster processing
        # -----------------------------------------

        frame = cv2.resize(
            frame,
            (640, 480)
        )


        # -----------------------------------------
        # PERSON DETECTION
        # -----------------------------------------

        person_results = person_model(
            frame,
            verbose=False
        )


        # -----------------------------------------
        # PPE DETECTION
        # Every 4th frame to reduce lag
        # -----------------------------------------

        if frame_count % 4 == 0:

            ppe_results = ppe_model(
                frame,
                verbose=False
            )

        else:

            ppe_results = []


        detections = []

        helmet = False

        vest = False

        zone = False

        confidence_values = []


        # =====================================================
        # PERSON DETECTION
        # =====================================================

        for result in person_results:

            for box in result.boxes:

                try:

                    class_id = int(
                        box.cls[0]
                    )

                    label = person_model.names[
                        class_id
                    ]

                    confidence = float(
                        box.conf[0]
                    )

                    confidence_values.append(
                        confidence
                    )

                    if label != "person":

                        continue


                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0]
                    )


                    width = x2 - x1

                    height = y2 - y1


                    # Ignore extremely small detections

                    if height < 70:

                        continue


                    detections.append(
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


                    # Danger zone near top

                    if y1 < 120:

                        zone = True


                except Exception:

                    continue


        # =====================================================
        # PPE DETECTION
        # =====================================================

        for result in ppe_results:

            for box in result.boxes:

                try:

                    class_id = int(
                        box.cls[0]
                    )

                    label = str(
                        ppe_model.names[class_id]
                    ).lower()


                    confidence = float(
                        box.conf[0]
                    )


                    # Ignore weak detections

                    if confidence < 0.40:

                        continue


                    if "helmet" in label:

                        helmet = True


                    elif (
                        "vest" in label
                        or "jacket" in label
                    ):

                        vest = True


                except Exception:

                    continue


        # =====================================================
        # DEEPSORT TRACKING
        # =====================================================

        tracks = tracker.update_tracks(
            detections,
            frame=frame
        )


        person = 0

        fall_any = False


        for track in tracks:

            if not track.is_confirmed():

                continue


            track_id = track.track_id


            try:

                left, top, right, bottom = map(
                    int,
                    track.to_ltrb()
                )

            except Exception:

                continue


            width = right - left

            height = bottom - top


            if width <= 0 or height <= 0:

                continue


            # =================================================
            # STABILIZE TRACK BOX
            # =================================================

            if track_id in id_memory:

                old_left, old_top = id_memory[
                    track_id
                ]

                left = int(
                    0.75 * old_left
                    + 0.25 * left
                )

                top = int(
                    0.75 * old_top
                    + 0.25 * top
                )


            id_memory[track_id] = (
                left,
                top
            )


            # =================================================
            # CENTER POINT
            # =================================================

            center_x = left + width // 2

            center_y = top + height // 2


            # =================================================
            # WORKER PATH
            # =================================================

            if track_id not in track_paths:

                track_paths[track_id] = deque(
                    maxlen=25
                )


            track_paths[
                track_id
            ].append(
                (
                    center_x,
                    center_y
                )
            )


            # =================================================
            # FALL DETECTION
            # =================================================

            if track_id not in fall_state:

                fall_state[track_id] = {
                    "y": center_y,
                    "count": 0
                }


            previous_y = fall_state[
                track_id
            ]["y"]


            movement_y = previous_y - center_y


            fall_state[
                track_id
            ]["y"] = center_y


            aspect_ratio = (
                width / max(height, 1)
            )


            if (
                aspect_ratio > 1.20
                or movement_y > 25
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
                    ]["count"] - 1
                )


            falling = (
                fall_state[
                    track_id
                ]["count"] >= 3
            )


            if falling:

                fall_any = True


            person += 1


            # =================================================
            # BOX COLOR
            # =================================================

            if falling:

                box_color = (
                    0,
                    0,
                    255
                )

            elif not helmet or not vest:

                box_color = (
                    0,
                    165,
                    255
                )

            else:

                box_color = (
                    0,
                    255,
                    0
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
            # WORKER ID
            # =================================================

            cv2.putText(
                frame,
                f"ID {track_id}",
                (
                    left,
                    max(20, top - 10)
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                box_color,
                2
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
                        min(
                            frame.shape[0] - 10,
                            bottom + 20
                        )
                    ),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (
                        0,
                        0,
                        255
                    ),
                    2
                )


        # =====================================================
        # HEART RATE
        # =====================================================

        heart = random.randint(
            70,
            110
        )


        # =====================================================
        # RISK CALCULATION
        # =====================================================

        risk = 0


        if person > 0 and not helmet:

            risk += 3


        if person > 0 and not vest:

            risk += 3


        if heart > 100:

            risk += 2


        if zone:

            risk += 3


        if fall_any:

            risk += 5


        # Limit risk

        risk = min(
            risk,
            10
        )


        # =====================================================
        # ALERT
        # =====================================================

        current_time = time.time()


        if (
            risk >= 7
            and current_time - last_alert_time >= 10
        ):

            alert_message = (
                f"🚨 HIGH RISK DETECTED\n"
                f"Risk Level: {risk}/10\n"
                f"Workers: {person}\n"
                f"Helmet: {'YES' if helmet else 'NO'}\n"
                f"Vest: {'YES' if vest else 'NO'}\n"
                f"Heart Rate: {heart} BPM\n"
                f"Fall Detected: "
                f"{'YES' if fall_any else 'NO'}"
            )


            log_alert(
                alert_message.replace(
                    "\n",
                    " | "
                )
            )


            send_alert(
                alert_message
            )


            send_email_alert(
                alert_message
            )


            last_alert_time = current_time


        # =====================================================
        # HISTORY
        # =====================================================

        risk_history.append(
            risk
        )

        heart_history.append(
            heart
        )


        if len(risk_history) > 30:

            risk_history.pop(0)


        if len(heart_history) > 30:

            heart_history.pop(0)


        # =====================================================
        # CONFIDENCE
        # =====================================================

        if confidence_values:

            average_confidence = int(
                (
                    sum(confidence_values)
                    / len(confidence_values)
                ) * 100
            )

        else:

            average_confidence = 0


        # =====================================================
        # UPDATE STATS
        # =====================================================

        stats.update({

            "person": person,

            "helmet": helmet,

            "vest": vest,

            "risk": risk,

            "heart": heart,

            "confidence": average_confidence,

            "workers": person,

            "danger": fall_any,

            "zone": zone

        })


        # =====================================================
        # FPS
        # =====================================================

        now = time.time()


        if fps_last:

            delta = now - fps_last

            if delta > 0:

                current_fps = 1 / delta


                if fps == 0:

                    fps = current_fps

                else:

                    fps = (
                        0.8 * fps
                        + 0.2 * current_fps
                    )


        fps_last = now


        cv2.putText(
            frame,
            f"FPS: {int(fps)}",
            (
                10,
                25
            ),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (
                0,
                255,
                0
            ),
            2
        )


        # =====================================================
        # ENCODE FRAME
        # =====================================================

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [
                cv2.IMWRITE_JPEG_QUALITY,
                80
            ]
        )


        if not success:

            continue


        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )


        # Small delay

        processing_time = (
            time.time() - start_time
        )

        if processing_time < 0.01:

            time.sleep(0.01)


# =========================================================
# LOGIN CHECK
# =========================================================

def admin_required():

    return "user" in session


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

    if not admin_required():

        return redirect("/login")


    return render_template(
        "analytics.html"
    )


# =========================================================
# LOGS
# =========================================================

@app.route("/logs")
def logs():

    if not admin_required():

        return redirect("/login")


    lines = []


    if os.path.exists(LOG_FILE):

        with open(
            LOG_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            lines = f.readlines()


    return render_template(
        "logs.html",
        lines=lines[::-1]
    )


# =========================================================
# GRAPH
# =========================================================

@app.route("/graph")
def graph():

    if not admin_required():

        return jsonify({
            "error": "Unauthorized"
        }), 401


    def smooth(data):

        if not data:

            return []


        result = []


        for i in range(
            len(data)
        ):

            start = max(
                0,
                i - 2
            )

            window = data[
                start:i + 1
            ]


            result.append(
                round(
                    sum(window)
                    / len(window),
                    2
                )
            )


        return result


    return jsonify({

        "risk": smooth(
            risk_history
        ),

        "heart": smooth(
            heart_history
        )

    })


# =========================================================
# STATS API
# =========================================================

@app.route("/stats")
def stats_api():

    return jsonify(
        stats
    )


# =========================================================
# VIDEO
# =========================================================

@app.route("/video")
def video():

    return Response(
        generate_frames(),
        mimetype=(
            "multipart/x-mixed-replace; "
            "boundary=frame"
        )
    )


# =========================================================
# DOWNLOAD LOG REPORT
# =========================================================

@app.route("/download_report")
def download_report():

    if not admin_required():

        return redirect("/login")


    if not os.path.exists(LOG_FILE):

        open(
            LOG_FILE,
            "w"
        ).close()


    return send_file(
        LOG_FILE,
        as_attachment=True,
        download_name="safety_logs.txt"
    )


# =========================================================
# EXPORT CSV
# =========================================================

@app.route("/export_csv")
def export_csv():

    if not admin_required():

        return redirect("/login")


    csv_file = "logs.csv"


    with open(
        LOG_FILE,
        "r",
        encoding="utf-8"
    ) as f:

        lines = f.readlines()


    with open(
        csv_file,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(
            file
        )


        writer.writerow([
            "Time",
            "Message"
        ])


        for line in lines:

            parts = line.split(
                " - ",
                1
            )


            if len(parts) == 2:

                writer.writerow([
                    parts[0],
                    parts[1].strip()
                ])


    return send_file(
        csv_file,
        as_attachment=True,
        download_name="safety_logs.csv"
    )


# =========================================================
# PDF REPORT
# =========================================================

@app.route("/download_pdf")
def download_pdf():

    if not admin_required():

        return redirect("/login")


    if not REPORTLAB_AVAILABLE:

        return (
            "ReportLab is not installed. "
            "Run: pip install reportlab",
            500
        )


    pdf_file = "report.pdf"


    doc = SimpleDocTemplate(
        pdf_file
    )


    styles = getSampleStyleSheet()


    content = []


    content.append(
        Paragraph(
            "Construction Safety Monitoring Report",
            styles["Title"]
        )
    )


    content.append(
        Paragraph(
            f"Generated: {datetime.now()}",
            styles["Normal"]
        )
    )


    content.append(
        Paragraph(
            "<br/>",
            styles["Normal"]
        )
    )


    if os.path.exists(LOG_FILE):

        with open(
            LOG_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            for line in f:

                safe_line = (
                    line
                    .replace(
                        "&",
                        "&amp;"
                    )
                    .replace(
                        "<",
                        "&lt;"
                    )
                    .replace(
                        ">",
                        "&gt;"
                    )
                )


                content.append(
                    Paragraph(
                        safe_line,
                        styles["Normal"]
                    )
                )


    else:

        content.append(
            Paragraph(
                "No safety logs available.",
                styles["Normal"]
            )
        )


    doc.build(
        content
    )


    return send_file(
        pdf_file,
        as_attachment=True,
        download_name="construction_safety_report.pdf"
    )


# =========================================================
# LOGIN
# =========================================================

@app.route(
    "/login",
    methods=["GET", "POST"]
)
def login():

    if request.method == "POST":

        username = request.form.get(
            "username",
            ""
        ).strip()


        password = request.form.get(
            "password",
            ""
        )


        if (
            username == ADMIN_USER
            and check_password_hash(
                ADMIN_PASS_HASH,
                password
            )
        ):

            session["user"] = ADMIN_USER

            return redirect("/")


        return render_template(
            "login.html",
            error="Invalid credentials"
        )


    return render_template(
        "login.html"
    )


# =========================================================
# LOGOUT
# =========================================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(
        "/login"
    )


# =========================================================
# CLEAR LOGS
# =========================================================

@app.route("/clear_logs")
def clear_logs():

    if not admin_required():

        return redirect("/login")


    with open(
        LOG_FILE,
        "w",
        encoding="utf-8"
    ) as f:

        pass


    return redirect(
        "/logs"
    )


# =========================================================
# SWITCH CAMERA
# =========================================================

@app.route("/switch_camera")
def switch_camera():

    global cap
    global camera_index


    if not admin_required():

        return jsonify({
            "error": "Unauthorized"
        }), 401


    # Switch between camera 0 and camera 1

    new_camera = (
        1
        if camera_index == 0
        else 0
    )


    cap.release()


    new_cap = cv2.VideoCapture(
        new_camera
    )


    if not new_cap.isOpened():

        print(
            f"Camera {new_camera} "
            "could not be opened."
        )


        # Reopen old camera

        cap = cv2.VideoCapture(
            camera_index
        )


        return jsonify({
            "success": False,
            "message": (
                f"Camera {new_camera} "
                "not available"
            )
        })


    camera_index = new_camera

    cap = new_cap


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


    return jsonify({
        "success": True,
        "camera": camera_index
    })


# =========================================================
# RUN SERVER
# =========================================================

if __name__ == "__main__":

    print("")
    print(
        "======================================"
    )
    print(
        " Construction Safety Monitoring System"
    )
    print(
        "======================================"
    )
    print("")
    print(
        "Dashboard:"
    )
    print(
        "http://127.0.0.1:5000"
    )
    print("")
    print(
        "Admin Login:"
    )
    print(
        f"Username: {ADMIN_USER}"
    )
    print(
        "Password: value from .env"
    )
    print("")


    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False,
        threaded=True
    )