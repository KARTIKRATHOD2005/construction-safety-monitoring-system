from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import cv2

from app.detector import detect_frame
from app.storage import save_record

app = FastAPI()

cap = cv2.VideoCapture(0)

latest_stats = {
    "person": 0,
    "helmet": False,
    "vest": False,
    "risk": 0,
    "heart": 0
}

@app.get("/")
def home():
    return {"message": "System Running"}

@app.get("/stats")
def stats():
    return latest_stats

@app.get("/video")
def video():

    def generate():
        global latest_stats

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame, stats = detect_frame(frame)
            latest_stats = stats

            save_record(stats)

            _, buffer = cv2.imencode('.jpg', frame)

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')

    return StreamingResponse(generate(),
        media_type='multipart/x-mixed-replace; boundary=frame')