# ==========================================
# IMPORT REQUIRED LIBRARIES
# ==========================================

from flask import Flask, render_template, send_from_directory, Response, jsonify
import cv2
import os
import threading
import time

# ==========================================
# INITIALIZE FLASK APP
# ==========================================

app = Flask(__name__)

BASE_DIR = "alerts"

# ==========================================
# GLOBAL VARIABLES (LIVE DATA)
# ==========================================

accuracy = {
    "theft": 0,
    "fight": 0,
    "weapon": 0
}

TP = {"theft": 0, "fight": 0, "weapon": 0}
FP = {"theft": 0, "fight": 0, "weapon": 0}

camera = cv2.VideoCapture(0)

# ==========================================
# LIVE CAMERA STREAM GENERATOR
# ==========================================

def gen_frames():
    while True:
        success, frame = camera.read()
        if not success:
            break
        else:
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

# ==========================================
# LIVE ACCURACY API
# ==========================================

@app.route("/accuracy")
def accuracy_api():
    return jsonify({ #Converts Python dictionary into JSON
        "accuracy": accuracy,
        "TP": TP,
        "FP": FP
    })

# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def index():
    theft = os.listdir(os.path.join(BASE_DIR, "theft"))
    fight = os.listdir(os.path.join(BASE_DIR, "fight"))
    weapon = os.listdir(os.path.join(BASE_DIR, "weapon"))

    return render_template(
        "index.html",
        theft=theft,
        fight=fight,
        weapon=weapon
    )

# ==========================================
# LIVE CAMERA FEED ROUTE
# ==========================================

@app.route("/live")
def live():
    return Response(gen_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ==========================================
# VIDEO STREAM ROUTE
# ==========================================

@app.route("/video/<category>/<filename>")
def serve_video(category, filename):
    return send_from_directory(os.path.join(BASE_DIR, category), filename)

# ==========================================
# VIDEO DOWNLOAD ROUTE
# ==========================================

@app.route("/download/<category>/<filename>")
def download_video(category, filename):
    return send_from_directory(
        os.path.join(BASE_DIR, category),
        filename,
        as_attachment=True
    )

# ==========================================
# SIMULATED LIVE ACCURACY UPDATE
# (Replace with real detector values)
# ==========================================

def update_accuracy():
    while True:
        for k in accuracy:
            TP[k] += 1
            FP[k] += 0
            accuracy[k] = round((TP[k] / (TP[k] + FP[k])) * 100, 2)
        time.sleep(5)

threading.Thread(target=update_accuracy, daemon=True).start()

# ==========================================
# RUN SERVER (LOCALHOST)
# ==========================================

if __name__ == "__main__":
    app.run(debug=True)
