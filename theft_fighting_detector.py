#!/usr/bin/env python3
"""
AI Suspicious Activity Detection using YOLOv8
- Detects theft, fights, and weapons (knife/gun)
- Sends Telegram message + video clip
- Saves clip locally for record
- Includes comprehensive graph analysis
"""

import os
import cv2
import time
import math
import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from collections import deque, defaultdict
from datetime import datetime
from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.export(
    format="onnx",
    opset=12,
    simplify=True
)
# ---------------- Telegram Config ----------------
BOT_TOKEN = "8077056047:AAFcCCUppVlX9v4ICOSAEUzphyrmIEEZHu0"
CHAT_ID = "1896983631"

def send_telegram_message(text):
    """Send a simple text alert to Telegram."""
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": text}
    try:
        requests.post(url, json=payload, timeout=5)
        print(f"📩 Telegram message sent: {text}")
    except Exception as e:
        print(f"⚠️ Failed to send message: {e}")

def send_telegram_video(video_path, caption="Suspicious activity detected!"):
    """Send video file to Telegram chat."""
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendVideo"
    try:
        with open(video_path, "rb") as video:
            files = {"video": video}
            data = {"chat_id": CHAT_ID, "caption": caption}
            response = requests.post(url, data=data, files=files, timeout=60)
            if response.status_code == 200:
                print(f"🎥 Sent clip to Telegram: {video_path}")
            else:
                print(f"⚠️ Failed to send video: {response.text}")
    except Exception as e:
        print(f"⚠️ Telegram video send failed: {e}")

# ---------------- Folders ----------------
OUTPUT_DIR = "alerts"
THEFT_DIR = os.path.join(OUTPUT_DIR, "theft")
FIGHT_DIR = os.path.join(OUTPUT_DIR, "fight")
WEAPON_DIR = os.path.join(OUTPUT_DIR, "weapon")  # new
os.makedirs(THEFT_DIR, exist_ok=True)
os.makedirs(FIGHT_DIR, exist_ok=True)
os.makedirs(WEAPON_DIR, exist_ok=True)

# ---------------- Detection Parameters ----------------
WATCHED_OBJECTS = {"backpack", "handbag", "suitcase", "laptop", "cell phone","knife"}
WEAPON_OBJECTS = {"knife", "gun", "pistol", "rifle"}  # weapon labels to check (depends on model)
FRAME_HISTORY = 24
IOU_THRESHOLD = 0.3
DIST_THRESHOLD = 100
SPEED_THRESHOLD = 8.0
SAVE_POST_SECONDS = 5

# ---------------- Utilities ----------------
def iou(boxA, boxB):
    xA, yA = max(boxA[0], boxB[0]), max(boxA[1], boxB[1])
    xB, yB = min(boxA[2], boxB[2]), min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    areaA = max(0, (boxA[2] - boxA[0])) * max(0, (boxA[3] - boxA[1]))
    areaB = max(0, (boxB[2] - boxB[0])) * max(0, (boxB[3] - boxB[1]))
    return inter / float(areaA + areaB - inter + 1e-5)

def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

# ---------------- Analysis Classes ----------------
class ActivityAnalyzer:
    def __init__(self):
        self.detection_log = []
        self.performance_data = []

    def log_detection(self, frame_id, event_type, confidence, bbox_count, reasons):
        self.detection_log.append({
            'frame_id': frame_id,
            'timestamp': datetime.now(),
            'event_type': event_type,
            'confidence': confidence,
            'persons_detected': bbox_count,
            'reasons': ";".join(reasons) if isinstance(reasons, (list, tuple)) else str(reasons)
        })
        print(f"📊 Logged detection: {event_type} at frame {frame_id}")

    def log_performance(self, frame_id, processing_time, persons_count, objects_count):
        self.performance_data.append({
            'frame_id': frame_id,
            'processing_time': processing_time,
            'persons_detected': persons_count,
            'objects_detected': objects_count,
            'timestamp': datetime.now()
        })

# ---------------- Tracker ----------------
class Tracker:
    def __init__(self):
        self.objects = {}
        self.history = defaultdict(lambda: deque(maxlen=FRAME_HISTORY))
        self.next_id = 0

    def update(self, boxes):
        updated = {}
        for box in boxes:
            c = center(box)
            min_dist, matched_id = float("inf"), None
            for oid, prev in self.objects.items():
                d = distance(center(prev), c)
                if d < min_dist and d < 80:
                    min_dist, matched_id = d, oid
            if matched_id is None:
                matched_id = self.next_id
                self.next_id += 1
            updated[matched_id] = box
            self.history[matched_id].append(c)
        self.objects = updated
        return updated

    def speed(self, oid):
        pts = list(self.history[oid])
        if len(pts) < 2:
            return 0.0
        total = sum(distance(a, b) for a, b in zip(pts[:-1], pts[1:]))
        return total / len(pts)

# ---------------- Analysis Functions ----------------
def generate_analysis_report(analyzer, processing_times, fight_count, theft_count, weapon_count):
    print("\n📊 Generating Analysis Report...")
    analysis_dir = os.path.join(OUTPUT_DIR, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    detection_df = pd.DataFrame(analyzer.detection_log)
    performance_df = pd.DataFrame(analyzer.performance_data)

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Suspicious Activity Detection Analysis Report', fontsize=16, fontweight='bold')

    # 1. Detection Timeline
    if not detection_df.empty:
        detection_df['time_elapsed'] = (detection_df['timestamp'] - detection_df['timestamp'].min()).dt.total_seconds()
        for event_type in detection_df['event_type'].unique():
            event_data = detection_df[detection_df['event_type'] == event_type]
            axes[0,0].scatter(event_data['time_elapsed'], [1] * len(event_data),
                            label=event_type, s=100, alpha=0.7)
        axes[0,0].set_title('Suspicious Activity Timeline')
        axes[0,0].set_xlabel('Time (seconds)')
        axes[0,0].set_ylabel('Events')
        axes[0,0].legend()
        axes[0,0].grid(True, alpha=0.3)
    else:
        axes[0,0].text(0.5, 0.5, 'No suspicious activities detected', ha='center', va='center', transform=axes[0,0].transAxes)
        axes[0,0].set_title('Suspicious Activity Timeline')

    # 2. Processing Time Over Frames
    if not performance_df.empty:
        axes[0,1].plot(performance_df['frame_id'], performance_df['processing_time'], alpha=0.7, linewidth=1)
        axes[0,1].axhline(y=np.mean(performance_df['processing_time']), color='red', linestyle='--',
                          label=f'Mean: {np.mean(performance_df["processing_time"]):.3f}s')
        axes[0,1].set_title('Frame Processing Time')
        axes[0,1].set_xlabel('Frame Number')
        axes[0,1].set_ylabel('Processing Time (seconds)')
        axes[0,1].legend()
        axes[0,1].grid(True, alpha=0.3)

    # 3. Objects Detected Over Time
    if not performance_df.empty:
        axes[0,2].plot(performance_df['frame_id'], performance_df['persons_detected'], label='Persons', alpha=0.7)
        axes[0,2].plot(performance_df['frame_id'], performance_df['objects_detected'], label='Objects', alpha=0.7)
        axes[0,2].set_title('Objects Detected Over Time')
        axes[0,2].set_xlabel('Frame Number')
        axes[0,2].set_ylabel('Count')
        axes[0,2].legend()
        axes[0,2].grid(True, alpha=0.3)

    # 4. Event Type Distribution
    if not detection_df.empty:
        event_counts = detection_df['event_type'].value_counts()
        colors = ['red' if ev == 'fight' else ('purple' if ev == 'weapon' else 'orange') for ev in event_counts.index]
        axes[1,0].bar(event_counts.index, event_counts.values, color=colors, alpha=0.7)
        axes[1,0].set_title('Suspicious Activity Distribution')
        axes[1,0].set_ylabel('Number of Events')
        for i, v in enumerate(event_counts.values):
            axes[1,0].text(i, v, str(v), ha='center', va='bottom')
    else:
        axes[1,0].bar(['Fight', 'Theft', 'Weapon'], [fight_count, theft_count, weapon_count],
                                            color=['red', 'orange', 'purple'], alpha=0.7)
        axes[1,0].set_title('Suspicious Activity Distribution')
        axes[1,0].set_ylabel('Number of Events')
        for i, v in enumerate([fight_count, theft_count, weapon_count]):
            axes[1,0].text(i, v, str(v), ha='center', va='bottom')

    # 5. Performance Histogram
    if not performance_df.empty:
        axes[1,1].hist(performance_df['processing_time'], bins=30, alpha=0.7, edgecolor='black')
        axes[1,1].axvline(np.mean(performance_df['processing_time']), color='red', linestyle='--',
                          label=f'Mean: {np.mean(performance_df["processing_time"]):.3f}s')
        axes[1,1].set_title('Processing Time Distribution')
        axes[1,1].set_xlabel('Processing Time (seconds)')
        axes[1,1].set_ylabel('Frequency')
        axes[1,1].legend()

    # 6. Detection Statistics Summary
    axes[1,2].axis('off')
    total_frames = len(performance_df) if not performance_df.empty else 0
    total_events = len(detection_df) if not detection_df.empty else (fight_count + theft_count + weapon_count)
    avg_processing_time = np.mean(performance_df['processing_time']) if not performance_df.empty else 0

    summary_text = f"""
    Detection Session Summary:

    Total Frames Processed: {total_frames}
    Total Events Detected: {total_events}
    Average Processing Time: {avg_processing_time:.3f}s
    """

    if not performance_df.empty:
        max_persons = performance_df['persons_detected'].max()
        max_objects = performance_df['objects_detected'].max()
        fps = 1/avg_processing_time if avg_processing_time > 0 else 0
        summary_text += f"""
    Performance Metrics:
    - Max Persons in Frame: {max_persons}
    - Max Objects in Frame: {max_objects}
    - Fastest Frame: {np.min(performance_df['processing_time']):.3f}s
    - Slowest Frame: {np.max(performance_df['processing_time']):.3f}s
    - Average FPS: {fps:.1f}
    """

    if not detection_df.empty:
        event_summary = "\n".join([f"- {event}: {count}" for event, count in detection_df['event_type'].value_counts().items()])
        summary_text += f"\nEvents Detected:\n{event_summary}"
    else:
        summary_text += f"\nEvents Detected:\n- Fight: {fight_count}\n- Theft: {theft_count}\n- Weapon: {weapon_count}"

    axes[1,2].text(0.1, 0.9, summary_text, transform=axes[1,2].transAxes,
                   fontfamily='monospace', verticalalignment='top', fontsize=10)

    plt.tight_layout()
    report_path = os.path.join(analysis_dir, f"detection_analysis_{int(time.time())}.png")
    plt.savefig(report_path, dpi=300, bbox_inches='tight')
    plt.show()
    print(f"📈 Analysis report saved: {report_path}")

    if not detection_df.empty:
        detection_df.to_csv(os.path.join(analysis_dir, "detection_events.csv"), index=False)
    if not performance_df.empty:
        performance_df.to_csv(os.path.join(analysis_dir, "performance_metrics.csv"), index=False)

    return report_path

# ---------------- Main Detection Loop ----------------
def run_detection(source=0):
    cap = cv2.VideoCapture(source)
    tracker = Tracker()         # persons
    obj_tracker = Tracker()     # watched objects (bags, laptops, ...)
    weapon_tracker = Tracker()  # weapons (knife/gun)
    buffer = deque(maxlen=60)
    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    event_count = 0

    analyzer = ActivityAnalyzer()
    processing_times = []
    frame_counter = 0
    fight_count = 0
    theft_count = 0
    weapon_count = 0

    while True:
        start_time = time.time()
        frame_counter += 1

        ret, frame = cap.read()
        if not ret:
            break

        # YOLO inference
        results = model(frame, imgsz=640, conf=0.35, verbose=False)[0]
        persons, objects, weapons = [], [], []

        # Process detections
        for box, cls in zip(results.boxes.xyxy, results.boxes.cls):
            b = list(map(int, box.tolist()))
            label = results.names[int(cls)].lower()
            if label == "person":
                persons.append(b)
            elif label in WATCHED_OBJECTS:
                objects.append(b)
            elif label in WEAPON_OBJECTS:
                weapons.append(b)

        # Update trackers
        tracked_persons = tracker.update(persons)        # id -> bbox
        tracked_objects = obj_tracker.update(objects)    # id -> bbox for watched objects
        tracked_weapons = weapon_tracker.update(weapons) # id -> bbox for weapons

        # mapping pid -> list of reasons (makes coloring and logging per-person accurate)
        reasons_map = defaultdict(list)
        overall_reasons = set()

        # Theft detection: person near or overlapping watched object
        for oid, obox in tracked_objects.items():
            oc = center(obox)
            for pid, pbox in tracked_persons.items():
                if iou(obox, pbox) > IOU_THRESHOLD or distance(center(pbox), oc) < DIST_THRESHOLD:
                    reasons_map[pid].append("possible theft")
                    overall_reasons.add("theft")

        # Fight detection: two persons overlap and both moving fast
        ids = list(tracked_persons.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                spd_i = tracker.speed(ids[i])
                spd_j = tracker.speed(ids[j])
                if iou(tracked_persons[ids[i]], tracked_persons[ids[j]]) > 0.15 and (spd_i + spd_j) / 2 > SPEED_THRESHOLD:
                    reasons_map[ids[i]].append("fight detected")
                    reasons_map[ids[j]].append("fight detected")
                    overall_reasons.add("fight")

        # Weapon detection: person close to weapon or overlapping weapon
        for wid, wbox in tracked_weapons.items():
            wc = center(wbox)
            for pid, pbox in tracked_persons.items():
                if distance(center(pbox), wc) < DIST_THRESHOLD or iou(pbox, wbox) > IOU_THRESHOLD:
                    reasons_map[pid].append("weapon detected")
                    overall_reasons.add("weapon")

        suspicious = list(reasons_map.keys())

        # Log performance
        processing_time = time.time() - start_time
        processing_times.append(processing_time)
        analyzer.log_performance(
            frame_id=frame_counter,
            processing_time=processing_time,
            persons_count=len(tracked_persons),
            objects_count=(len(tracked_objects) + len(tracked_weapons))
        )

        # If suspicious -> save clip, log, send alerts
        if suspicious:
            ts = int(time.time())
            event_count += 1

            # Decide event type by priority: fight > weapon > theft
            if "fight" in overall_reasons:
                event_type = "fight"
            elif "weapon" in overall_reasons:
                event_type = "weapon"
            else:
                event_type = "theft"

            if event_type == "fight":
                fight_count += 1
            elif event_type == "weapon":
                weapon_count += 1
            else:
                theft_count += 1

            folder = FIGHT_DIR if event_type == "fight" else (WEAPON_DIR if event_type == "weapon" else THEFT_DIR)
            clip_path = os.path.join(folder, f"{event_type}_{ts}_{event_count}.avi")

            # Save short video clip
            h, w = frame.shape[:2]
            out = cv2.VideoWriter(clip_path, cv2.VideoWriter_fourcc(*"XVID"), fps, (w, h))
            for f in buffer:
                out.write(f)
            out.write(frame)
            for _ in range(int(fps * SAVE_POST_SECONDS)):
                ret2, f2 = cap.read()
                if not ret2:
                    break
                out.write(f2)
            out.release()

            # Compose reasons list for logging: aggregate per detected pid
            flat_reasons = set()
            for rlist in reasons_map.values():
                for r in rlist:
                    flat_reasons.add(r)

            analyzer.log_detection(
                frame_id=frame_counter,
                event_type=event_type,
                confidence=0.8,
                bbox_count=len(suspicious),
                reasons=list(flat_reasons)
            )

            alert_text = f"🚨 Suspicious activity detected: {event_type.upper()}\n📂 Saved locally: {clip_path}"
            send_telegram_message(alert_text)
            send_telegram_video(clip_path, caption=f"🚨 {event_type.upper()} detected!")
            print(f"[ALERT] {alert_text}")

        # Visualization: draw bounding boxes
        for pid, box in tracked_persons.items():
            # set color per-person based on their reasons
            person_reasons = reasons_map.get(pid, [])
            if "fight detected" in person_reasons:
                color = (0, 0, 255)        # red (BGR)
            elif "weapon detected" in person_reasons:
                color = (255, 0, 255)      # magenta for weapon
            elif "possible theft" in person_reasons:
                color = (0, 165, 255)      # orange-ish
            else:
                color = (0, 255, 0)        # green normal

            cv2.rectangle(frame, (box[0], box[1]), (box[2], box[3]), color, 2)
            # put id & small label
            cv2.putText(frame, f"ID:{pid}", (box[0], box[1]-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # draw watched objects in blue, weapons in purple
        for oid, obox in tracked_objects.items():
            cv2.rectangle(frame, (obox[0], obox[1]), (obox[2], obox[3]), (255, 0, 0), 2)
        for wid, wbox in tracked_weapons.items():
            cv2.rectangle(frame, (wbox[0], wbox[1]), (wbox[2], wbox[3]), (128, 0, 128), 2)

        cv2.imshow("AI Suspicious Activity Detector", frame)
        buffer.append(frame.copy())

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # After loop: generate analysis
    generate_analysis_report(analyzer, processing_times, fight_count, theft_count, weapon_count)

    cap.release()
    cv2.destroyAllWindows()

# ---------------- Main ----------------
if __name__ == "__main__":
    run_detection(source=0)