import cv2
import numpy as np
from ultralytics import YOLO
from collections import deque, defaultdict
import time


HELMET = 0
GLOVES = 1
VEST = 2
BOOTS = 3
PERSON = 6

REQUIRED_PPE = {
    "helmet": HELMET,
    "gloves": GLOVES,
    "vest": VEST,
    "boots": BOOTS,
}

CONF_THRESHOLD = 0.5


def box_inside(pb, ib):
    px1, py1, px2, py2 = pb
    ix1, iy1, ix2, iy2 = ib
    cx = (ix1 + ix2) / 2
    cy = (iy1 + iy2) / 2
    return px1 <= cx <= px2 and py1 <= cy <= py2


def process_video(
    model_path,
    input_path,
    output_path,
    window=10,
    threshold=6,
    conf_threshold=0.5,
    use_bytetrack=False,  # tracking disabled
):
    """
    Process video with YOLO ONLY (no tracking).
    Each frame is processed independently.
    """

    model = YOLO(model_path)
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError("Cannot open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"avc1")  # H.264 encoding for browsers
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height), True)

    frame_idx = 0
    violations_log = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1

        results = model(frame)[0]

        person_boxes = []
        ppe_items = []

        # Collect detections
        for box in results.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])

            if conf < conf_threshold:
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            if cls == PERSON:
                person_boxes.append([x1, y1, x2, y2])
            else:
                for name, idx in REQUIRED_PPE.items():
                    if cls == idx:
                        ppe_items.append((name, [x1, y1, x2, y2]))

        # Process each person independently (NO TRACKING)
        person_id = 0
        for pb in person_boxes:
            person_id += 1

            missing = []
            for ppe_name in REQUIRED_PPE:
                found = False
                for name, ibox in ppe_items:
                    if name == ppe_name and box_inside(pb, ibox):
                        found = True
                        break
                if not found:
                    missing.append(ppe_name)

            x1, y1, x2, y2 = map(int, pb)
            color = (0, 255, 0) if not missing else (0, 0, 255)
            label = (
                f"P{person_id} Safe"
                if not missing
                else f"P{person_id} Missing:{','.join(missing)}"
            )

            if missing:
                violations_log.setdefault(frame_idx, []).append(
                    {"person": person_id, "missing": missing}
                )

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, y1 - 6), cv2.FONT_HERSHEY_PLAIN, 1, color, 2)

        out.write(frame)

    cap.release()
    out.release()

    return violations_log
