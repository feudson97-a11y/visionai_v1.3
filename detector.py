"""
detector.py — YOLOv8 Object Detector + ByteTrack Tracking
"""

import cv2
import colorsys
import numpy as np
from ultralytics import YOLO


def get_color(label: str) -> str:
    hue = (hash(label) & 0xFFFFFFFF) % 360 / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.80, 0.95)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"


def get_id_color(track_id: int) -> tuple:
    """Couleur BGR unique par ID de tracking"""
    hue = (track_id * 37) % 360 / 360.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 0.95)
    return (int(b*255), int(g*255), int(r*255))


def hex_to_bgr(hex_color: str) -> tuple:
    hex_color = hex_color.lstrip('#')
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return (b, g, r)


class ObjectDetector:
    MODEL_VARIANTS = {
        'nano':   'yolov8n.pt',
        'small':  'yolov8s.pt',
        'medium': 'yolov8m.pt',
        'large':  'yolov8l.pt',
    }

    def __init__(self, variant: str = 'nano'):
        self.model_path = self.MODEL_VARIANTS.get(variant, 'yolov8n.pt')
        self.model = None
        self.class_names = {}
        # Historique des trajectoires : {track_id: [(cx, cy), ...]}
        self.trajectories = {}
        self.max_trajectory_len = 40

    def load(self):
        self.model = YOLO(self.model_path)
        self.class_names = self.model.names
        print(f"[VisionAI] Model loaded: {self.model_path} — {len(self.class_names)} classes")

    def reset_tracking(self):
        """Réinitialise les trajectoires (nouveau fichier vidéo)"""
        self.trajectories = {}

    def detect(self, frame: np.ndarray, confidence: float = 0.45) -> tuple[np.ndarray, list]:
        """Détection simple sans tracking (image / webcam)"""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        results = self.model(frame, conf=confidence, verbose=False)[0]
        annotated = frame.copy()
        detections = []

        if results.boxes is None:
            return annotated, detections

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = self.class_names.get(cls_id, f"class_{cls_id}")
            color_hex = get_color(label)
            color_bgr = hex_to_bgr(color_hex)

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            thickness = max(2, int(min(frame.shape[:2]) / 300))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, thickness)

            text = f"{label} {conf*100:.0f}%"
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = max(0.5, min(frame.shape[1], frame.shape[0]) / 1000)
            text_thickness = max(1, thickness - 1)
            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)
            label_y = max(y1 - 4, th + 4)
            cv2.rectangle(annotated, (x1, label_y - th - baseline - 4),
                          (x1 + tw + 8, label_y + baseline - 4), color_bgr, -1)
            cv2.putText(annotated, text, (x1 + 4, label_y - baseline - 2),
                        font, font_scale, (0, 0, 0), text_thickness)

            detections.append({
                'label': label, 'confidence': conf,
                'color': color_hex,
                'box': {'x': x1, 'y': y1, 'w': w, 'h': h},
                'cls_id': cls_id, 'track_id': None,
            })

        return annotated, detections

    def detect_with_tracking(self, frame: np.ndarray, confidence: float = 0.45) -> tuple[np.ndarray, list]:
        """Détection + tracking ByteTrack — chaque objet a un ID unique persistant"""
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        # ByteTrack intégré nativement dans Ultralytics
        results = self.model.track(
            frame,
            conf=confidence,
            persist=True,       # garde les IDs entre les frames
            tracker="bytetrack.yaml",
            verbose=False
        )[0]

        annotated = frame.copy()
        detections = []

        if results.boxes is None:
            return annotated, detections

        for box in results.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            label = self.class_names.get(cls_id, f"class_{cls_id}")

            # ID de tracking (None si objet trop court pour être tracké)
            track_id = int(box.id[0]) if box.id is not None else None

            # Couleur par ID (stable dans le temps) ou par classe
            if track_id is not None:
                color_bgr = get_id_color(track_id)
                color_hex = "#{:02x}{:02x}{:02x}".format(
                    color_bgr[2], color_bgr[1], color_bgr[0])
            else:
                color_hex = get_color(label)
                color_bgr = hex_to_bgr(color_hex)

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1
            cx, cy = x1 + w // 2, y1 + h // 2

            # Mise à jour trajectoire
            if track_id is not None:
                if track_id not in self.trajectories:
                    self.trajectories[track_id] = []
                self.trajectories[track_id].append((cx, cy))
                if len(self.trajectories[track_id]) > self.max_trajectory_len:
                    self.trajectories[track_id].pop(0)

            # Dessine la trajectoire
            if track_id is not None and track_id in self.trajectories:
                pts = self.trajectories[track_id]
                for i in range(1, len(pts)):
                    alpha = i / len(pts)
                    thickness_t = max(1, int(3 * alpha))
                    faded = tuple(int(c * alpha) for c in color_bgr)
                    cv2.line(annotated, pts[i-1], pts[i], faded, thickness_t)

            # Bounding box
            thickness = max(2, int(min(frame.shape[:2]) / 300))
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, thickness)

            # Label avec ID
            id_str = f" #{track_id}" if track_id is not None else ""
            text = f"{label}{id_str} {conf*100:.0f}%"
            font = cv2.FONT_HERSHEY_DUPLEX
            font_scale = max(0.45, min(frame.shape[1], frame.shape[0]) / 1100)
            text_thickness = max(1, thickness - 1)
            (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)
            label_y = max(y1 - 4, th + 4)
            cv2.rectangle(annotated, (x1, label_y - th - baseline - 4),
                          (x1 + tw + 8, label_y + baseline - 4), color_bgr, -1)
            cv2.putText(annotated, text, (x1 + 4, label_y - baseline - 2),
                        font, font_scale, (0, 0, 0), text_thickness)

            # Point central
            cv2.circle(annotated, (cx, cy), 4, color_bgr, -1)

            detections.append({
                'label': label, 'confidence': conf,
                'color': color_hex,
                'box': {'x': x1, 'y': y1, 'w': w, 'h': h},
                'cls_id': cls_id, 'track_id': track_id,
            })

        return annotated, detections

    def detect_image_path(self, path: str, confidence: float = 0.45) -> tuple[np.ndarray, list]:
        frame = cv2.imread(path)
        if frame is None:
            raise FileNotFoundError(f"Cannot load image: {path}")
        return self.detect(frame, confidence)
