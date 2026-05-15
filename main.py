"""
VisionAI — Object Detection Desktop App
Stack: Python + PyQt6 + YOLOv8 + OpenCV + ByteTrack
"""

import sys
import cv2
import json
import numpy as np
import time
from pathlib import Path
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QSlider, QTabWidget,
    QScrollArea, QFrame, QSizePolicy, QStatusBar, QComboBox,
    QProgressBar, QCheckBox
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QTimer, QMutex
from PyQt6.QtGui import QImage, QPixmap, QDragEnterEvent, QDropEvent, QColor, QPainter, QFont, QPen

from detector import ObjectDetector
from styles import APP_STYLE, COLORS


# ─── Threads ────────────────────────────────────────────────────────────────────

class ModelLoaderThread(QThread):
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def run(self):
        try:
            self.detector.load()
            self.finished.emit()
        except Exception as e:
            self.error.emit(str(e))


class WebcamThread(QThread):
    frame_ready = pyqtSignal(np.ndarray)
    error = pyqtSignal(str)

    def __init__(self, camera_id=0):
        super().__init__()
        self.camera_id = camera_id
        self.running = False
        self.cap = None

    def run(self):
        self.cap = cv2.VideoCapture(self.camera_id)
        if not self.cap.isOpened():
            self.error.emit("Cannot open camera")
            return
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.running = True
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                self.frame_ready.emit(frame)
            self.msleep(33)

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()
        self.wait()


class DetectionThread(QThread):
    result_ready = pyqtSignal(np.ndarray, list, float)
    error = pyqtSignal(str)

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.frame = None
        self.confidence = 0.45
        self.use_tracking = False
        self._mutex = QMutex()

    def set_frame(self, frame, confidence, use_tracking=False):
        self._mutex.lock()
        self.frame = frame.copy()
        self.confidence = confidence
        self.use_tracking = use_tracking
        self._mutex.unlock()

    def run(self):
        self._mutex.lock()
        frame = self.frame
        confidence = self.confidence
        use_tracking = self.use_tracking
        self._mutex.unlock()
        if frame is None:
            return
        t0 = time.time()
        try:
            if use_tracking:
                annotated, detections = self.detector.detect_with_tracking(frame, confidence)
            else:
                annotated, detections = self.detector.detect(frame, confidence)
            elapsed = (time.time() - t0) * 1000
            self.result_ready.emit(annotated, detections, elapsed)
        except Exception as e:
            self.error.emit(str(e))


class VideoAnalysisThread(QThread):
    frame_ready = pyqtSignal(np.ndarray, list, float, int, int)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)
    progress = pyqtSignal(int)

    def __init__(self, detector):
        super().__init__()
        self.detector = detector
        self.video_path = None
        self.confidence = 0.45
        self.use_tracking = True
        self.running = False
        self.paused = False
        self._mutex = QMutex()

    def set_video(self, path, confidence, use_tracking=True):
        self.video_path = path
        self.confidence = confidence
        self.use_tracking = use_tracking

    def pause(self):
        self._mutex.lock()
        self.paused = True
        self._mutex.unlock()

    def resume(self):
        self._mutex.lock()
        self.paused = False
        self._mutex.unlock()

    def stop(self):
        self.running = False
        self.paused = False

    def run(self):
        if not self.video_path:
            return
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            self.error.emit("Cannot open video file")
            return

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
        self.running = True

        all_labels = []
        inference_times = []
        all_track_ids = set()
        frame_idx = 0

        # Reset trajectoires pour nouvelle vidéo
        self.detector.reset_tracking()

        while self.running:
            self._mutex.lock()
            paused = self.paused
            self._mutex.unlock()
            if paused:
                self.msleep(50)
                continue

            ret, frame = cap.read()
            if not ret:
                break

            frame_idx += 1
            t0 = time.time()
            try:
                if self.use_tracking:
                    annotated, detections = self.detector.detect_with_tracking(frame, self.confidence)
                else:
                    annotated, detections = self.detector.detect(frame, self.confidence)
                elapsed = (time.time() - t0) * 1000
                inference_times.append(elapsed)
                for d in detections:
                    all_labels.append(d['label'])
                    if d['track_id'] is not None:
                        all_track_ids.add(d['track_id'])
                self.frame_ready.emit(annotated, detections, elapsed, frame_idx, total_frames)
                pct = int(frame_idx / total_frames * 100) if total_frames > 0 else 0
                self.progress.emit(pct)
            except Exception as e:
                self.error.emit(str(e))
                break

            self.msleep(max(1, int(1000 / fps_video)))

        cap.release()

        from collections import Counter
        label_counts = Counter(all_labels)
        stats = {
            "total_frames": frame_idx,
            "avg_inference_ms": round(sum(inference_times) / len(inference_times), 1) if inference_times else 0,
            "total_detections": len(all_labels),
            "unique_classes": len(label_counts),
            "unique_tracks": len(all_track_ids),
            "top_classes": label_counts.most_common(5),
        }
        self.finished.emit(stats)


# ─── Widgets ────────────────────────────────────────────────────────────────────

class ImageLabel(QLabel):
    image_dropped = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setAcceptDrops(True)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 480)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._draw_placeholder()

    def _draw_placeholder(self):
        pixmap = QPixmap(640, 480)
        pixmap.fill(QColor(COLORS['surface']))
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(QColor(COLORS['border2']))
        pen.setWidth(2)
        pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawRoundedRect(20, 20, 600, 440, 16, 16)
        painter.setPen(QColor(COLORS['muted']))
        painter.setFont(QFont("Segoe UI", 18))
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter,
                         "📂  Drop an image here\nor click 'Open Image'")
        painter.end()
        self.setPixmap(pixmap)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
            self.setStyleSheet(f"border: 2px solid {COLORS['accent']}; border-radius: 12px;")

    def dragLeaveEvent(self, event):
        self.setStyleSheet("")

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet("")
        urls = event.mimeData().urls()
        if urls:
            path = urls[0].toLocalFile()
            if path.lower().endswith(('.jpg', '.jpeg', '.png', '.webp', '.bmp')):
                self.image_dropped.emit(path)


class DetectionPanel(QFrame):
    def __init__(self):
        super().__init__()
        self.setFixedWidth(280)
        self.setStyleSheet(f"""
            QFrame {{
                background: {COLORS['surface']};
                border-left: 1px solid {COLORS['border']};
            }}
        """)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        title = QLabel("DETECTIONS")
        title.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; letter-spacing: 2px; font-weight: 600;")
        layout.addWidget(title)

        self.count_label = QLabel("0 objects")
        self.count_label.setStyleSheet(f"color: {COLORS['accent']}; font-size: 22px; font-weight: 700;")
        layout.addWidget(self.count_label)

        # Unique tracks counter
        self.tracks_label = QLabel("")
        self.tracks_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px;")
        layout.addWidget(self.tracks_label)

        sep = QFrame()
        sep.setFixedHeight(1)
        sep.setStyleSheet(f"background: {COLORS['border']};")
        layout.addWidget(sep)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.det_widget = QWidget()
        self.det_layout = QVBoxLayout(self.det_widget)
        self.det_layout.setSpacing(6)
        self.det_layout.setContentsMargins(0, 0, 0, 0)
        self.det_layout.addStretch()
        scroll.setWidget(self.det_widget)
        layout.addWidget(scroll)

        sep2 = QFrame()
        sep2.setFixedHeight(1)
        sep2.setStyleSheet(f"background: {COLORS['border']};")
        layout.addWidget(sep2)

        stats_title = QLabel("STATS")
        stats_title.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; letter-spacing: 2px; font-weight: 600;")
        layout.addWidget(stats_title)

        self.stat_classes = self._stat_row("Classes", "—")
        self.stat_conf = self._stat_row("Avg confidence", "—")
        self.stat_time = self._stat_row("Inference time", "—")
        self.stat_fps = self._stat_row("FPS", "—")

        for row in [self.stat_classes, self.stat_conf, self.stat_time, self.stat_fps]:
            layout.addWidget(row)

        layout.addStretch()

    def _stat_row(self, key, val):
        row = QWidget()
        row_layout = QHBoxLayout(row)
        row_layout.setContentsMargins(0, 0, 0, 0)
        key_lbl = QLabel(key)
        key_lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 13px;")
        val_lbl = QLabel(val)
        val_lbl.setStyleSheet(f"color: {COLORS['accent']}; font-size: 13px; font-weight: 600;")
        val_lbl.setObjectName("val")
        row_layout.addWidget(key_lbl)
        row_layout.addStretch()
        row_layout.addWidget(val_lbl)
        return row

    def update_detections(self, detections, elapsed_ms, fps=None, unique_tracks=None):
        while self.det_layout.count() > 1:
            item = self.det_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        self.count_label.setText(f"{len(detections)} object{'s' if len(detections) != 1 else ''}")

        if unique_tracks is not None:
            self.tracks_label.setText(f"{unique_tracks} unique tracks total")
        else:
            self.tracks_label.setText("")

        for det in sorted(detections, key=lambda x: -x['confidence']):
            item = self._det_item(det)
            self.det_layout.insertWidget(self.det_layout.count() - 1, item)

        classes = len(set(d['label'] for d in detections))
        avg_conf = sum(d['confidence'] for d in detections) / len(detections) * 100 if detections else 0

        self.stat_classes.findChild(QLabel, "val").setText(str(classes))
        self.stat_conf.findChild(QLabel, "val").setText(f"{avg_conf:.1f}%" if detections else "—")
        self.stat_time.findChild(QLabel, "val").setText(f"{elapsed_ms:.0f}ms")
        if fps is not None:
            self.stat_fps.findChild(QLabel, "val").setText(f"{fps:.1f}")

    def _det_item(self, det):
        item = QFrame()
        item.setStyleSheet(f"""
            QFrame {{
                background: {COLORS['surface2']};
                border-radius: 8px;
                padding: 4px;
            }}
        """)
        layout = QHBoxLayout(item)
        layout.setContentsMargins(10, 8, 10, 8)

        color_dot = QLabel()
        color_dot.setFixedSize(10, 10)
        color_dot.setStyleSheet(f"background: {det['color']}; border-radius: 2px;")
        layout.addWidget(color_dot)

        # Affiche label + ID si disponible
        track_id = det.get('track_id')
        display = det['label'].capitalize()
        if track_id is not None:
            display += f" #{track_id}"
        label = QLabel(display)
        label.setStyleSheet(f"color: {COLORS['text']}; font-size: 13px; font-weight: 600;")
        layout.addWidget(label)
        layout.addStretch()

        conf = QLabel(f"{det['confidence']*100:.0f}%")
        conf.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px; font-family: 'Consolas';")
        layout.addWidget(conf)

        return item


# ─── Fenêtre principale ─────────────────────────────────────────────────────────

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("VisionAI — Object Detection + Tracking")
        self.setMinimumSize(1100, 700)
        self.resize(1280, 800)
        self.setStyleSheet(APP_STYLE)

        self.detector = ObjectDetector()
        self.webcam_thread = None
        self.detection_thread = DetectionThread(self.detector)
        self.detection_thread.result_ready.connect(self._on_result_router)
        self.detection_thread.error.connect(self._on_error)

        self.video_thread = VideoAnalysisThread(self.detector)
        self.video_thread.frame_ready.connect(self._on_video_frame)
        self.video_thread.finished.connect(self._on_video_finished)
        self.video_thread.error.connect(self._on_error)
        self.video_thread.progress.connect(self._on_video_progress)

        self.current_frame = None
        self.annotated_image = None
        self.current_image_path = None
        self.last_detections = []
        self.detecting = False
        self._unique_tracks = set()

        self.det_fps_counter = 0
        self.fps_timer = QTimer()
        self.fps_timer.timeout.connect(self._update_fps)
        self.current_fps = 0.0

        self._build_ui()
        self._load_model_async()

    # ─── Modèle ─────────────────────────────────────────────────────────────────

    def _load_model_async(self):
        self.status_bar.showMessage("Loading YOLOv8 model...")
        self.loader_thread = ModelLoaderThread(self.detector)
        self.loader_thread.finished.connect(self._on_model_loaded)
        self.loader_thread.error.connect(self._on_model_error)
        self.loader_thread.start()

    def _on_model_loaded(self):
        self.model_status.setText("● Model ready")
        self.model_status.setStyleSheet(f"color: {COLORS['accent']}; font-size: 12px; font-family: Consolas;")
        self.status_bar.showMessage("Model loaded — ready to detect")

    def _on_model_error(self, msg):
        self.model_status.setText(f"● Error: {msg[:40]}")
        self.model_status.setStyleSheet("color: #ff4560; font-size: 12px; font-family: Consolas;")

    def _on_model_changed(self, index):
        variants = ['nano', 'small', 'medium', 'large']
        self._stop_webcam()
        self._stop_video()
        self.detecting = False
        self.detector = ObjectDetector(variants[index])
        self.detection_thread.detector = self.detector
        self.video_thread.detector = self.detector
        self.model_status.setText("● Loading...")
        self.model_status.setStyleSheet(f"color: {COLORS['warn']}; font-size: 12px; font-family: Consolas;")
        self.loader_thread = ModelLoaderThread(self.detector)
        self.loader_thread.finished.connect(self._on_model_loaded)
        self.loader_thread.error.connect(self._on_model_error)
        self.loader_thread.start()

    # ─── UI ─────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        header = QWidget()
        header.setFixedHeight(56)
        header.setStyleSheet(f"background: {COLORS['surface']}; border-bottom: 1px solid {COLORS['border']};")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 0, 20, 0)
        logo = QLabel("● VisionAI")
        logo.setStyleSheet(f"color: {COLORS['accent']}; font-size: 18px; font-weight: 800; letter-spacing: -0.5px;")
        hl.addWidget(logo)
        hl.addStretch()
        self.model_status = QLabel("Loading model...")
        self.model_status.setStyleSheet(f"color: {COLORS['warn']}; font-size: 12px; font-family: Consolas;")
        hl.addWidget(self.model_status)
        model_lbl = QLabel("Model:")
        model_lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px; margin-left: 16px;")
        hl.addWidget(model_lbl)
        self.model_combo = QComboBox()
        self.model_combo.addItems(["nano (~6MB)", "small (~22MB)", "medium (~52MB)", "large (~87MB)"])
        self.model_combo.setFixedWidth(140)
        self.model_combo.setStyleSheet(f"""
            QComboBox {{ background: {COLORS['surface2']}; color: {COLORS['text']};
                border: 1px solid {COLORS['border2']}; border-radius: 6px;
                padding: 4px 10px; font-size: 12px; }}
            QComboBox::drop-down {{ border: none; }}
            QComboBox QAbstractItemView {{ background: {COLORS['surface2']}; color: {COLORS['text']};
                selection-background-color: {COLORS['surface']}; }}
        """)
        self.model_combo.currentIndexChanged.connect(self._on_model_changed)
        hl.addWidget(self.model_combo)
        badge = QLabel("YOLOv8 · COCO 80 classes")
        badge.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px; padding: 4px 12px; border: 1px solid {COLORS['border2']}; border-radius: 20px; margin-left: 12px;")
        hl.addWidget(badge)
        root.addWidget(header)

        content = QWidget()
        cl = QHBoxLayout(content)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(0)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)

        self.tabs = QTabWidget()
        self.tabs.setStyleSheet(f"""
            QTabWidget::pane {{ border: none; background: {COLORS['bg']}; }}
            QTabBar::tab {{ background: {COLORS['surface']}; color: {COLORS['muted']};
                padding: 10px 24px; font-size: 13px; font-weight: 600;
                border: none; border-bottom: 2px solid transparent; }}
            QTabBar::tab:selected {{ color: {COLORS['accent']};
                border-bottom: 2px solid {COLORS['accent']}; background: {COLORS['bg']}; }}
            QTabBar::tab:hover {{ color: {COLORS['text']}; }}
        """)
        self.tabs.currentChanged.connect(self._on_tab_changed)

        # ── Tab 1: Image ──
        upload_tab = QWidget()
        utl = QVBoxLayout(upload_tab)
        utl.setContentsMargins(16, 16, 16, 16)
        utl.setSpacing(12)
        btn_row = QHBoxLayout()
        self.open_btn = QPushButton("📂  Open Image")
        self.open_btn.clicked.connect(self._open_image)
        self.detect_btn = QPushButton("⚡  Detect Objects")
        self.detect_btn.clicked.connect(self._detect_image)
        self.detect_btn.setEnabled(False)
        self.save_btn = QPushButton("⬇  Save Result")
        self.save_btn.clicked.connect(self._save_result)
        self.save_btn.setEnabled(False)
        self.export_btn = QPushButton("{ }  Export JSON")
        self.export_btn.clicked.connect(self._export_json)
        self.export_btn.setEnabled(False)
        self.reset_btn = QPushButton("↺  Reset")
        self.reset_btn.clicked.connect(self._reset)
        for btn in [self.open_btn, self.detect_btn, self.save_btn, self.export_btn, self.reset_btn]:
            btn_row.addWidget(btn)
        btn_row.addStretch()
        utl.addLayout(btn_row)
        self.image_label = ImageLabel()
        self.image_label.image_dropped.connect(self._load_image_path)
        utl.addWidget(self.image_label)
        self.tabs.addTab(upload_tab, "Image Upload")

        # ── Tab 2: Webcam ──
        webcam_tab = QWidget()
        wtl = QVBoxLayout(webcam_tab)
        wtl.setContentsMargins(16, 16, 16, 16)
        wtl.setSpacing(12)
        wc_btn_row = QHBoxLayout()
        self.start_cam_btn = QPushButton("▶  Start Camera")
        self.start_cam_btn.clicked.connect(self._start_webcam)
        self.stop_cam_btn = QPushButton("■  Stop Camera")
        self.stop_cam_btn.clicked.connect(self._stop_webcam)
        self.stop_cam_btn.setEnabled(False)
        self.snap_btn = QPushButton("📸  Snapshot")
        self.snap_btn.clicked.connect(self._snapshot)
        self.snap_btn.setEnabled(False)
        # Toggle tracking webcam
        self.webcam_track_cb = QCheckBox("Tracking")
        self.webcam_track_cb.setChecked(True)
        self.webcam_track_cb.setStyleSheet(f"color: {COLORS['text']}; font-size: 13px;")
        for btn in [self.start_cam_btn, self.stop_cam_btn, self.snap_btn]:
            wc_btn_row.addWidget(btn)
        wc_btn_row.addWidget(self.webcam_track_cb)
        wc_btn_row.addStretch()
        self.fps_label = QLabel("-- FPS")
        self.fps_label.setStyleSheet(f"color: {COLORS['accent']}; font-size: 13px; font-family: Consolas; font-weight: 600;")
        wc_btn_row.addWidget(self.fps_label)
        wtl.addLayout(wc_btn_row)
        self.webcam_label = QLabel()
        self.webcam_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.webcam_label.setMinimumSize(640, 480)
        self.webcam_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.webcam_label.setStyleSheet(f"background: {COLORS['surface']}; border-radius: 12px;")
        self.webcam_label.setText("Camera not started")
        self.webcam_label.setFont(QFont("Segoe UI", 16))
        wtl.addWidget(self.webcam_label)
        self.tabs.addTab(webcam_tab, "Live Webcam")

        # ── Tab 3: Video Analysis ──
        video_tab = QWidget()
        vtl = QVBoxLayout(video_tab)
        vtl.setContentsMargins(16, 16, 16, 16)
        vtl.setSpacing(12)
        vid_btn_row = QHBoxLayout()
        self.open_video_btn = QPushButton("🎬  Open Video")
        self.open_video_btn.clicked.connect(self._open_video)
        self.play_video_btn = QPushButton("▶  Analyze")
        self.play_video_btn.clicked.connect(self._play_video)
        self.play_video_btn.setEnabled(False)
        self.pause_video_btn = QPushButton("⏸  Pause")
        self.pause_video_btn.clicked.connect(self._pause_video)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn = QPushButton("■  Stop")
        self.stop_video_btn.clicked.connect(self._stop_video)
        self.stop_video_btn.setEnabled(False)
        self.save_video_btn = QPushButton("⬇  Save Frame")
        self.save_video_btn.clicked.connect(self._save_video_frame)
        self.save_video_btn.setEnabled(False)
        # Toggle tracking vidéo
        self.video_track_cb = QCheckBox("Tracking")
        self.video_track_cb.setChecked(True)
        self.video_track_cb.setStyleSheet(f"color: {COLORS['text']}; font-size: 13px;")
        for btn in [self.open_video_btn, self.play_video_btn, self.pause_video_btn,
                    self.stop_video_btn, self.save_video_btn]:
            vid_btn_row.addWidget(btn)
        vid_btn_row.addWidget(self.video_track_cb)
        vid_btn_row.addStretch()
        self.video_fps_label = QLabel("-- FPS")
        self.video_fps_label.setStyleSheet(f"color: {COLORS['accent']}; font-size: 13px; font-family: Consolas; font-weight: 600;")
        vid_btn_row.addWidget(self.video_fps_label)
        vtl.addLayout(vid_btn_row)

        self.video_progress = QProgressBar()
        self.video_progress.setRange(0, 100)
        self.video_progress.setValue(0)
        self.video_progress.setFixedHeight(6)
        self.video_progress.setTextVisible(False)
        self.video_progress.setStyleSheet(f"""
            QProgressBar {{ background: {COLORS['surface2']}; border-radius: 3px; border: none; }}
            QProgressBar::chunk {{ background: {COLORS['accent']}; border-radius: 3px; }}
        """)
        vtl.addWidget(self.video_progress)

        self.video_frame_label = QLabel("Frame — / —")
        self.video_frame_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px; font-family: Consolas;")
        vtl.addWidget(self.video_frame_label)

        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.video_label.setStyleSheet(f"background: {COLORS['surface']}; border-radius: 12px;")
        self.video_label.setText("Open a video file to start analysis")
        self.video_label.setFont(QFont("Segoe UI", 16))
        vtl.addWidget(self.video_label)

        # Stats finales
        self.video_stats_widget = QWidget()
        self.video_stats_widget.setVisible(False)
        vsl = QHBoxLayout(self.video_stats_widget)
        vsl.setContentsMargins(0, 0, 0, 0)
        vsl.setSpacing(10)
        self._vs_frames  = self._video_stat_card("Frames", "—")
        self._vs_dets    = self._video_stat_card("Détections", "—")
        self._vs_classes = self._video_stat_card("Classes", "—")
        self._vs_tracks  = self._video_stat_card("Objets uniques", "—")
        self._vs_ms      = self._video_stat_card("Inférence moy.", "—")
        for c in [self._vs_frames, self._vs_dets, self._vs_classes, self._vs_tracks, self._vs_ms]:
            vsl.addWidget(c)
        vtl.addWidget(self.video_stats_widget)

        self.top_classes_label = QLabel("")
        self.top_classes_label.setStyleSheet(f"color: {COLORS['muted']}; font-size: 12px;")
        self.top_classes_label.setWordWrap(True)
        vtl.addWidget(self.top_classes_label)

        self.tabs.addTab(video_tab, "Video Analysis")
        ll.addWidget(self.tabs)

        # Confidence slider
        slider_widget = QWidget()
        slider_widget.setFixedHeight(48)
        slider_widget.setStyleSheet(f"background: {COLORS['surface']}; border-top: 1px solid {COLORS['border']};")
        sl = QHBoxLayout(slider_widget)
        sl.setContentsMargins(20, 0, 20, 0)
        slider_lbl = QLabel("Confidence threshold:")
        slider_lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 13px;")
        sl.addWidget(slider_lbl)
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(10, 95)
        self.conf_slider.setValue(45)
        self.conf_slider.setFixedWidth(200)
        self.conf_slider.valueChanged.connect(self._on_conf_change)
        sl.addWidget(self.conf_slider)
        self.conf_value = QLabel("45%")
        self.conf_value.setStyleSheet(f"color: {COLORS['accent']}; font-size: 13px; font-family: Consolas; font-weight: 600; min-width: 36px;")
        sl.addWidget(self.conf_value)
        sl.addStretch()
        ll.addWidget(slider_widget)

        cl.addWidget(left, stretch=1)
        self.det_panel = DetectionPanel()
        cl.addWidget(self.det_panel)
        root.addWidget(content)

        self.status_bar = QStatusBar()
        self.status_bar.setStyleSheet(f"background: {COLORS['surface']}; color: {COLORS['muted']}; font-size: 12px; border-top: 1px solid {COLORS['border']};")
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Ready — open an image, video, or start the webcam")

        self.current_video_path = None
        self.video_annotated_frame = None
        self._video_paused = False
        self._video_det_fps = 0
        self._video_fps_timer = QTimer()
        self._video_fps_timer.timeout.connect(self._update_video_fps)

    def _video_stat_card(self, label, val):
        card = QFrame()
        card.setStyleSheet(f"background: {COLORS['surface2']}; border-radius: 8px;")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(12, 10, 12, 10)
        lbl = QLabel(label)
        lbl.setStyleSheet(f"color: {COLORS['muted']}; font-size: 11px;")
        val_lbl = QLabel(val)
        val_lbl.setStyleSheet(f"color: {COLORS['accent']}; font-size: 18px; font-weight: 700;")
        val_lbl.setObjectName("val")
        cl.addWidget(lbl)
        cl.addWidget(val_lbl)
        return card

    # ─── Routing ────────────────────────────────────────────────────────────────

    def _on_result_router(self, annotated, detections, elapsed_ms):
        if self.tabs.currentIndex() == 1:
            self._on_webcam_detection(annotated, detections, elapsed_ms)
        else:
            self._on_detection_result(annotated, detections, elapsed_ms)

    # ─── Image ──────────────────────────────────────────────────────────────────

    def _open_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Image", "",
                                               "Images (*.jpg *.jpeg *.png *.webp *.bmp)")
        if path:
            self._load_image_path(path)

    def _load_image_path(self, path):
        self.current_image_path = path
        self.annotated_image = None
        frame = cv2.imread(path)
        if frame is None:
            self.status_bar.showMessage(f"Cannot load image: {path}")
            return
        self.current_frame = frame
        self._show_image(frame, self.image_label)
        self.detect_btn.setEnabled(True)
        self.save_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.status_bar.showMessage(f"Loaded: {Path(path).name} — {frame.shape[1]}×{frame.shape[0]}")

    def _detect_image(self):
        if self.current_frame is None or self.detecting:
            return
        self.detecting = True
        self.detect_btn.setEnabled(False)
        conf = self.conf_slider.value() / 100
        self.detection_thread.set_frame(self.current_frame, conf, use_tracking=False)
        if not self.detection_thread.isRunning():
            self.detection_thread.start()

    def _on_detection_result(self, annotated, detections, elapsed_ms):
        self.annotated_image = annotated
        self.last_detections = detections
        self._show_image(annotated, self.image_label)
        self.det_panel.update_detections(detections, elapsed_ms)
        self.detect_btn.setEnabled(True)
        self.save_btn.setEnabled(True)
        self.export_btn.setEnabled(True)
        self.detecting = False
        self.status_bar.showMessage(
            f"Detected {len(detections)} objects in {elapsed_ms:.0f}ms — "
            f"{len(set(d['label'] for d in detections))} unique classes")

    def _save_result(self):
        if self.annotated_image is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Save Result", "visionai_result.jpg",
                                               "Images (*.jpg *.png)")
        if path:
            cv2.imwrite(path, self.annotated_image)
            self.status_bar.showMessage(f"Saved: {path}")

    def _export_json(self):
        if not self.last_detections:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export Detections", "detections.json",
                                               "JSON (*.json)")
        if path:
            data = {
                "source": str(self.current_image_path or "webcam"),
                "count": len(self.last_detections),
                "detections": [
                    {"label": d["label"], "confidence": round(d["confidence"], 4),
                     "box": d["box"], "track_id": d.get("track_id")}
                    for d in self.last_detections
                ]
            }
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            self.status_bar.showMessage(f"Exported {len(self.last_detections)} detections → {path}")

    def _reset(self):
        self.current_frame = None
        self.annotated_image = None
        self.current_image_path = None
        self.last_detections = []
        self.image_label._draw_placeholder()
        self.detect_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.export_btn.setEnabled(False)
        self.det_panel.update_detections([], 0)
        self.status_bar.showMessage("Reset — open an image to start")

    # ─── Webcam ──────────────────────────────────────────────────────────────────

    def _start_webcam(self):
        self._unique_tracks = set()
        self.detector.reset_tracking()
        self.webcam_thread = WebcamThread(0)
        self.webcam_thread.frame_ready.connect(self._on_webcam_frame)
        self.webcam_thread.error.connect(self._on_error)
        self.webcam_thread.start()
        self.start_cam_btn.setEnabled(False)
        self.stop_cam_btn.setEnabled(True)
        self.snap_btn.setEnabled(True)
        self.fps_timer.start(1000)
        self.webcam_label.setText("")
        self.status_bar.showMessage("Webcam started")

    def _stop_webcam(self):
        if self.webcam_thread:
            self.webcam_thread.stop()
            self.webcam_thread = None
        self.fps_timer.stop()
        self.detecting = False
        self.start_cam_btn.setEnabled(True)
        self.stop_cam_btn.setEnabled(False)
        self.snap_btn.setEnabled(False)
        self.webcam_label.setText("Camera stopped")
        self.status_bar.showMessage("Webcam stopped")

    def _on_webcam_frame(self, frame):
        self.current_frame = frame
        if not self.detecting:
            self.detecting = True
            conf = self.conf_slider.value() / 100
            use_tracking = self.webcam_track_cb.isChecked()
            self.detection_thread.set_frame(frame, conf, use_tracking=use_tracking)
            if not self.detection_thread.isRunning():
                self.detection_thread.start()
        display = self.annotated_image if self.annotated_image is not None else frame
        self._show_image(display, self.webcam_label)

    def _on_webcam_detection(self, annotated, detections, elapsed_ms):
        self.annotated_image = annotated
        self.last_detections = detections
        for d in detections:
            if d.get('track_id') is not None:
                self._unique_tracks.add(d['track_id'])
        self._show_image(annotated, self.webcam_label)
        self.det_panel.update_detections(detections, elapsed_ms, self.current_fps,
                                          unique_tracks=len(self._unique_tracks))
        self.det_fps_counter += 1
        self.detecting = False

    def _snapshot(self):
        if self.annotated_image is not None:
            path, _ = QFileDialog.getSaveFileName(self, "Save Snapshot", "snapshot.jpg",
                                                   "Images (*.jpg *.png)")
            if path:
                cv2.imwrite(path, self.annotated_image)
                self.status_bar.showMessage(f"Snapshot saved: {path}")

    def _update_fps(self):
        self.current_fps = self.det_fps_counter
        self.det_fps_counter = 0
        self.fps_label.setText(f"{self.current_fps:.0f} FPS")

    # ─── Video ───────────────────────────────────────────────────────────────────

    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open Video", "",
                                               "Videos (*.mp4 *.avi *.mov *.mkv *.webm *.m4v)")
        if path:
            self.current_video_path = path
            cap = cv2.VideoCapture(path)
            ret, frame = cap.read()
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            cap.release()
            if ret:
                self._show_image(frame, self.video_label)
            self.video_frame_label.setText(f"Frame 0 / {total}")
            self.video_progress.setValue(0)
            self.video_stats_widget.setVisible(False)
            self.top_classes_label.setText("")
            self.play_video_btn.setEnabled(True)
            self.stop_video_btn.setEnabled(False)
            self.pause_video_btn.setEnabled(False)
            self.save_video_btn.setEnabled(False)
            self.status_bar.showMessage(f"Video loaded: {Path(path).name} — {total} frames")

    def _play_video(self):
        if not self.current_video_path:
            return
        self._video_paused = False
        use_tracking = self.video_track_cb.isChecked()
        self.video_thread.set_video(self.current_video_path,
                                     self.conf_slider.value() / 100,
                                     use_tracking=use_tracking)
        self._video_det_fps = 0
        self._video_fps_timer.start(1000)
        self.video_stats_widget.setVisible(False)
        self.top_classes_label.setText("")
        self.play_video_btn.setEnabled(False)
        self.pause_video_btn.setEnabled(True)
        self.stop_video_btn.setEnabled(True)
        self.video_thread.running = True
        self.video_thread.paused = False
        if not self.video_thread.isRunning():
            self.video_thread.start()
        mode = "tracking" if use_tracking else "detection"
        self.status_bar.showMessage(f"Analyzing ({mode}): {Path(self.current_video_path).name}...")

    def _pause_video(self):
        if self._video_paused:
            self.video_thread.resume()
            self._video_paused = False
            self.pause_video_btn.setText("⏸  Pause")
        else:
            self.video_thread.pause()
            self._video_paused = True
            self.pause_video_btn.setText("▶  Resume")

    def _stop_video(self):
        self.video_thread.stop()
        self._video_fps_timer.stop()
        self._video_paused = False
        self.play_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.pause_video_btn.setText("⏸  Pause")
        self.stop_video_btn.setEnabled(False)
        self.status_bar.showMessage("Video analysis stopped")

    def _on_video_frame(self, annotated, detections, elapsed_ms, current, total):
        self.video_annotated_frame = annotated
        self._show_image(annotated, self.video_label)
        self.det_panel.update_detections(detections, elapsed_ms)
        self.video_frame_label.setText(f"Frame {current} / {total}")
        self._video_det_fps += 1
        self.save_video_btn.setEnabled(True)

    def _on_video_progress(self, pct):
        self.video_progress.setValue(pct)

    def _on_video_finished(self, stats):
        self._video_fps_timer.stop()
        self.play_video_btn.setEnabled(True)
        self.pause_video_btn.setEnabled(False)
        self.stop_video_btn.setEnabled(False)
        self.video_progress.setValue(100)
        self.video_stats_widget.setVisible(True)
        self._vs_frames.findChild(QLabel, "val").setText(str(stats["total_frames"]))
        self._vs_dets.findChild(QLabel, "val").setText(str(stats["total_detections"]))
        self._vs_classes.findChild(QLabel, "val").setText(str(stats["unique_classes"]))
        self._vs_tracks.findChild(QLabel, "val").setText(str(stats["unique_tracks"]))
        self._vs_ms.findChild(QLabel, "val").setText(f"{stats['avg_inference_ms']}ms")
        top = ", ".join(f"{lbl} ({n}x)" for lbl, n in stats["top_classes"])
        self.top_classes_label.setText(f"Top classes: {top}")
        self.status_bar.showMessage(
            f"Analysis complete — {stats['total_frames']} frames, "
            f"{stats['unique_tracks']} unique objects tracked, "
            f"{stats['avg_inference_ms']}ms avg")

    def _update_video_fps(self):
        self.video_fps_label.setText(f"{self._video_det_fps:.0f} FPS")
        self._video_det_fps = 0

    def _save_video_frame(self):
        if self.video_annotated_frame is not None:
            path, _ = QFileDialog.getSaveFileName(self, "Save Frame", "frame.jpg",
                                                   "Images (*.jpg *.png)")
            if path:
                cv2.imwrite(path, self.video_annotated_frame)
                self.status_bar.showMessage(f"Frame saved: {path}")

    # ─── Tab change ──────────────────────────────────────────────────────────────

    def _on_tab_changed(self, index):
        if index != 1 and self.webcam_thread is not None:
            self._stop_webcam()
        if index != 2 and self.video_thread.isRunning():
            self._stop_video()

    # ─── Utils ───────────────────────────────────────────────────────────────────

    def _on_conf_change(self, value):
        self.conf_value.setText(f"{value}%")

    def _on_error(self, msg):
        self.status_bar.showMessage(f"Error: {msg}")
        self.detecting = False

    def _show_image(self, frame, label):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pixmap = QPixmap.fromImage(qimg)
        scaled = pixmap.scaled(label.size(), Qt.AspectRatioMode.KeepAspectRatio,
                               Qt.TransformationMode.SmoothTransformation)
        label.setPixmap(scaled)

    def closeEvent(self, event):
        if self.webcam_thread:
            self.webcam_thread.stop()
        self.video_thread.stop()
        if self.detection_thread.isRunning():
            self.detection_thread.wait()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setApplicationName("VisionAI")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())
