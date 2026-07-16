"""
utils.py
--------
Shared helpers: configuration, logging, FPS counter and drawing utilities.

Every other module imports from here, so keep this file dependency-light
(only OpenCV + standard library).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime

import cv2

# --------------------------------------------------------------------------- #
# Paths & configuration
# --------------------------------------------------------------------------- #

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")
MODELS_DIR = os.path.join(BASE_DIR, "models")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
ENCODINGS_PATH = os.path.join(MODELS_DIR, "encodings.pkl")
DB_PATH = os.path.join(ATTENDANCE_DIR, "attendance.db")


@dataclass
class Config:
    """Central place for every tunable knob in the system."""

    camera_index: int = 0                 # webcam index (or a video file path)
    frame_width: int = 1280               # capture resolution
    frame_height: int = 720
    detection_confidence: float = 0.6     # MediaPipe min confidence
    recognition_tolerance: float = 0.50   # face_recognition distance threshold
    recognize_every_n_frames: int = 10    # re-run recognition per track every N frames
    downscale_for_recognition: float = 0.5  # speed-up: encode on a smaller frame
    max_track_age: int = 30               # frames a track survives without detection
    iou_match_threshold: float = 0.3      # tracker association threshold
    votes_to_confirm: int = 3             # consecutive identity votes before marking
    window_name: str = "Student Face Tracking & Attendance"

    # Colors (BGR)
    color_known: tuple = (80, 200, 120)
    color_unknown: tuple = (60, 60, 230)
    color_hud: tuple = (255, 255, 255)
    color_hud_bg: tuple = (30, 30, 30)


CONFIG = Config()


def ensure_dirs() -> None:
    """Create all runtime folders if they don't exist yet."""
    for path in (DATASET_DIR, ATTENDANCE_DIR, MODELS_DIR, LOGS_DIR):
        os.makedirs(path, exist_ok=True)


# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #

def get_logger(name: str) -> logging.Logger:
    """Return a logger that writes both to console and logs/system.log."""
    ensure_dirs()
    logger = logging.getLogger(name)
    if logger.handlers:                       # already configured
        return logger

    logger.setLevel(logging.INFO)
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(os.path.join(LOGS_DIR, "system.log"))
    file_handler.setFormatter(fmt)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(fmt)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger


# --------------------------------------------------------------------------- #
# FPS counter
# --------------------------------------------------------------------------- #

@dataclass
class FPSCounter:
    """Exponentially-smoothed FPS estimate — stable enough to display."""

    smoothing: float = 0.9
    _last: float = field(default_factory=time.perf_counter)
    _fps: float = 0.0

    def tick(self) -> float:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            instant = 1.0 / dt
            self._fps = (
                instant if self._fps == 0
                else self.smoothing * self._fps + (1 - self.smoothing) * instant
            )
        return self._fps


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #

def draw_face_box(frame, box, label: str, known: bool, track_id: int) -> None:
    """Draw a bounding box with the student's name above the face."""
    x1, y1, x2, y2 = box
    color = CONFIG.color_known if known else CONFIG.color_unknown
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    text = f"{label}  [#{track_id}]"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    ty = max(y1 - 8, th + 8)
    cv2.rectangle(frame, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
    cv2.putText(frame, text, (x1 + 4, ty), cv2.FONT_HERSHEY_SIMPLEX,
                0.6, (255, 255, 255), 2, cv2.LINE_AA)


def draw_hud(frame, fps: float, n_faces: int, n_present: int) -> None:
    """Top-left overlay: FPS, date, time, live face count, marked-present count."""
    now = datetime.now()
    lines = [
        f"FPS: {fps:5.1f}",
        now.strftime("%A, %d %b %Y"),
        now.strftime("%H:%M:%S"),
        f"Faces on screen: {n_faces}",
        f"Marked present today: {n_present}",
    ]
    x, y = 12, 28
    for line in lines:
        (tw, th), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x - 6, y - th - 6), (x + tw + 6, y + 6),
                      CONFIG.color_hud_bg, -1)
        cv2.putText(frame, line, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, CONFIG.color_hud, 2, cv2.LINE_AA)
        y += th + 16


def iou(box_a, box_b) -> float:
    """Intersection-over-Union of two (x1, y1, x2, y2) boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / float(area_a + area_b - inter)
