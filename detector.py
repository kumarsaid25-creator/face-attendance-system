"""
detector.py
-----------
Real-time face detection.

Primary backend : MediaPipe Face Detection (fast, CPU-friendly, multi-face).
Fallback backend: OpenCV Haar cascade (used automatically if MediaPipe
                  isn't installed, e.g. on unsupported Python versions).

Public API:
    detector = FaceDetector()
    boxes = detector.detect(frame_bgr)   # -> list[(x1, y1, x2, y2)]
"""

from __future__ import annotations

import cv2

from utils import CONFIG, get_logger

log = get_logger("detector")

try:
    import mediapipe as mp
    _HAS_MEDIAPIPE = True
except ImportError:                      # pragma: no cover
    _HAS_MEDIAPIPE = False
    log.warning("MediaPipe not available — falling back to Haar cascade.")


class FaceDetector:
    """Detects all faces in a BGR frame and returns pixel bounding boxes."""

    def __init__(self, min_confidence: float | None = None):
        self.min_confidence = min_confidence or CONFIG.detection_confidence

        if _HAS_MEDIAPIPE:
            # model_selection=1 → full-range model, better for classroom
            # distances (up to ~5 m). Use 0 for close-up webcam only.
            self._mp = mp.solutions.face_detection.FaceDetection(
                model_selection=1,
                min_detection_confidence=self.min_confidence,
            )
            self.backend = "mediapipe"
        else:
            cascade_path = (
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self._haar = cv2.CascadeClassifier(cascade_path)
            self.backend = "haar"

        log.info("FaceDetector initialised (backend=%s)", self.backend)

    # ------------------------------------------------------------------ #

    def detect(self, frame) -> list[tuple[int, int, int, int]]:
        """Return a list of (x1, y1, x2, y2) boxes clipped to the frame."""
        if self.backend == "mediapipe":
            return self._detect_mediapipe(frame)
        return self._detect_haar(frame)

    # ------------------------------------------------------------------ #

    def _detect_mediapipe(self, frame):
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = self._mp.process(rgb)

        boxes = []
        if result.detections:
            for det in result.detections:
                rel = det.location_data.relative_bounding_box
                x1 = int(rel.xmin * w)
                y1 = int(rel.ymin * h)
                x2 = int((rel.xmin + rel.width) * w)
                y2 = int((rel.ymin + rel.height) * h)
                # Clip to frame bounds and drop degenerate boxes.
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w - 1, x2), min(h - 1, y2)
                if x2 - x1 > 10 and y2 - y1 > 10:
                    boxes.append((x1, y1, x2, y2))
        return boxes

    def _detect_haar(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=6, minSize=(40, 40)
        )
        return [(x, y, x + fw, y + fh) for (x, y, fw, fh) in faces]

    def close(self) -> None:
        if self.backend == "mediapipe":
            self._mp.close()
