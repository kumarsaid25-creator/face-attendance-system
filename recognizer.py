"""
recognizer.py
-------------
Recognises registered students using the `face_recognition` library
(dlib 128-d embeddings).

Dataset layout — one folder per student, any number of photos each:

    dataset/
    ├── Alice_Smith/
    │   ├── 1.jpg
    │   └── 2.jpg
    └── Bob_Jones/
        └── front.png

Flat files also work (dataset/Alice_Smith.jpg → name "Alice Smith").

Encodings are cached in models/encodings.pkl so startup is instant after
the first run. Delete the cache (or press 'r' in the app) after adding
new students.

Public API:
    rec = FaceRecognizer()
    rec.build_encodings()                # (re)build + cache
    name = rec.identify(frame_rgb, box)  # -> "Alice Smith" | "Unknown"
"""

from __future__ import annotations

import os
import pickle

import cv2
import face_recognition
import numpy as np

from utils import CONFIG, DATASET_DIR, ENCODINGS_PATH, ensure_dirs, get_logger

log = get_logger("recognizer")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class FaceRecognizer:
    """Loads/builds student encodings and identifies face crops."""

    def __init__(self):
        ensure_dirs()
        self.names: list[str] = []
        self.encodings: np.ndarray | None = None   # shape (N, 128)
        self._load_or_build()

    # ------------------------------------------------------------------ #
    # Encoding database
    # ------------------------------------------------------------------ #

    def _load_or_build(self) -> None:
        if os.path.exists(ENCODINGS_PATH):
            with open(ENCODINGS_PATH, "rb") as f:
                data = pickle.load(f)
            self.names = data["names"]
            self.encodings = np.asarray(data["encodings"])
            log.info("Loaded %d cached encodings for %d students.",
                     len(self.names), len(set(self.names)))
        else:
            self.build_encodings()

    def build_encodings(self) -> int:
        """Scan dataset/ and (re)build the encoding cache. Returns count."""
        names, encodings = [], []

        for entry in sorted(os.listdir(DATASET_DIR)):
            path = os.path.join(DATASET_DIR, entry)

            if os.path.isdir(path):                       # folder per student
                student = entry.replace("_", " ")
                images = [os.path.join(path, f) for f in sorted(os.listdir(path))
                          if os.path.splitext(f)[1].lower() in IMAGE_EXTS]
            elif os.path.splitext(entry)[1].lower() in IMAGE_EXTS:  # flat file
                student = os.path.splitext(entry)[0].replace("_", " ")
                images = [path]
            else:
                continue

            for img_path in images:
                image = face_recognition.load_image_file(img_path)
                found = face_recognition.face_encodings(image)
                if not found:
                    log.warning("No face found in %s — skipped.", img_path)
                    continue
                if len(found) > 1:
                    log.warning("%d faces in %s — using the first.",
                                len(found), img_path)
                names.append(student)
                encodings.append(found[0])
                log.info("Encoded %s (%s)", student, os.path.basename(img_path))

        self.names = names
        self.encodings = np.asarray(encodings) if encodings else None

        with open(ENCODINGS_PATH, "wb") as f:
            pickle.dump({"names": names, "encodings": encodings}, f)

        log.info("Encoding database built: %d encodings, %d students.",
                 len(names), len(set(names)))
        return len(names)

    # ------------------------------------------------------------------ #
    # Identification
    # ------------------------------------------------------------------ #

    def identify(self, frame_rgb: np.ndarray,
                 box: tuple[int, int, int, int]) -> str:
        """
        Identify the face inside `box` (x1, y1, x2, y2) on an RGB frame.
        Returns the student's name or "Unknown".
        """
        if self.encodings is None or len(self.encodings) == 0:
            return "Unknown"

        x1, y1, x2, y2 = box
        # face_recognition expects (top, right, bottom, left)
        location = [(y1, x2, y2, x1)]
        found = face_recognition.face_encodings(
            frame_rgb, known_face_locations=location, num_jitters=1
        )
        if not found:
            return "Unknown"

        distances = face_recognition.face_distance(self.encodings, found[0])
        best = int(np.argmin(distances))
        if distances[best] <= CONFIG.recognition_tolerance:
            return self.names[best]
        return "Unknown"

    def identify_downscaled(self, frame_bgr: np.ndarray,
                            box: tuple[int, int, int, int]) -> str:
        """
        Speed-optimised identify(): encodes on a downscaled copy of the
        frame (CONFIG.downscale_for_recognition), which is where most of
        the real-time performance comes from.
        """
        scale = CONFIG.downscale_for_recognition
        small = cv2.resize(frame_bgr, (0, 0), fx=scale, fy=scale)
        small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        scaled_box = tuple(int(v * scale) for v in box)
        return self.identify(small_rgb, scaled_box)
