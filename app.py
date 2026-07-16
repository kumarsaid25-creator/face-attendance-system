"""
app.py
------
Main real-time application. Wires together:

    webcam → FaceDetector → FaceTracker → FaceRecognizer → AttendanceManager

Pipeline per frame
------------------
1. Grab a frame from the webcam.
2. Detect all faces (MediaPipe).
3. Update the tracker so every face keeps a stable ID.
4. Every N frames per track (or until identified), run face_recognition
   on that track's crop and VOTE on the identity — one noisy frame can't
   mislabel a student.
5. Once a track has a confirmed identity, mark attendance (once per day).
6. Draw boxes, names, FPS, date/time and the live student count.

Keys
----
    q / ESC — quit
    r       — rebuild the encoding database (after adding new students)

Run:
    python app.py            # default webcam
    python app.py --camera 1 # a different camera index
    python app.py --video path/to/file.mp4
"""

from __future__ import annotations

import argparse
import sys

import cv2

from attendance import AttendanceManager
from detector import FaceDetector
from recognizer import FaceRecognizer
from tracker import FaceTracker
from utils import CONFIG, FPSCounter, draw_face_box, draw_hud, ensure_dirs, get_logger

log = get_logger("app")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AI Student Face Tracking & Attendance System"
    )
    parser.add_argument("--camera", type=int, default=CONFIG.camera_index,
                        help="Webcam index (default 0).")
    parser.add_argument("--video", type=str, default=None,
                        help="Optional video file instead of a webcam.")
    parser.add_argument("--no-deepsort", action="store_true",
                        help="Force the built-in IOU tracker.")
    return parser.parse_args()


def open_capture(args) -> cv2.VideoCapture:
    source = args.video if args.video else args.camera
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CONFIG.frame_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CONFIG.frame_height)
    if not cap.isOpened():
        log.error("Could not open video source %r.", source)
        sys.exit(1)
    return cap


def main() -> None:
    ensure_dirs()
    args = parse_args()

    detector = FaceDetector()
    tracker = FaceTracker(prefer_deepsort=not args.no_deepsort)
    recognizer = FaceRecognizer()
    attendance = AttendanceManager()

    cap = open_capture(args)
    fps_counter = FPSCounter()
    frame_index = 0

    log.info("System running — press 'q' to quit, 'r' to rebuild encodings.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                log.info("Video source ended.")
                break
            frame_index += 1

            # 1–2. Detect faces.
            boxes = detector.detect(frame)

            # 3. Track them (stable IDs across frames).
            tracks = tracker.update(boxes, frame)

            # 4. Recognise — throttled per track for real-time performance.
            for track in tracks:
                needs_id = (
                    track.name == "Unknown"
                    or frame_index % CONFIG.recognize_every_n_frames == 0
                )
                if needs_id:
                    name = recognizer.identify_downscaled(frame, track.box)
                    if name != "Unknown":
                        track.vote(name, CONFIG.votes_to_confirm)

                # 5. Mark attendance once identity is confirmed.
                if track.name != "Unknown" and not track.marked:
                    attendance.mark(track.name)
                    track.marked = True

                # 6. Draw the face box with the name above it.
                draw_face_box(
                    frame, track.box, track.name,
                    known=track.name != "Unknown",
                    track_id=track.track_id,
                )

            # HUD: FPS, date, time, live counts.
            draw_hud(
                frame,
                fps=fps_counter.tick(),
                n_faces=len(tracks),
                n_present=len(attendance.present_today()),
            )

            cv2.imshow(CONFIG.window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):          # q or ESC
                break
            if key == ord("r"):
                log.info("Rebuilding encodings on user request…")
                recognizer.build_encodings()

    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()
        attendance.close()
        log.info("Shutdown complete. Present today: %s",
                 sorted(attendance._present_cache) or "nobody")


if __name__ == "__main__":
    main()
