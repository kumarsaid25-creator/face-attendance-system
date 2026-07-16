"""
tracker.py
----------
Assigns a stable, unique ID to every detected face across frames.

Two backends:

1. DeepSORT (via the `deep-sort-realtime` package) — appearance + motion
   based tracking, most robust when faces cross paths. Used automatically
   if installed.
2. Built-in IOU/centroid tracker — zero extra dependencies, plenty for a
   fixed classroom camera. Used as the fallback.

Public API:
    tracker = FaceTracker()
    tracks = tracker.update(boxes, frame)
    # tracks -> list[Track]; each Track has .track_id and .box
"""

from __future__ import annotations

from dataclasses import dataclass, field

from utils import CONFIG, get_logger, iou

log = get_logger("tracker")

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort
    _HAS_DEEPSORT = True
except ImportError:                       # pragma: no cover
    _HAS_DEEPSORT = False


@dataclass
class Track:
    """A single tracked face."""

    track_id: int
    box: tuple[int, int, int, int]
    misses: int = 0                      # frames since last matched detection
    name: str = "Unknown"                # cached identity from recognizer
    name_votes: dict = field(default_factory=dict)  # identity vote counts
    marked: bool = False                 # attendance already written this run

    def vote(self, name: str, required: int) -> str:
        """
        Accumulate identity votes so a single noisy recognition
        can't mislabel a track. Returns the current consensus name.
        """
        self.name_votes[name] = self.name_votes.get(name, 0) + 1
        best, count = max(self.name_votes.items(), key=lambda kv: kv[1])
        if count >= required:
            self.name = best
        return self.name


# --------------------------------------------------------------------------- #
# Built-in IOU tracker
# --------------------------------------------------------------------------- #

class IOUTracker:
    """Greedy IOU-matching tracker — simple, fast, dependency-free."""

    def __init__(self):
        self._next_id = 1
        self.tracks: list[Track] = []

    def update(self, boxes) -> list[Track]:
        # 1. Score every (track, detection) pair by IOU.
        pairs = []
        for t_idx, track in enumerate(self.tracks):
            for b_idx, box in enumerate(boxes):
                score = iou(track.box, box)
                if score >= CONFIG.iou_match_threshold:
                    pairs.append((score, t_idx, b_idx))
        pairs.sort(reverse=True)          # best matches first

        matched_tracks, matched_boxes = set(), set()
        # 2. Greedy assignment.
        for score, t_idx, b_idx in pairs:
            if t_idx in matched_tracks or b_idx in matched_boxes:
                continue
            self.tracks[t_idx].box = boxes[b_idx]
            self.tracks[t_idx].misses = 0
            matched_tracks.add(t_idx)
            matched_boxes.add(b_idx)

        # 3. Age unmatched tracks, drop the stale ones.
        for t_idx, track in enumerate(self.tracks):
            if t_idx not in matched_tracks:
                track.misses += 1
        self.tracks = [t for t in self.tracks if t.misses <= CONFIG.max_track_age]

        # 4. New tracks for unmatched detections.
        for b_idx, box in enumerate(boxes):
            if b_idx not in matched_boxes:
                self.tracks.append(Track(track_id=self._next_id, box=box))
                self._next_id += 1

        # Only return tracks that were seen this frame.
        return [t for t in self.tracks if t.misses == 0]


# --------------------------------------------------------------------------- #
# DeepSORT wrapper (same interface)
# --------------------------------------------------------------------------- #

class DeepSortTracker:
    """Thin adapter so DeepSORT exposes the same .update() as IOUTracker."""

    def __init__(self):
        self._ds = DeepSort(max_age=CONFIG.max_track_age, n_init=2)
        self._meta: dict[int, Track] = {}   # persistent Track objects by ID

    def update(self, boxes, frame=None) -> list[Track]:
        detections = [
            ([x1, y1, x2 - x1, y2 - y1], 0.9, "face")
            for (x1, y1, x2, y2) in boxes
        ]
        ds_tracks = self._ds.update_tracks(detections, frame=frame)

        out = []
        for t in ds_tracks:
            if not t.is_confirmed():
                continue
            tid = int(t.track_id)
            l, tp, r, b = map(int, t.to_ltrb())
            meta = self._meta.setdefault(tid, Track(track_id=tid, box=(l, tp, r, b)))
            meta.box = (l, tp, r, b)
            out.append(meta)

        # Garbage-collect metadata for dead tracks.
        alive = {int(t.track_id) for t in ds_tracks}
        self._meta = {k: v for k, v in self._meta.items() if k in alive}
        return out


# --------------------------------------------------------------------------- #
# Factory
# --------------------------------------------------------------------------- #

class FaceTracker:
    """Picks the best available backend and forwards update() calls."""

    def __init__(self, prefer_deepsort: bool = True):
        if prefer_deepsort and _HAS_DEEPSORT:
            self._impl = DeepSortTracker()
            self.backend = "deepsort"
        else:
            self._impl = IOUTracker()
            self.backend = "iou"
        log.info("FaceTracker initialised (backend=%s)", self.backend)

    def update(self, boxes, frame=None) -> list[Track]:
        if self.backend == "deepsort":
            return self._impl.update(boxes, frame)
        return self._impl.update(boxes)
