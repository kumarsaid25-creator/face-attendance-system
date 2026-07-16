# AI Student Face Tracking & Attendance System

Real-time, webcam-based attendance: detects every face in the frame
(MediaPipe), tracks each one with a stable ID (DeepSORT or a built-in IOU
tracker), recognises registered students (`face_recognition` / dlib), and
marks attendance **once per day** to both CSV and SQLite — with a dark-themed
Flask admin dashboard, charts, and Excel export on top.

---

## 1. Folder structure

```
Student-Face-Tracking/
│── dataset/            # student photos (one folder OR one image per student)
│── attendance/         # daily CSVs + attendance.db (SQLite)
│── models/             # cached face encodings (encodings.pkl)
│── logs/               # system.log
│── app.py              # main real-time application
│── detector.py         # MediaPipe face detection (Haar fallback)
│── tracker.py          # DeepSORT wrapper + built-in IOU tracker
│── recognizer.py       # face_recognition encodings + identification
│── attendance.py       # CSV + SQLite attendance manager
│── dashboard.py        # Flask admin dashboard (dark UI, charts, Excel)
│── utils.py            # config, logging, FPS, drawing helpers
│── requirements.txt
└── README.md
```

## 2. How the pipeline works

```
webcam frame
   │
   ▼
detector.py    → bounding boxes for every face (MediaPipe, model_selection=1)
   │
   ▼
tracker.py     → stable ID per face across frames (DeepSORT or IOU tracker)
   │
   ▼
recognizer.py  → identity per track, throttled (every N frames) + voting
   │              so one noisy frame can't mislabel a student
   ▼
attendance.py  → mark once per (name, date); UNIQUE constraint in SQLite
   │              + append to attendance/attendance_YYYY-MM-DD.csv
   ▼
utils.py       → draw name above face, FPS, date/time, live counts
```

Performance tricks (why it stays real-time):
- Detection runs every frame (MediaPipe is fast), but heavyweight
  **recognition only runs every `recognize_every_n_frames`** per track and
  on a **downscaled frame** (`downscale_for_recognition = 0.5`).
- Encodings are **cached** in `models/encodings.pkl` — instant startup.
- Identity **voting** (`votes_to_confirm = 3`) prevents flicker/mislabels.

All knobs live in the `Config` dataclass in `utils.py`.

---

## 3. Installation — step by step

### Step 0 — prerequisites
- Python **3.12+** (`python --version`)
- A webcam
- **CMake + a C++ compiler** (only needed to build `dlib`, which
  `face_recognition` depends on):
  - **Windows:** install [CMake](https://cmake.org/download/) and
    "Desktop development with C++" from Visual Studio Build Tools.
    (Easier alternative: `pip install dlib-bin` before the requirements.)
  - **Ubuntu/Debian:** `sudo apt install build-essential cmake libopenblas-dev liblapack-dev`
  - **macOS:** `xcode-select --install && brew install cmake`

### Step 1 — get the code
```bash
cd Student-Face-Tracking
```

### Step 2 — create a virtual environment
```bash
python -m venv .venv

# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### Step 3 — install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **dlib fails to build?**
> - Windows: `pip install dlib-bin` first, then re-run the requirements.
> - Any OS: `conda install -c conda-forge dlib` inside a conda env also works.
>
> **Python 3.12 note:** `face_recognition_models` is installed from GitHub
> (already handled in `requirements.txt`) because the PyPI release predates
> newer pip packaging rules.

### Step 4 — register students (sample dataset)
Create one folder per student inside `dataset/` with 1–5 clear, front-facing
photos each (more photos = more robust recognition):

```
dataset/
├── Alice_Smith/
│   ├── 1.jpg
│   └── 2.jpg
└── Bob_Jones/
    └── front.jpg
```

Underscores become spaces on screen (`Alice_Smith` → "Alice Smith").
Flat files also work: `dataset/Alice_Smith.jpg`.

### Step 5 — run it
```bash
python app.py
```
First run builds and caches the encodings. A window opens showing boxes,
names above faces, FPS, date/time, faces on screen, and how many students
are marked present.

**Keys:** `q` / `Esc` quit · `r` rebuild encodings after adding students.

**Options:**
```bash
python app.py --camera 1          # different webcam
python app.py --video class.mp4   # run on a recorded video
python app.py --no-deepsort       # force the lightweight IOU tracker
```

### Step 6 — admin dashboard (optional)
```bash
python dashboard.py
```
Open http://127.0.0.1:5000 — today's list, 30-day chart under **Reports**,
and one-click **Excel export** (all records or a single day).

---

## 4. Where attendance is stored

| Store | Location | Notes |
|---|---|---|
| CSV | `attendance/attendance_YYYY-MM-DD.csv` | Name, Date, Time, Status |
| SQLite | `attendance/attendance.db` | `UNIQUE(name, date)` enforces once-per-day |
| Excel | via dashboard `/export` | generated on demand |
| Logs | `logs/system.log` | every mark + system events |

---

## 5. Testing instructions

1. **Detection:** run `python app.py` with an empty `dataset/`. Your face
   should get a red "Unknown" box with a track ID. Count updates as people
   enter/leave frame.
2. **Tracking:** move around; the `[#ID]` should stay the same. Briefly
   cover your face — the ID should survive short occlusions.
3. **Recognition:** add your photos to `dataset/Your_Name/`, press `r`
   (or restart). The box turns green with your name.
4. **Once-per-day:** watch the console — "ATTENDANCE MARKED" appears once.
   Leave and re-enter the frame: no duplicate row in the CSV or DB.
5. **Unknown handling:** a person not in `dataset/` stays red "Unknown"
   and is never written to attendance.
6. **Dashboard:** run `dashboard.py`, verify today's row, the chart, and
   that the downloaded `.xlsx` opens in Excel.
7. **Midnight rollover:** (optional) change your system date — the present
   list resets and the same student can be marked again for the new date.

---

## 6. Tuning

Edit `Config` in `utils.py`:

| Setting | Default | Effect |
|---|---|---|
| `recognition_tolerance` | 0.50 | lower = stricter matching, fewer false positives |
| `recognize_every_n_frames` | 10 | higher = faster, slower to (re)identify |
| `downscale_for_recognition` | 0.5 | lower = faster, less accurate at distance |
| `votes_to_confirm` | 3 | higher = more certain before marking |
| `detection_confidence` | 0.6 | MediaPipe detector threshold |

---

## 7. Future improvements

- Swap dlib for **InsightFace / ArcFace** embeddings (better accuracy,
  GPU-friendly, more robust to angle/lighting).
- **Liveness / anti-spoofing** so a printed photo can't mark attendance.
- Camera **RTSP support** for classroom IP cameras and multi-camera fusion.
- **Check-out tracking** (first-seen / last-seen) and late-arrival status.
- Role-based **login for the dashboard** + student self-enrolment page.
- Dockerfile + docker-compose for one-command deployment.
- Push notifications (email/Slack) when attendance closes.
- Model quantisation / ONNX export for Raspberry Pi deployment.

## 8. Privacy note

Face data is biometric data. Get explicit consent from students (or
guardians), store the `dataset/` and `attendance/` folders securely, and
check the regulations that apply to your institution (e.g. FERPA, GDPR)
before deploying beyond a demo.
