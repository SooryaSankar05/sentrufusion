# SentriFusion — Face Recognition & Threat Detection

A real-time face recognition system built with Streamlit and OpenCV. The application detects authorized and unauthorized persons via webcam, logs unauthorized events with snapshots and audio, and displays results in an interactive dashboard.

## Project Description

SentriFusion combines live video face recognition with audio capture to monitor physical environments. Authorized individuals are identified using pre-trained face encodings, while unknown faces trigger automatic logging: a snapshot is saved, audio is recorded, and the event is written to an Excel attendance log.

The repository also includes optional PyTorch modules (`Model.py`, `Dataset.py`) for DeePixBiS anti-spoofing research, which are not wired into the main Streamlit application.

## Features

- **Live webcam face detection** using the `face_recognition` library
- **Authorized vs. unauthorized classification** against a trained encoding database
- **Automatic event logging** for unauthorized detections (image + audio + Excel record)
- **Interactive Streamlit dashboard** with Home, Detection, and Results views
- **Offline model training** from a local image dataset
- **Configurable paths** resolved relative to the project root

## Technology Stack

| Component | Technology |
|-----------|------------|
| Web UI | Streamlit |
| Computer Vision | OpenCV, face_recognition, imutils |
| Data Storage | pandas, openpyxl (Excel) |
| Audio Capture | sounddevice, scipy |
| Deep Learning (optional) | PyTorch, torchvision |
| Language | Python 3.10+ |

## Folder Structure

```
.
├── app.py                              # Main Streamlit application
├── train_model.py                      # Face encoding training script
├── Model.py                            # DeePixBiS model (optional / research)
├── Dataset.py                          # PixWise dataset loader (optional)
├── requirements.txt                    # Python dependencies
├── encodings.pickle                    # Trained face encodings (generated)
├── records.xlsx                        # Event log (generated at runtime)
├── run.txt                             # Quick-start command reference
├── haarcascade_frontalface_default.xml # Haar cascade classifier asset
├── Classifiers/
│   └── haarface.xml                    # Additional Haar cascade asset
├── dataset/                            # Training images (created by user)
│   └── <PersonName>/
│       ├── 01.jpg
│       └── 02.jpg
└── output/                             # Snapshots and audio (auto-created)
    ├── unknown_YYYYMMDD_HHMMSS.jpg
    └── unknown_YYYYMMDD_HHMMSS.wav
```

## Installation Guide

### Prerequisites

- Python 3.10 or newer
- A working webcam (for live detection)
- A microphone (for unauthorized-event audio capture)
- CMake and a C++ build toolchain (required to install `dlib` / `face_recognition` on Windows)

### Required Dependencies

All dependencies are listed in `requirements.txt`:

```
streamlit, opencv-python, face-recognition, imutils, numpy, pandas,
openpyxl, sounddevice, scipy, Pillow, torch, torchvision
```

### How to Create a Virtual Environment

**Windows (PowerShell):**

```powershell
cd "C:\Source code"
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**Linux / macOS:**

```bash
cd /path/to/project
python3 -m venv venv
source venv/bin/activate
```

### How to Install Requirements

With your virtual environment activated:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note:** On Windows, if `face-recognition` fails to install, install [CMake](https://cmake.org/download/) and Visual Studio Build Tools, then retry `pip install face-recognition`.

---

## How to Collect Dataset Images

The training script reads images from the `dataset/` folder. Each authorized person must have their own subfolder.

### Where Images Should Be Stored

```
dataset/
└── <PersonName>/
    ├── 01.jpg
    ├── 02.jpg
    └── ...
```

### Required Folder Structure

| Rule | Description |
|------|-------------|
| Root folder | `dataset/` at the project root (same level as `train_model.py`) |
| Person folder | One subfolder per person, e.g. `dataset/John_Doe/` |
| Image files | Place `.jpg`, `.jpeg`, or `.png` files inside each person's folder |

### Naming Conventions

- **Folder name** = person identity label shown during detection (e.g. `RAGHUL 42614105`)
- **Image filenames** = any descriptive name (`01.jpg`, `02.jpg`, `photo_front.png`)
- Use **clear, front-facing photos** with good lighting
- Include **multiple images per person** (5–20 recommended) for better accuracy
- Avoid group photos; each image should contain **one face**

### Tips for Quality Encodings

1. Capture varied angles and expressions per person.
2. Use consistent lighting where possible.
3. Ensure the face occupies a reasonable portion of the frame.
4. Remove blurry or heavily occluded images before training.

---

## How to Train the Face Recognition Model

### Command to Run `train_model.py`

From the project root with your virtual environment activated:

```bash
python train_model.py
```

### What Files Are Generated

| File | Description |
|------|-------------|
| `encodings.pickle` | Serialized dictionary containing face encodings and person names |

### Where Encodings Are Stored

Encodings are saved to:

```
<project_root>/encodings.pickle
```

The file structure is:

```python
{
    "encodings": [<128-dim vectors>],
    "name": ["PersonName", "PersonName", ...]
}
```

### Training Output Example

```
[INFO] Processing 2 image(s)...
[INFO] Processing image 1/2: ...\dataset\RAGHUL 42614105\01.jpg
[INFO] Processing image 2/2: ...\dataset\RAGHUL 42614105\02.jpg
[INFO] Saved 2 encoding(s) for 1 unique person(s) to encodings.pickle
```

Re-run `python train_model.py` whenever you add or remove people from the dataset.

---

## How to Run the Main Application

### Command to Run `app.py`

```bash
streamlit run app.py
```

Or use the shortcut in `run.txt`:

```bash
streamlit run app.py
```

The app opens in your browser (default: `http://localhost:8501`).

### Expected Workflow

1. **Train the model** — run `python train_model.py` so `encodings.pickle` exists.
2. **Launch the app** — run `streamlit run app.py`.
3. **Open Detection** — select **Detection** from the sidebar.
4. **Start Camera** — click **Start Camera** to begin live recognition.
5. **Monitor results** — authorized faces show a green box; unknown faces show red.
6. **Review logs** — select **Results** to view the Excel log, snapshots, and audio.

### Attendance Recording Process

When an **unauthorized** (unknown) face is detected:

1. A warning is displayed in the UI.
2. A snapshot is saved to `output/unknown_<timestamp>.jpg`.
3. A 10-second audio clip is recorded to `output/unknown_<timestamp>.wav`.
4. A row is appended to `records.xlsx` with:
   - Serial number (`s.no`)
   - Status (`Unauthorized`)
   - Date and time
   - Paths to the image and audio files

Authorized detections are shown in the UI but are **not** written to `records.xlsx` (same behavior as before).

---

## Explanation of Important Files

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI, live detection loop, logging, and results viewer |
| `train_model.py` | Scans `dataset/`, extracts face encodings, writes `encodings.pickle` |
| `encodings.pickle` | Binary store of known face vectors and labels (required to run the app) |
| `records.xlsx` | Excel log of unauthorized detection events |
| `output/` | Directory for captured snapshots and audio clips |
| `Model.py` | DeePixBiS PyTorch architecture (not used by the Streamlit app) |
| `Dataset.py` | CSV-based image loader for anti-spoofing experiments |
| `Classifiers/haarface.xml` | Haar cascade XML asset (available for future CV pipelines) |
| `haarcascade_frontalface_default.xml` | Standard OpenCV frontal-face cascade asset |

---

## Troubleshooting

### `Encodings file not found`

**Cause:** `encodings.pickle` does not exist.  
**Fix:** Collect dataset images and run `python train_model.py`.

### `No face encodings were generated`

**Cause:** Images are missing, unreadable, or contain no detectable face.  
**Fix:** Verify images in `dataset/<PersonName>/` are clear, front-facing, and contain a single face.

### `Unable to open camera`

**Cause:** Webcam not connected, in use by another app, or wrong device index.  
**Fix:** Close other camera apps, check permissions, and ensure a camera is available.

### `Audio recording failed`

**Cause:** No microphone or missing audio drivers.  
**Fix:** Connect a microphone, check system audio settings, and ensure `sounddevice` is installed.

### `face_recognition` install fails on Windows

**Cause:** Missing CMake or C++ build tools needed for `dlib`.  
**Fix:** Install CMake and Visual Studio Build Tools, then run `pip install face-recognition` again.

### `Could not read records file`

**Cause:** `records.xlsx` is open in Excel or corrupted.  
**Fix:** Close the file in other programs and retry.

### App runs but all faces show as "Unknown"

**Cause:** Stale encodings, poor training images, or tolerance mismatch.  
**Fix:** Retrain with more images per person and verify folder names match expected labels.

### Import errors when starting the app

**Cause:** Dependencies not installed in the active environment.  
**Fix:** Activate your virtual environment and run `pip install -r requirements.txt`.

---

## Future Improvements

- Add a dedicated dataset collection script with webcam capture
- Log authorized attendance events to `records.xlsx`
- Integrate DeePixBiS anti-spoofing (`Model.py`) into the detection pipeline
- Support multiple camera indices and configurable detection tolerance
- Add unit tests for training and record-append logic
- Migrate from deprecated Streamlit APIs (`use_column_width` → `use_container_width`)
- Add Docker support for reproducible deployments
- Implement cloud alert notifications described in the Home page

## License

This project is provided for educational and research purposes. Add your preferred license text here (e.g. MIT, Apache 2.0) before public distribution.
