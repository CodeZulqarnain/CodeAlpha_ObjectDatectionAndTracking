# 🎯 AI Object Detection & Tracking Lab

> **Real-time multi-object detection and tracking using YOLO11, SORT, Deep SORT, BoT-SORT, and ByteTrack**

Developed by **Zulqarnain Mohi Ud Din** as part of an internship at **CodeAlpha**.

---

## 📋 Project Overview

This project implements a complete **real-time Object Detection and Tracking System** with the following capabilities:

- 🔍 **Object Detection** using pre-trained YOLO11 / YOLOv8 neural networks
- 🏃 **Multi-Object Tracking** with 4 tracking algorithms: Custom SORT, Deep SORT, BoT-SORT, ByteTrack
- 📹 **Dual-Mode Operation**: Streamlit Web Dashboard (video files) + local OpenCV webcam
- 📊 **Live Analytics**: Real-time FPS, active/cumulative track counts, Plotly charts
- 💾 **Export**: Download the processed tracking video directly from the dashboard

---

## 📁 Project Structure

```
CodeAlpha_ObjectTrackingApp/
│
├── app.py               # 🌐 Main Streamlit web dashboard
├── webcam_demo.py       # 📹 Standalone high-speed webcam tracker
├── sort.py              # ⚙️  Custom SORT tracker (Kalman + Hungarian)
├── tracker_utils.py     # 🎨 Visual utilities (boxes, trails, HUD)
├── requirements.txt     # 📦 Python dependencies
├── venv/                # 🐍 Isolated Python virtual environment
└── README.md            # 📖 This file
```

---

## 🧠 Tracking Algorithms

| Algorithm | Description | Speed | Accuracy |
|-----------|-------------|-------|----------|
| **Custom SORT** | Kalman Filter + Hungarian Assignment | ⚡ Very Fast | Good |
| **Deep SORT** | SORT + HOG Appearance Re-ID Features | ⚡ Fast | Better (re-identification) |
| **YOLO BoT-SORT** | YOLO built-in, Re-ID + camera motion | 🔶 Medium | Excellent |
| **YOLO ByteTrack** | YOLO built-in, low-score detection recovery | 🔶 Medium | Excellent |

### How Custom SORT Works
1. **Kalman Filter** predicts the position of each tracked bounding box across frames
2. **IoU Matrix** computes the Intersection over Union between predicted boxes and new detections  
3. **Hungarian Algorithm** (`scipy.optimize.linear_sum_assignment`) finds the globally optimal matching
4. **Track Management** spawns new tracks for unmatched detections, prunes tracks that disappear for `max_age` frames

### How Deep SORT Extends SORT
Deep SORT adds an **appearance descriptor** (HOG histogram feature) extracted from the bounding box crop. This allows the tracker to re-identify objects after short occlusions even when their IoU is low, resulting in more stable Track IDs over time.

---

## 🚀 How to Run

### Prerequisites
- Python 3.9–3.11
- Windows / Linux / macOS
- Webcam (optional, only for webcam mode)

### Step 1 — Clone / Navigate to project folder

```bash
cd "e:\CodeAlpha-AI\CodeAlpha_ObjectTrackingApp"
```

### Step 2 — Activate the Virtual Environment

**Windows PowerShell:**
```powershell
venv\Scripts\Activate.ps1
```

**Windows CMD:**
```cmd
venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
source venv/bin/activate
```

### Step 3 — Install Dependencies (first time only)

```bash
pip install -r requirements.txt
```

### Step 4 — Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

The app opens automatically in your browser at **http://localhost:8501**

---

## 📹 Using the Video Processing Tab

1. **Upload a video** (MP4, AVI, MOV, MKV) using the file uploader
   - Or click **"Download Sample Video"** to grab a free traffic clip to test with
2. **Configure** the sidebar settings:
   - Choose a tracking engine (Custom SORT, Deep SORT, BoT-SORT, ByteTrack)
   - Select a YOLO model (YOLO11 Nano is fastest on CPU)
   - Adjust Confidence and IoU thresholds
   - Optionally filter by specific object classes (Person, Car, etc.)
3. Click **"⚡ Start Detection & Tracking"**
4. Watch the live stream with neon bounding boxes, trajectory trails, and real-time charts
5. Click **"💾 Download MP4"** once processing finishes to save the annotated video

---

## 🎥 Using the Live Webcam Tracker

### Option A — One-Click Launch (from Dashboard)
1. Go to the **"📹 Live Webcam Tracker"** tab in the Streamlit app
2. Click **"🎥 Launch Webcam Tracker Window"**
3. A new console window will open running the OpenCV tracker

### Option B — Manual Launch (Recommended)
Open a terminal with the virtual environment active and run:

```bash
python webcam_demo.py
```

### Webcam Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit and close the webcam window |
| `t` | Toggle trajectory trail lines On/Off |
| `l` | Toggle class labels & confidence scores |
| `s` | Switch tracker algorithm (SORT → BoT-SORT → ByteTrack) |
| `c` | Reset statistics (total count, track history) |

---

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| `streamlit` | ≥1.30 | Web dashboard UI |
| `ultralytics` | ≥8.1 | YOLO11/v8 detection + built-in trackers |
| `opencv-python` | ≥4.8 | Video capture, drawing, image processing |
| `numpy` | ≥1.24 | Array operations |
| `scipy` | ≥1.10 | Hungarian algorithm for SORT matching |
| `pandas` | ≥2.0 | Telemetry data management |
| `plotly` | ≥5.15 | Interactive real-time analytics charts |

---

## 🔧 Configuration Tips

| Use Case | Recommended Settings |
|----------|---------------------|
| Real-time webcam (CPU) | YOLO11 Nano, Custom SORT, Confidence 0.35 |
| High accuracy video | YOLO11 Small, BoT-SORT, Confidence 0.40 |
| Crowded scenes | Deep SORT, lower IoU threshold (0.25) |
| Long occlusion recovery | Deep SORT, max_age=30 |
| Counting unique objects | Any tracker, note "Total Unique" counter |

---

## ⚠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| Webcam window doesn't appear | Run `python webcam_demo.py` manually in terminal |
| Camera not detected | Ensure no other app uses the webcam; try index 1 in `webcam_demo.py` |
| YOLO model download fails | Check internet connection; models auto-download (~6MB for Nano) |
| Out of memory | Use YOLO11 Nano or reduce video resolution |
| Low FPS | Increase confidence threshold (fewer detections = faster) |

---

## 📊 Sample Output

- **Bounding Boxes**: Neon-colored, rounded-corner boxes with semi-transparent fill
- **Track IDs**: Each unique object gets a persistent ID displayed above its box
- **Trajectory Trails**: Fading color-coded paths tracing each object's recent movement
- **HUD Overlay** (webcam mode): Top banner showing FPS, active objects, total tracked, and active engine

---

## 👨‍💻 Author

**Zulqarnain Mohi Ud Din**  
Artificial Intelligence Intern at **CodeAlpha**

> *"Built as Task 4 of the CodeAlpha AI Internship program — implementing real-time object detection and multi-target tracking using state-of-the-art deep learning models."*

---

*© 2026 — CodeAlpha Internship Project*
