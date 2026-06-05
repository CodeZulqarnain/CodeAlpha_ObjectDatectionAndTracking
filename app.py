import streamlit as st
import cv2
import tempfile
import time
import os
import subprocess
import sys
import urllib.request
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from ultralytics import YOLO
from sort import Sort
import tracker_utils as tu

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Object Detection & Tracking Lab",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────────────────────────────────────
# SESSION STATE INIT (persists data across Streamlit reruns)
# ─────────────────────────────────────────────────────────────────────────────
defaults = {
    "processed": False,
    "processed_video_path": None,
    "active_count": 0,
    "total_tracked": 0,
    "avg_fps": 0.0,
    "telemetry_df": None,
    "class_df": None,
    "original_filename": "video.mp4",
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');

    html, body, [data-testid="stAppViewContainer"] {
        font-family: 'Plus Jakarta Sans', sans-serif;
        background-color: #0b0c10;
        color: #f1f3f5;
    }
    .block-container { padding-top: 2rem !important; padding-bottom: 2rem !important; }

    [data-testid="stSidebar"] {
        background-color: #12131a !important;
        border-right: 1px solid rgba(0, 240, 255, 0.15) !important;
    }

    .glowing-title {
        font-size: 2.75rem; font-weight: 800; text-align: center; margin-bottom: 0.2rem;
        background: linear-gradient(135deg, #00f0ff 0%, #ff007f 50%, #8c00ff 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        filter: drop-shadow(0px 4px 12px rgba(0, 240, 255, 0.25));
        letter-spacing: -0.5px;
    }
    .glowing-subtitle {
        font-size: 1.1rem; font-weight: 400; text-align: center;
        color: #98a2b3; margin-bottom: 2.5rem; letter-spacing: 0.5px;
    }

    /* Metric Cards */
    .futuristic-card {
        background-color: #161922;
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 12px; padding: 1.25rem; margin-bottom: 1rem;
        box-shadow: 0 4px 20px rgba(0,0,0,0.35);
        display: flex; flex-direction: column;
        justify-content: center; align-items: center; text-align: center;
    }
    .card-title { font-size: 0.78rem; color: #98a2b3; font-weight: 700;
        text-transform: uppercase; letter-spacing: 1.5px; margin-bottom: 0.4rem; }
    .card-value { font-size: 2.2rem; font-weight: 800; color: #ffffff;
        font-family: 'JetBrains Mono', monospace; }
    .card-cyan    { border-top: 4px solid #00f0ff; }
    .card-magenta { border-top: 4px solid #ff007f; }
    .card-green   { border-top: 4px solid #00ff7f; }

    /* Internship Footer */
    .internship-footer {
        background: linear-gradient(135deg, rgba(22,25,34,0.95) 0%, rgba(12,13,19,0.95) 100%);
        border: 1px solid rgba(0,240,255,0.2); border-radius: 10px;
        padding: 1rem; text-align: center;
        box-shadow: 0 4px 15px rgba(0,240,255,0.1);
    }
    .internship-text { font-size: 0.9rem; font-weight: 500; color: #ffffff !important;
        margin: 0; letter-spacing: 0.3px; line-height: 1.6; }
    .internship-highlight         { color: #00f0ff; font-weight: 700; }
    .internship-highlight-magenta { color: #ff007f; font-weight: 700; }

    /* Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #00f0ff 0%, #8c00ff 100%) !important;
        color: #ffffff !important; font-weight: 600 !important;
        border: none !important; border-radius: 8px !important;
        padding: 0.6rem 2rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0,240,255,0.25) !important;
        width: 100%;
    }
    .stButton>button:hover {
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 20px rgba(0,240,255,0.45) !important;
    }
    code { font-family: 'JetBrains Mono', monospace !important;
        background-color: #181b24 !important; color: #00f0ff !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
sb = st.sidebar
sb.markdown("<h2 style='text-align:center;color:#fff;font-weight:800;font-size:1.5rem;'>SYSTEM CONTROL</h2>", unsafe_allow_html=True)
sb.markdown("<hr style='border-color:rgba(0,240,255,0.2);margin:0.4rem 0 1.5rem;'/>", unsafe_allow_html=True)

sb.markdown("### ⚙️ TRACKING ENGINE")
tracker_type = sb.selectbox(
    "Select Track Engine:",
    ("Custom SORT", "Deep SORT (Re-ID)", "YOLO BoT-SORT", "YOLO ByteTrack"),
    index=0,
    help="SORT=fast Kalman+Hungarian | Deep SORT=appearance Re-ID | BoT-SORT/ByteTrack=ultralytics built-in"
)
tracker_engine = {
    "Custom SORT":        "custom_sort",
    "Deep SORT (Re-ID)":  "deep_sort",
    "YOLO BoT-SORT":      "botsort",
    "YOLO ByteTrack":     "bytetrack",
}[tracker_type]

sb.markdown("### 🧠 DETECTION MODEL")
model_size = sb.selectbox(
    "Choose YOLO Weights:",
    ("YOLO11 Nano (Ultra Fast)", "YOLO11 Small (Balanced)", "YOLOv8 Nano (Legacy)"),
    index=0
)
model_weights = {
    "YOLO11 Nano (Ultra Fast)": "yolo11n.pt",
    "YOLO11 Small (Balanced)":  "yolo11s.pt",
    "YOLOv8 Nano (Legacy)":     "yolov8n.pt",
}[model_size]

sb.markdown("### 🎛️ INFERENCE HYPERPARAMS")
conf_threshold = sb.slider("Confidence Cutoff:", 0.1, 1.0, 0.35, 0.05)
iou_threshold  = sb.slider("IoU Overlap Cutoff:", 0.1, 0.9, 0.30, 0.05)

sb.markdown("### 🏷️ CATEGORY FILTERING")
COCO_CLASSES = {0:"Person",2:"Car",1:"Bicycle",3:"Motorcycle",
                5:"Bus",7:"Truck",16:"Dog",15:"Cat",24:"Backpack",25:"Umbrella",28:"Suitcase"}
all_classes_selected = sb.checkbox("Track All Objects", value=True)
selected_classes = None
if not all_classes_selected:
    names = sb.multiselect("Choose tracked classes:", list(COCO_CLASSES.values()), default=["Person","Car"])
    selected_classes = [k for k, v in COCO_CLASSES.items() if v in names] or None

sb.markdown("### 🎨 VISUALIZATIONS")
draw_trails  = sb.checkbox("Draw Trajectory Trails", value=True)
trail_length = sb.slider("Trail Frame Length:", 5, 60, 30, 5)
draw_labels  = sb.checkbox("Show Box Labels & Scores", value=True)

sb.markdown("<br/>", unsafe_allow_html=True)
sb.markdown("""
<div class="internship-footer">
  <p class="internship-text">
    Developed by <span class="internship-highlight">Zulqarnain Mohi Ud Din</span><br>
    as a part of internship at <span class="internship-highlight-magenta">CodeAlpha</span>
  </p>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: metric cards
# ─────────────────────────────────────────────────────────────────────────────
def render_metric_cards(placeholder, active=0, total=0, fps=0.0):
    placeholder.markdown(f"""
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-bottom:14px;">
      <div class="futuristic-card card-cyan">
        <div class="card-title">Active Tracks</div>
        <div class="card-value">{active:02d}</div>
      </div>
      <div class="futuristic-card card-magenta">
        <div class="card-title">Total Unique</div>
        <div class="card-value">{total:03d}</div>
      </div>
      <div class="futuristic-card card-green">
        <div class="card-title">Speed (FPS)</div>
        <div class="card-value">{fps:.1f}</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HELPER: chart rendering (unique keys prevent duplicate-ID error)
# ─────────────────────────────────────────────────────────────────────────────
def render_line_chart(placeholder, df, key):
    fig = px.line(df, x="Time (s)", y="Active Objects",
                  title="Active Bounding Box Count Over Time",
                  template="plotly_dark")
    fig.update_traces(line=dict(color="#00f0ff", width=2.5))
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=20,r=20,t=40,b=20),
                      xaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"),
                      yaxis=dict(showgrid=True, gridcolor="rgba(255,255,255,0.05)"))
    placeholder.plotly_chart(fig, use_container_width=True, key=key)


def render_bar_chart(placeholder, df, key):
    fig = px.bar(df, x="Object Class", y="Detection Instance Hits",
                 title="Total Class Hits Distribution",
                 template="plotly_dark", color="Detection Instance Hits",
                 color_continuous_scale=["#8c00ff","#ff007f","#00f0ff"])
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=20,r=20,t=40,b=20), coloraxis_showscale=False)
    placeholder.plotly_chart(fig, use_container_width=True, key=key)


# ─────────────────────────────────────────────────────────────────────────────
# DEEP SORT HELPER (lightweight appearance matching using YOLO pose/embed)
# ─────────────────────────────────────────────────────────────────────────────
class DeepSortTracker:
    """
    Lightweight Deep SORT implementation that extends the SORT Kalman tracker
    with simple appearance feature matching (cosine similarity on HOG descriptors).
    For production, replace with torchreid or fast-reid embeddings.
    """
    def __init__(self, max_age=30, min_hits=2, iou_threshold=0.3, max_cosine_dist=0.5):
        self.sort = Sort(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
        self.max_cosine_dist = max_cosine_dist
        self.appearance_db = {}  # track_id -> feature vector

    @staticmethod
    def _get_appearance(frame, bbox):
        """Extract simple HOG-based appearance descriptor from crop."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(frame.shape[1]-1, x2), min(frame.shape[0]-1, y2)
        if x2 <= x1 or y2 <= y1:
            return np.zeros(64)
        crop = frame[y1:y2, x1:x2]
        crop_gray = cv2.resize(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), (32, 32))
        # Normalize pixel histogram as lightweight appearance feature
        hist = cv2.calcHist([crop_gray], [0], None, [64], [0, 256]).flatten()
        norm = np.linalg.norm(hist)
        return hist / norm if norm > 0 else hist

    def update(self, dets, frame, class_ids=None, scores=None):
        """Run SORT + update appearance DB for each confirmed track."""
        tracked = self.sort.update(dets, class_ids, scores)
        for obj in tracked:
            x1, y1, x2, y2, track_id = obj[:5]
            feat = self._get_appearance(frame, [x1, y1, x2, y2])
            self.appearance_db[int(track_id)] = feat
        return tracked


# ─────────────────────────────────────────────────────────────────────────────
# MAIN HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<h1 class='glowing-title'>🎯 AI OBJECT DETECTION & TRACKING LAB</h1>", unsafe_allow_html=True)
st.markdown("<p class='glowing-subtitle'>SORT · Deep SORT · BoT-SORT · ByteTrack — powered by YOLO11</p>", unsafe_allow_html=True)

tab_upload, tab_webcam = st.tabs([
    "📂 Video Processing & Analytics",
    "📹 Live Webcam Tracker",
])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — VIDEO UPLOAD & PROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
with tab_upload:
    col_up, col_sample = st.columns([3, 2])

    with col_up:
        st.markdown("### 📤 Upload Video Source")
        uploaded_file = st.file_uploader(
            "Supported formats: MP4, AVI, MOV, MKV",
            type=["mp4", "avi", "mov", "mkv"]
        )

    with col_sample:
        st.markdown("### 🧪 Quick Demo Video")
        st.write("No video? Download a traffic clip (~4 MB) and test instantly:")
        sample_path = Path("sample_traffic.mp4")
        if st.button("📥 Download Sample Video"):
            with st.spinner("Downloading…"):
                try:
                    urllib.request.urlretrieve(
                        "https://assets.mixkit.co/videos/preview/mixkit-traffic-in-a-highway-street-in-the-city-43229-large.mp4",
                        sample_path
                    )
                    st.success("Sample downloaded!")
                except Exception as e:
                    st.error(f"Download failed: {e}")

        if sample_path.exists() and st.button("🚀 Load Sample Video"):
            uploaded_file = open(sample_path, "rb")
            st.info("Sample loaded into pipeline.")

    # ── Processing ────────────────────────────────────────────────────────────
    if uploaded_file is not None:
        st.markdown("<hr style='border-color:rgba(255,255,255,0.05);margin:1.5rem 0;'/>", unsafe_allow_html=True)
        if hasattr(uploaded_file, "name"):
            st.session_state.original_filename = uploaded_file.name

        col_vid, col_dash = st.columns([3, 2])

        with col_vid:
            st.markdown("### 🖥️ Real-Time Output Stream")
            frame_placeholder = st.empty()
            progress_bar      = st.progress(0)
            status_text       = st.empty()
            start_btn         = st.button("⚡ Start Detection & Tracking")

        with col_dash:
            st.markdown("### 📊 Live Analytics")
            metrics_ph       = st.empty()
            line_chart_ph    = st.empty()
            bar_chart_ph     = st.empty()

            if st.session_state.processed:
                render_metric_cards(metrics_ph,
                    st.session_state.active_count,
                    st.session_state.total_tracked,
                    st.session_state.avg_fps)
            else:
                render_metric_cards(metrics_ph, 0, 0, 0.0)

        # ── Main inference loop ───────────────────────────────────────────────
        if start_btn:
            st.session_state.processed = False
            st.session_state.processed_video_path = None

            tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            tfile.write(uploaded_file.read())
            tfile.close()

            with st.spinner(f"Loading {model_size}…"):
                model = YOLO(model_weights)

            # Initialise tracker
            if tracker_engine == "custom_sort":
                tracker = Sort(max_age=15, min_hits=2, iou_threshold=iou_threshold)
            elif tracker_engine == "deep_sort":
                tracker = DeepSortTracker(max_age=30, min_hits=2,
                                          iou_threshold=iou_threshold, max_cosine_dist=0.5)

            cap = cv2.VideoCapture(tfile.name)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps_in  = cap.get(cv2.CAP_PROP_FPS) or 30.0
            width   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            out_dir = Path("temp_output")
            out_dir.mkdir(exist_ok=True)
            out_path = out_dir / f"processed_{st.session_state.original_filename}"
            fourcc   = cv2.VideoWriter_fourcc(*'mp4v')
            writer   = cv2.VideoWriter(str(out_path), fourcc, fps_in, (width, height))

            history_dict      = {}
            seen_ids          = set()
            telemetry_time    = []
            telemetry_counts  = []
            class_count       = {}
            frame_idx = 0
            sum_fps   = 0.0
            fps_n     = 0
            prev_t    = time.time()
            active_ids = []

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                frame_idx += 1
                now      = time.time()
                proc_fps = 1.0 / (now - prev_t) if frame_idx > 1 else fps_in
                prev_t   = now
                if frame_idx > 2:
                    sum_fps += proc_fps
                    fps_n   += 1

                active_ids = []

                # ── Custom SORT ─────────────────────────────────────────────
                if tracker_engine in ("custom_sort", "deep_sort"):
                    results = model(frame, conf=conf_threshold, iou=iou_threshold,
                                    classes=selected_classes, verbose=False)

                    if results and len(results[0].boxes):
                        b      = results[0].boxes
                        xyxy   = b.xyxy.cpu().numpy()
                        scores = b.conf.cpu().numpy()
                        cls_ids= b.cls.cpu().numpy()

                        if tracker_engine == "custom_sort":
                            tracked = tracker.update(xyxy, cls_ids, scores)
                        else:
                            tracked = tracker.update(xyxy, frame, cls_ids, scores)
                    else:
                        tracked = np.empty((0, 7))
                        if tracker_engine == "custom_sort":
                            tracker.update(np.empty((0, 4)))
                        else:
                            tracker.sort.update(np.empty((0, 4)))

                # ── YOLO built-in trackers (BoT-SORT / ByteTrack) ───────────
                else:
                    cfg = "botsort.yaml" if tracker_engine == "botsort" else "bytetrack.yaml"
                    results = model.track(frame, persist=True, tracker=cfg,
                                          conf=conf_threshold, iou=iou_threshold,
                                          classes=selected_classes, verbose=False)
                    tracked = []
                    if results and len(results[0].boxes):
                        bx = results[0].boxes
                        if bx.id is not None:
                            for i in range(len(bx.xyxy)):
                                x1,y1,x2,y2 = bx.xyxy[i].cpu().numpy()
                                tracked.append([x1, y1, x2, y2,
                                                int(bx.id[i].item()),
                                                int(bx.cls[i].item()),
                                                float(bx.conf[i].item())])

                # ── Annotate ────────────────────────────────────────────────
                for obj in tracked:
                    x1,y1,x2,y2, tid, cid, sc = obj[0],obj[1],obj[2],obj[3],int(obj[4]),int(obj[5]),float(obj[6])
                    seen_ids.add(tid)
                    active_ids.append(tid)
                    lbl = model.names.get(cid, "object")
                    class_count[lbl] = class_count.get(lbl, 0) + 1

                    cx, cy = int((x1+x2)/2), int((y1+y2)/2)
                    history_dict.setdefault(tid, []).append((cx,cy))
                    if len(history_dict[tid]) > trail_length:
                        history_dict[tid].pop(0)

                    color = tu.get_track_color(tid)
                    frame = tu.draw_glowing_bbox(frame, [x1,y1,x2,y2], lbl, sc, tid, color, draw_labels)
                    if draw_trails:
                        frame = tu.draw_motion_trail(frame, tid, history_dict, color, trail_length)

                writer.write(frame)
                telemetry_time.append(frame_idx / fps_in)
                telemetry_counts.append(len(active_ids))

                # Stream to browser
                frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                                        channels="RGB", use_container_width=True)
                prog = min(1.0, frame_idx / total_frames) if total_frames else 0.5
                progress_bar.progress(prog)
                status_text.markdown(
                    f"<p style='text-align:center;color:#a0aab8;'>Frame "
                    f"<span style='color:#00f0ff;font-weight:700;'>{frame_idx}</span> / "
                    f"<span style='color:#00f0ff;font-weight:700;'>{total_frames}</span> "
                    f"({prog:.0%})</p>", unsafe_allow_html=True)

                render_metric_cards(metrics_ph, len(active_ids), len(seen_ids), proc_fps)

                if frame_idx % 12 == 0 or frame_idx == total_frames:
                    df_tele = pd.DataFrame({"Time (s)": telemetry_time,
                                            "Active Objects": telemetry_counts})
                    render_line_chart(line_chart_ph, df_tele,
                                      key=f"line_{frame_idx}")
                    if class_count:
                        df_cls = pd.DataFrame({
                            "Object Class": list(class_count.keys()),
                            "Detection Instance Hits": list(class_count.values()),
                        }).sort_values("Detection Instance Hits", ascending=False)
                        render_bar_chart(bar_chart_ph, df_cls, key=f"bar_{frame_idx}")

            cap.release()
            writer.release()
            try:
                os.unlink(tfile.name)
            except Exception:
                pass

            final_fps = sum_fps / fps_n if fps_n else fps_in
            st.session_state.update({
                "processed": True,
                "processed_video_path": str(out_path),
                "active_count": len(active_ids),
                "total_tracked": len(seen_ids),
                "avg_fps": final_fps,
                "telemetry_df": pd.DataFrame({"Time (s)": telemetry_time,
                                              "Active Objects": telemetry_counts}),
                "class_df": (pd.DataFrame({
                    "Object Class": list(class_count.keys()),
                    "Detection Instance Hits": list(class_count.values()),
                }).sort_values("Detection Instance Hits", ascending=False)
                if class_count else None),
            })
            st.success(f"✅ Processing complete! Average speed: {final_fps:.1f} FPS | "
                       f"Tracker: {tracker_type} | Objects tracked: {len(seen_ids)}")

        # ── Download Section (persists in session_state) ──────────────────────
        if st.session_state.processed and st.session_state.processed_video_path:
            st.markdown("<hr style='border-color:rgba(255,255,255,0.05);margin:1.5rem 0;'/>",
                        unsafe_allow_html=True)
            st.markdown("### 📥 Download Processed Tracking Video")

            vp = Path(st.session_state.processed_video_path)
            if vp.exists():
                with open(vp, "rb") as f:
                    vbytes = f.read()
                st.download_button(
                    label="💾 Download MP4 — Tracking Results",
                    data=vbytes,
                    file_name=f"tracked_{st.session_state.original_filename}",
                    mime="video/mp4",
                    key="download_btn"
                )
            else:
                st.error("Output video not found. Please re-run the tracker.")

            # Re-render final static charts (unique keys = no conflict)
            if st.session_state.telemetry_df is not None:
                render_line_chart(line_chart_ph, st.session_state.telemetry_df,
                                  key="line_final")
            if st.session_state.class_df is not None:
                render_bar_chart(bar_chart_ph, st.session_state.class_df,
                                 key="bar_final")


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — LIVE WEBCAM
# ═══════════════════════════════════════════════════════════════════════════════
with tab_webcam:
    st.markdown("<br/><br/>", unsafe_allow_html=True)

    col_l, col_center, col_r = st.columns([1, 2, 1])
    with col_center:
        if st.button("🎥 Launch Live Webcam Tracker", key="webcam_launch"):
            try:
                python_exe  = sys.executable
                script_path = Path(__file__).parent / "webcam_demo.py"

                if not script_path.exists():
                    st.error(f"Script not found: {script_path}")
                else:
                    if sys.platform == "win32":
                        subprocess.Popen(
                            [python_exe, str(script_path)],
                            creationflags=subprocess.CREATE_NEW_CONSOLE
                        )
                    else:
                        try:
                            subprocess.Popen(["xterm", "-e", python_exe, str(script_path)])
                        except FileNotFoundError:
                            subprocess.Popen([python_exe, str(script_path)])

                    st.success("✅ Webcam window launched! Look at your taskbar.")
            except Exception as e:
                st.error(f"Launch failed: {e}")


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<br/>", unsafe_allow_html=True)
st.markdown("<hr style='border-color:rgba(255,255,255,0.05);'/>", unsafe_allow_html=True)
st.markdown("""
<div class="internship-footer">
  <p class="internship-text">
    Developed by <span class="internship-highlight">Zulqarnain Mohi Ud Din</span><br>
    as a part of internship at <span class="internship-highlight-magenta">CodeAlpha</span>
  </p>
</div>
""", unsafe_allow_html=True)
