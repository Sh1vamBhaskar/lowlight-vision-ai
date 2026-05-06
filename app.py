import streamlit as st
import torch
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ultralytics import YOLO
from models.zerodce import ZeroDCE

# =====================================================
# PAGE CONFIG
# =====================================================
st.set_page_config(
    page_title="VisionEnhance AI",
    layout="wide"
)

# =====================================================
# PROFESSIONAL UI STYLING
# =====================================================
st.markdown("""
<style>

/* Main Background */
.main {
    background-color: #0f172a;
    color: #f8fafc;
    font-family: 'Segoe UI', sans-serif;
}

/* Container spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Headings */
h1 {
    color: #f8fafc;
    font-size: 42px;
    font-weight: 700;
    letter-spacing: 0.5px;
}

h2, h3 {
    color: #e2e8f0;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #1e293b;
}

/* Sidebar text */
section[data-testid="stSidebar"] * {
    color: #f1f5f9;
}

/* Streamlit accent color override */
:root {
    --primary-color: #22c55e;
}

/* Slider active portion */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background-color: #22c55e !important;
    border-color: #22c55e !important;
}

/* Active track */
.stSlider [data-baseweb="slider"] > div > div > div {
    background: #22c55e !important;
}
            
/* Buttons */
.stButton > button {
    background-color: #22c55e;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 0.5rem 1rem;
    transition: 0.3s;
}

.stButton > button:hover {
    background-color: #16a34a;
}

/* Metrics Cards */
div[data-testid="stMetric"] {
    background-color: #1e293b;
    padding: 18px;
    border-radius: 14px;
    border: 1px solid #334155;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    background-color: white;
    border-radius: 12px;
    padding: 10px;
}

/* Image styling */
img {
    border-radius: 12px;
}

/* Horizontal line */
hr {
    border: 1px solid #1e293b;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# TITLE
# =====================================================
st.title("VisionEnhance AI")

st.markdown("""
Advanced low-light image enhancement and intelligent object detection  
using Zero-DCE and YOLOv8 vision pipeline.
""")

# =====================================================
# DEVICE
# =====================================================
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =====================================================
# SIDEBAR CONTROLS
# =====================================================
st.sidebar.title("Inference Controls")

brightness_gamma = st.sidebar.slider(
    "Brightness Gamma",
    0.3,
    2.0,
    1.45,
    0.05
)

clahe_clip = st.sidebar.slider(
    "Contrast Enhancement",
    1.0,
    5.0,
    2.0,
    0.1
)

confidence_threshold = st.sidebar.slider(
    "YOLO Confidence Threshold",
    0.05,
    1.0,
    0.15,
    0.05
)

# =====================================================
# LOAD MODELS
# =====================================================
@st.cache_resource
def load_models():

    llie_model = ZeroDCE().to(device)

    llie_model.load_state_dict(
        torch.load(
            "weights/Epoch99.pth",
            map_location=device
        )
    )

    llie_model.eval()

    yolo_model = YOLO("yolov8n.pt")

    return llie_model, yolo_model


llie_model, yolo_model = load_models()

# =====================================================
# IMAGE METRICS
# =====================================================
def calculate_brightness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return np.mean(gray)

def calculate_contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return np.std(gray)

def calculate_exposure(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    return np.mean(hsv[:, :, 2])

def calculate_sharpness(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# =====================================================
# FILE UPLOAD
# =====================================================
uploaded_file = st.file_uploader(
    "Upload Low-Light Image",
    type=["png", "jpg", "jpeg"]
)

# =====================================================
# MAIN PIPELINE
# =====================================================
if uploaded_file is not None:

    st.success("Image uploaded successfully")

    # -------------------------------------------------
    # READ IMAGE
    # -------------------------------------------------
    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(file_bytes, 1)

    if img is None:
        st.error("Error reading image")
        st.stop()

    img_rgb = cv2.cvtColor(
        img,
        cv2.COLOR_BGR2RGB
    )

    # =================================================
    # ZERO-DCE ENHANCEMENT
    # =================================================
    try:

        img_float = img_rgb / 255.0

        img_float = np.power(
            img_float,
            brightness_gamma
        )

        tensor = (
            torch.tensor(img_float)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(device)
        )

        with torch.no_grad():
            enhanced = llie_model(tensor)

        enhanced = (
            enhanced[0]
            .cpu()
            .permute(1, 2, 0)
            .numpy()
        )

        enhanced_img = (
            enhanced * 255
        ).clip(0, 255).astype("uint8")

        # Mild CLAHE
        lab = cv2.cvtColor(
            enhanced_img,
            cv2.COLOR_RGB2LAB
        )

        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=clahe_clip,
            tileGridSize=(8, 8)
        )

        l = clahe.apply(l)

        lab = cv2.merge((l, a, b))

        enhanced_img = cv2.cvtColor(
            lab,
            cv2.COLOR_LAB2RGB
        )

    except Exception as e:
        st.error(f"Enhancement Error: {e}")
        st.stop()

    # =================================================
    # IMAGE DISPLAY
    # =================================================
    st.markdown("---")
    st.subheader("Image Enhancement Analysis")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Input Image")
        st.image(img_rgb, width=520)

    with col2:
        st.markdown("#### Enhanced Image")
        st.image(enhanced_img, width=520)

    # =================================================
    # YOLO DETECTION
    # =================================================
    st.markdown("---")
    st.subheader("Object Detection Comparison")

    try:

        col3, col4 = st.columns(2)

        # ORIGINAL
        with col3:

            st.markdown("#### Detection on Original Image")

            raw_results = yolo_model(
                img_rgb,
                imgsz=640,
                conf=confidence_threshold
            )

            raw_img = raw_results[0].plot()

            st.image(raw_img, width=520)

        # ENHANCED
        with col4:

            st.markdown("#### Detection on Enhanced Image")

            enhanced_results = yolo_model(
                enhanced_img,
                imgsz=640,
                conf=confidence_threshold
            )

            enhanced_img_yolo = enhanced_results[0].plot()

            st.image(enhanced_img_yolo, width=520)

    except Exception as e:
        st.error(f"YOLO Error: {e}")

    # =================================================
    # OBJECT COUNT ANALYSIS
    # =================================================
    st.markdown("---")
    st.subheader("Detection Performance Analysis")

    raw_count = len(raw_results[0].boxes)
    enhanced_count = len(enhanced_results[0].boxes)

    metric_col1, metric_col2 = st.columns(2)

    with metric_col1:
        st.metric(
            "Objects Before Enhancement",
            raw_count
        )

    with metric_col2:
        st.metric(
            "Objects After Enhancement",
            enhanced_count,
            delta=enhanced_count - raw_count
        )

    # =================================================
    # IMAGE QUALITY METRICS
    # =================================================
    st.markdown("---")
    st.subheader("Image Quality Metrics")

    input_metrics = {
        "Brightness": round(calculate_brightness(img_rgb), 2),
        "Contrast": round(calculate_contrast(img_rgb), 2),
        "Exposure": round(calculate_exposure(img_rgb), 2),
        "Sharpness": round(calculate_sharpness(img_rgb), 2)
    }

    output_metrics = {
        "Brightness": round(calculate_brightness(enhanced_img), 2),
        "Contrast": round(calculate_contrast(enhanced_img), 2),
        "Exposure": round(calculate_exposure(enhanced_img), 2),
        "Sharpness": round(calculate_sharpness(enhanced_img), 2)
    }

    metrics_df = pd.DataFrame({
        "Input Image": input_metrics,
        "Enhanced Image": output_metrics
    })

    st.dataframe(
        metrics_df,
        use_container_width=True
    )

    # =================================================
    # GRAPHICAL COMPARISON
    # =================================================
    st.markdown("---")
    st.subheader("Image Metric Comparison")

    fig, ax = plt.subplots(figsize=(9, 5))

    fig.patch.set_facecolor('#0f172a')
    ax.set_facecolor('#1e293b')

    metrics = list(input_metrics.keys())

    input_values = list(input_metrics.values())
    output_values = list(output_metrics.values())

    x = np.arange(len(metrics))
    width = 0.35

    ax.bar(
        x - width/2,
        input_values,
        width,
        label="Input Image",
        color="#64748b"
    )

    ax.bar(
        x + width/2,
        output_values,
        width,
        label="Enhanced Image",
        color="#22c55e"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(metrics, color="white")

    ax.set_ylabel(
        "Metric Value",
        color="white"
    )

    ax.set_title(
        "Input vs Enhanced Image Metrics",
        color="white"
    )

    ax.tick_params(colors='white')

    ax.legend()

    st.pyplot(fig)

    # =================================================
    # HISTOGRAM
    # =================================================
    st.markdown("---")
    st.subheader("Pixel Intensity Distribution")

    fig2, ax2 = plt.subplots(figsize=(10, 5))

    fig2.patch.set_facecolor('#0f172a')
    ax2.set_facecolor('#1e293b')

    gray_input = cv2.cvtColor(
        img_rgb,
        cv2.COLOR_RGB2GRAY
    )

    gray_output = cv2.cvtColor(
        enhanced_img,
        cv2.COLOR_RGB2GRAY
    )

    ax2.hist(
        gray_input.ravel(),
        bins=256,
        alpha=0.5,
        label="Input Image",
        color="#64748b"
    )

    ax2.hist(
        gray_output.ravel(),
        bins=256,
        alpha=0.5,
        label="Enhanced Image",
        color="#22c55e"
    )

    ax2.set_title(
        "Pixel Intensity Histogram",
        color="white"
    )

    ax2.set_xlabel(
        "Pixel Intensity",
        color="white"
    )

    ax2.set_ylabel(
        "Frequency",
        color="white"
    )

    ax2.tick_params(colors='white')

    ax2.legend()

    st.pyplot(fig2)

    # =================================================
    # DETECTION CONFIDENCE
    # =================================================
    st.markdown("---")
    st.subheader("Detection Confidence Analysis")

    raw_boxes = raw_results[0].boxes
    enh_boxes = enhanced_results[0].boxes

    raw_conf = []
    enh_conf = []

    for box in raw_boxes:
        raw_conf.append(
            round(float(box.conf[0]), 3)
        )

    for box in enh_boxes:
        enh_conf.append(
            round(float(box.conf[0]), 3)
        )

    max_len = max(
        len(raw_conf),
        len(enh_conf)
    )

    while len(raw_conf) < max_len:
        raw_conf.append(None)

    while len(enh_conf) < max_len:
        enh_conf.append(None)

    confidence_df = pd.DataFrame({
        "Original Image Confidence": raw_conf,
        "Enhanced Image Confidence": enh_conf
    })

    st.dataframe(
        confidence_df,
        use_container_width=True
    )