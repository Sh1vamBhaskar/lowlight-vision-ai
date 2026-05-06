# VisionEnhance AI

Advanced low-light image enhancement and object detection analysis using Zero-DCE and YOLOv8.

---

## Overview

VisionEnhance AI is a deep learning-based computer vision application designed to improve visibility in low-light images and analyze the impact of enhancement on downstream object detection performance.

The project integrates:

- Zero-DCE for low-light image enhancement
- YOLOv8 for object detection
- Streamlit for interactive deployment
- Analytical visualization for image quality assessment

---

## Features

- Low-light image enhancement using pretrained Zero-DCE
- Real-time YOLOv8 object detection
- Interactive enhancement controls
- Image quality metric analysis
- Histogram visualization
- Detection confidence comparison
- Professional dashboard UI

---

## Screenshots

### Dashboard Interface

![Dashboard UI](Screenshot/dashboard.png)

---

### Low-Light Image Enhancement

![Image Enhancement](Screenshot/image_enhancement.png)

---

### Image Quality Metrics Analysis

![Image Metrics](Screenshot/image_metric.png)

---

### Pixel Intensity Distribution

![Pixel Intensity](Screenshot/pixel_intensity.png)

---

### Complete Application UI

![Application UI](Screenshot/ui.png)

## Tech Stack

- Python
- PyTorch
- OpenCV
- Streamlit
- YOLOv8
- Zero-DCE
- Matplotlib
- Pandas

---

## Project Pipeline

Input Image  
↓  
Zero-DCE Enhancement  
↓  
YOLOv8 Detection  
↓  
Metrics + Visualization Dashboard

---

## Image Quality Metrics

The system evaluates:

- Brightness
- Contrast
- Exposure
- Sharpness

before and after enhancement.

---

## Installation

Clone repository:

```bash
git clone https://github.com/Sh1vamBhaskar/visionenhance-ai.git
cd visionenhance-ai