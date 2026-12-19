# Smart AI-Based Mobile Concrete Crack Detection, Measurement & Monitoring System

A low-cost, smartphone-only Structural Health Monitoring (SHM) tool designed for Civil Engineering academic research, field screening, and crack progression tracking aligned with **IS 456:2000 Cl. 35.3.2** crack width guidelines.

## Features
- **Quality Gate (`core/quality.py`)**: Checks image sharpness (Laplacian variance), brightness, and glare/overexposure before measurement.
- **ArUco Calibration & Homography (`core/calibration.py`)**: Uses a zero-cost printable 50×50 mm ArUco marker to compute `mm/pixel` scale and rectify slight perspective tilt.
- **AI Crack Segmentation (`core/detector.py`)**: Supports trained PyTorch **U-Net (ResNet34)** weights (`models/unet_crack.pth`) with an automatic **OpenCV Black-Hat morphology fallback** so the app works immediately out of the box.
- **Metric Measurement & Classification (`core/measure.py`)**: Computes skeletonized crack length (mm), mean/95th-percentile/max width (mm) via Euclidean Distance Transform (EDT), pixel-quantization uncertainty (± mm), and PCA-based geometric pattern classification (Vertical, Horizontal, Diagonal, Map/Network, Random).
- **Historical Monitoring (`core/monitor.py`)**: Stores inspections in SQLite, tracks crack width & length trends over time with Matplotlib plots, and supports **ORB feature-matching alignment** for comparing Day 1 vs. Day N photos.
- **PDF Inspection Report (`core/report.py`)**: Generates a professional A4 inspection report with original/overlay images, metrics, IS 456:2000 preliminary screening notes, limitations disclaimer, and engineer sign-off block.
- **Experimental Validation Script (`validate_results.py`)**: Computes MAE, RMSE, IoU, F1-score, and generates a Bland-Altman agreement plot comparing AI measurements against manual crack gauge / vernier caliper readings.

## Quick Start
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
python generate_aruco.py
streamlit run app.py
```

## Google Colab Training
Upload `train_unet_colab.py` (or paste its contents into a Google Colab GPU notebook) with your DeepCrack / Crack500 dataset (`dataset/train/images` and `dataset/train/masks`), train for 25 epochs, download `unet_crack.pth`, and place it in `smart_crack_detector/models/unet_crack.pth`.

## Disclaimer
2D smartphone photographs cannot reveal crack depth, internal voids, or rebar corrosion. Crack orientation alone does not establish structural cause. All results represent **preliminary visual screening** and must be verified by a qualified Civil Engineer.
