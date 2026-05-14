<p align="center">
  <h1 align="center">🎯 Military Object Detection, Tracking & Explainability System</h1>
  <p align="center">
    <em>A modular, research-grade pipeline for real-time military asset detection, multi-object tracking, and visual explainability — built with YOLO26m, TensorRT, BoTSORT, and advanced XAI techniques.</em>
  </p>
  <p align="center">
    <img src="https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white" alt="Python 3.10">
    <img src="https://img.shields.io/badge/Ultralytics-8.4.47-purple?logo=data:image/svg+xml;base64,PHN2ZyB3aWR0aD0iMjQiIGhlaWdodD0iMjQiPjwvc3ZnPg==" alt="Ultralytics">
    <img src="https://img.shields.io/badge/PyTorch-2.6.0-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.6">
    <img src="https://img.shields.io/badge/TensorRT-10.16-76B900?logo=nvidia&logoColor=white" alt="TensorRT">
    <img src="https://img.shields.io/badge/CUDA-12.4-76B900?logo=nvidia&logoColor=white" alt="CUDA 12.4">
    <img src="https://img.shields.io/badge/License-Research%20%2F%20Educational-yellow" alt="License">
  </p>
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Models](#-models)
- [Installation](#-installation)
- [Usage](#-usage)
  - [Training](#1-training)
  - [Real-Time Inference](#2-real-time-inference)
  - [Multi-Object Tracking](#3-multi-object-tracking)
  - [Explainable AI (XAI)](#4-explainable-ai-xai)
  - [Dataset Utilities](#5-dataset-utilities)
- [Training Results](#-training-results)
- [Explainable AI — Technical Details](#-explainable-ai--technical-details)
- [Hardware & Performance](#-hardware--performance)
- [Configuration System](#-configuration-system)
- [Future Work](#-future-work)
- [References](#-references)
- [License](#-license)

---

## 🔍 Overview

This project implements an **end-to-end military object detection pipeline** spanning five core stages:

1. **Dataset Curation** — Automated extraction, class remapping, and merging of 3 heterogeneous military datasets (~55K raw images) into a unified 6-class, YOLO-format corpus.
2. **Model Training** — Fine-tuning of **YOLO26m** (primary) and **RT-DETRv2-L** (comparison baseline) with class-imbalance-aware augmentation strategies.
3. **TensorRT Deployment** — FP16 engine export for real-time GPU inference on edge-class hardware.
4. **Multi-Object Tracking** — Persistent identity tracking via **BoTSORT** with custom military-tuned parameters, fading trail visualization, and live summary overlays.
5. **Explainable AI** — Two complementary XAI methods — **ULTRA D-RISE** (perturbation-based, research-faithful) and **Multi-Scale EigenCAM** (activation-based, near real-time) — providing detector-level saliency explanations.

> **Internship Context:** This system was developed as an internship project to explore the intersection of object detection, real-time tracking, and model interpretability in the defense domain.

---

## ✨ Key Features

| Module | Capabilities |
|---|---|
| **Detection** | YOLO26m with custom-refined military dataset, TensorRT FP16 acceleration, multi-source inference (image / video / webcam / folder) |
| **Tracking** | BoTSORT & ByteTrack multi-object tracking, persistent object IDs, fading trail lines, per-class color coding, live class-count overlay, FPS counter |
| **XAI — D-RISE** | 1024 soft Gaussian masks, random offset perturbations, IoU + confidence-weighted attribution, anti-grid artifacts, adaptive normalization |
| **XAI — EigenCAM** | Multi-scale P4+P5 layer fusion (40×40 + 20×20), semantic weighting (0.45/0.55), percentile normalization, activation thresholding, real-time friendly |
| **Dataset Pipeline** | 3-dataset merge with class remapping, weak-class refinement (artillery/truck/emplacement upsampling), split verification, class distribution visualization |
| **Configuration** | Centralized `config.py` path management, YAML-based training/tracker configs, auto-directory creation |

---

## 🏗 System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     DATA PREPARATION                            │
│                                                                 │
│  Dataset 1 (22K)  ──┐                                          │
│  Dataset 2 (7K)   ──┼── Class Remap ── Merge ── Verify ──┐    │
│  Dataset 3 (26K)  ──┘     & Filter                        │    │
│                                                            ▼    │
│                                              dataset_refined/   │
│                                          (6 classes, balanced)  │
├─────────────────────────────────────────────────────────────────┤
│                        TRAINING                                 │
│                                                                 │
│  YOLO26m (Primary)  ←── AdamW + Cosine LR + Mosaic + CopyPaste │
│  RT-DETRv2-L (Comp) ←── AdamW + Lower LR + No Mosaic           │
│         │                                                       │
│         ▼                                                       │
│    best.pt (44 MB)  ── TensorRT Export ──▶  best.engine (44 MB) │
├─────────────────────────────────────────────────────────────────┤
│                       INFERENCE                                 │
│                                                                 │
│  ┌──────────┐    ┌────────────────┐    ┌──────────────────┐    │
│  │ Webcam / │───▶│ YOLO26m Engine │───▶│ Detection Output │    │
│  │ Video /  │    │  (TensorRT)    │    │  + Visualization │    │
│  │ Image    │    └────────────────┘    └──────────────────┘    │
│  └──────────┘                                                   │
├─────────────────────────────────────────────────────────────────┤
│                       TRACKING                                  │
│                                                                 │
│  Video ──▶ TensorRT Engine ──▶ BoTSORT ──▶ Annotated Video     │
│                                   │                             │
│                                   ├── Persistent Track IDs      │
│                                   ├── Fading Trail Lines        │
│                                   └── Live Summary Overlay      │
├─────────────────────────────────────────────────────────────────┤
│                    EXPLAINABILITY (XAI)                          │
│                                                                 │
│  ┌──────────────────┐    ┌───────────────────────────┐         │
│  │  ULTRA D-RISE    │    │  Multi-Scale EigenCAM     │         │
│  │  (Perturbation)  │    │  (Activation / Gradient)  │         │
│  │                  │    │                           │         │
│  │  1024 Gaussian   │    │  P4 (40×40) + P5 (20×20) │         │
│  │  masks ──▶       │    │  Weighted Fusion ──▶      │         │
│  │  Saliency Map    │    │  Saliency Map             │         │
│  └──────────────────┘    └───────────────────────────┘         │
└─────────────────────────────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
Internship_Project/
│
├── config.py                          # Centralized path configuration
├── requirements.txt                   # Core dependencies
├── requirements_full.txt              # Full pip freeze (reproducibility)
│
├── configs/
│   ├── training/
│   │   ├── yolo26_train.yaml          # YOLO26m training hyperparameters
│   │   └── rtdetr_train.yaml          # RT-DETRv2 training hyperparameters
│   ├── trackers/
│   │   ├── botsort_military_v2.yaml   # BoTSORT (tuned, primary)
│   │   ├── botsort_military.yaml      # BoTSORT (initial config)
│   │   └── bytetrack_military.yaml    # ByteTrack (alternative)
│   └── deployment/                    # Reserved for deployment configs
│
├── scripts/
│   ├── training/
│   │   └── train.py                   # Unified training launcher (YOLO26/RT-DETR/both)
│   ├── inference/
│   │   └── webcam_detect.py           # Multi-source real-time detection
│   ├── tracking/
│   │   └── track_visualize.py         # BoTSORT tracking with rich visualization
│   ├── xai/
│   │   ├── drise_military.py          # ULTRA D-RISE explainability
│   │   └── gradcam_military.py        # Multi-Scale EigenCAM explainability
│   ├── dataset/
│   │   ├── dataset_pipeline.py        # Master 3-dataset merge pipeline
│   │   └── build_refined_dataset.py   # Weak-class refinement builder
│   └── utilities/
│       ├── verify_dataset.py          # Dataset health check + visualization
│       ├── fix_test_split.py          # Fix class gaps in test split
│       └── reduce_dataset.py          # Create reduced training subsets
│
├── dataset_refined/                   # Final curated dataset
│   ├── data.yaml                      # Dataset config (paths + class names)
│   ├── images/{train,val,test}/       # Image splits
│   └── labels/{train,val,test}/       # YOLO-format annotation splits
│
├── weights/
│   ├── best.pt                        # Trained YOLO26m weights (~42 MB)
│   └── best.engine                    # TensorRT FP16 engine (~42 MB)
│
├── outputs/
│   ├── tracking/                      # Tracking output videos
│   ├── drise/                         # D-RISE saliency maps
│   ├── xai/                           # EigenCAM saliency maps
│   └── plots/                         # Dataset distribution plots
│
├── runs/detect/results/               # Ultralytics training run artifacts
│   ├── yolo26/{run1..run1-6}/         # YOLO26m experiments
│   ├── yolo26_refined/                # Refined dataset runs
│   └── rtdetr/                        # RT-DETRv2 comparison runs
│
├── test_videos/                       # Test video files for tracking
│   ├── military_fixed.mp4             # Primary test video (~260 MB)
│   ├── test.mp4                       # Additional test video (~68 MB)
│   └── test2.mp4                      # Additional test video (~219 MB)
│
└── archive/                           # Legacy project structure snapshot
```

---

## 📊 Dataset

### Target Classes (6)

| ID | Class Name | Description |
|:---:|---|---|
| 0 | `tank` | Main battle tanks, armored fighting vehicles |
| 1 | `armored_vehicle` | APCs, IFVs, armored cars |
| 2 | `military_aircraft` | Fixed-wing aircraft, helicopters |
| 3 | `artillery` | Howitzers, self-propelled guns, rocket launchers |
| 4 | `military_truck` | Logistics/transport military trucks |
| 5 | `weapon_emplacement` | Mounted weapons, gun emplacements |

### Data Sources & Curation Pipeline

The dataset was constructed by merging **three public military object detection datasets** through an automated pipeline (`scripts/dataset/dataset_pipeline.py`):

| Source | Raw Images | Classes | Retention Strategy |
|---|:---:|:---:|---|
| **DS1** — Military Object Dataset 22-34 (Roboflow) | ~22K | 8 | Kept 4 of 8 classes; discarded soldiers, civilians, warships |
| **DS2** — Military Objects in Environments | ~7K | 4 | Kept tanks only; discarded drones, soldiers, civilians |
| **DS3** — Kaggle Military Assets (12-class) | ~26K | 12 | Kept 6 of 12 classes; discarded soldiers, civilians, trenches, warships |

**Class remapping** was applied to unify heterogeneous label schemas into the 6-class taxonomy. Images without any retained class were discarded. A **refinement step** (`build_refined_dataset.py`) then upsampled underrepresented classes (artillery, military_truck, weapon_emplacement) from the full backup dataset to improve class balance.

### Dataset Splits

```
dataset_refined/
├── images/train/     # Training images
├── images/val/       # Validation images
├── images/test/      # Test images
├── labels/train/     # YOLO-format bounding box labels
├── labels/val/
└── labels/test/
```

---

## 🤖 Models

### YOLO26m (Primary)

- **Architecture:** YOLO26 Medium variant via Ultralytics (`yolo26m.pt` backbone)
- **Task:** Object detection (6 military classes)
- **Input Resolution:** 640 × 640
- **Training Duration:** 30 epochs (~3.66 hours on RTX 4070 Laptop GPU)
- **Optimizer:** AdamW (lr₀=0.001, cosine schedule, lrf=0.01)
- **Augmentation:** Mosaic (1.0), CopyPaste (0.1), MixUp (0.05), HSV jitter, rotation ±10°, flip
- **Key Hyperparameters:**
  - Batch size: 8 (constrained by 8 GB VRAM)
  - Warmup: 3 epochs
  - Close-mosaic: last 10 epochs (for stable fine-tuning)
  - AMP (FP16 mixed precision): enabled

### RT-DETRv2-L (Comparison Baseline)

- **Architecture:** Real-Time DETR v2 Large (transformer-based detector)
- **Training Duration:** 15 epochs
- **Optimizer:** AdamW (lr₀=0.0001 — lower LR for transformer stability)
- **Key Differences:** No mosaic (destabilizes attention), higher CopyPaste (0.3), batch=4

### TensorRT Engine

- **Export:** FP16 precision from best YOLO26m checkpoint
- **Engine Size:** ~42 MB
- **Target:** NVIDIA RTX 4070 Laptop GPU (CUDA 12.4)

---

## ⚙️ Installation

### Prerequisites

- **OS:** Linux (Ubuntu 22.04 recommended) or WSL2
- **GPU:** NVIDIA GPU with CUDA 12.4 support (tested on RTX 4070 Laptop GPU, 8 GB VRAM)
- **CUDA Toolkit:** 12.4+
- **TensorRT:** 10.x (for engine inference)

### Setup

```bash
# Clone the repository
git clone <repo_url>
cd Internship_Project

# Create conda environment
conda create -n mildet python=3.10 -y
conda activate mildet

# Install PyTorch with CUDA 12.4
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 \
    --index-url https://download.pytorch.org/whl/cu124

# Install project dependencies
pip install -r requirements.txt
```

> **Note:** For exact reproducibility, use `requirements_full.txt` which contains a full `pip freeze` of the development environment.

---

## 🚀 Usage

### 1. Training

```bash
# Train YOLO26m (primary model)
python scripts/training/train.py --model yolo26

# Train RT-DETRv2 (comparison baseline)
python scripts/training/train.py --model rtdetr

# Train both models sequentially
python scripts/training/train.py --model both
```

The training script performs automatic environment checks (GPU availability, VRAM, dataset integrity) before launching. Training configs are loaded from `configs/training/`.

### 2. Real-Time Inference

```bash
# Video file inference
python scripts/inference/webcam_detect.py --source test_videos/military_fixed.mp4

# Webcam inference (USB camera at index 0)
python scripts/inference/webcam_detect.py --source usb0 --resolution 640x480

# Single image inference
python scripts/inference/webcam_detect.py --source path/to/image.jpg

# Folder of images
python scripts/inference/webcam_detect.py --source path/to/image_folder/

# Record output video
python scripts/inference/webcam_detect.py --source test_videos/test.mp4 \
    --resolution 1280x720 --record
```

**Keyboard Controls:** `q` = quit, `s` = pause, `p` = save screenshot

### 3. Multi-Object Tracking

```bash
# Run BoTSORT tracking with rich visualization
python scripts/tracking/track_visualize.py \
    --source test_videos/military_fixed.mp4 \
    --output outputs/tracking/viz_output.mp4
```

**Visualization Features:**
- Per-class fixed color palette (military-themed)
- Persistent fading trail lines (60-frame history)
- Bounding boxes with Track ID + Class Label + Lifetime Counter
- Semi-transparent live summary overlay (active tracks per class, FPS, frame counter)

**Tracker Configuration** (`configs/trackers/botsort_military_v2.yaml`):

| Parameter | Value | Purpose |
|---|:---:|---|
| `track_high_thresh` | 0.20 | Minimum confidence for high-quality detections |
| `track_low_thresh` | 0.10 | Minimum confidence for secondary association |
| `new_track_thresh` | 0.40 | Confidence required to initialize a new track |
| `track_buffer` | 90 | Frames to keep lost tracks alive |
| `match_thresh` | 0.70 | IoU threshold for track-detection matching |
| `gmc_method` | sparseOptFlow | Camera motion compensation method |

### 4. Explainable AI (XAI)

#### ULTRA D-RISE

```bash
# Auto mode: select N images with detections from test set
python scripts/xai/drise_military.py --mode auto --n 5

# Single image mode
python scripts/xai/drise_military.py --mode single --image path/to/image.jpg
```

**Output:** `outputs/drise/single/`

#### Multi-Scale EigenCAM

```bash
# Auto mode
python scripts/xai/gradcam_military.py --mode auto --n 5

# Single image mode
python scripts/xai/gradcam_military.py --mode single --image path/to/image.jpg
```

**Output:** `outputs/xai/single/`

### 5. Dataset Utilities

```bash
# Full dataset health check + visualization plots
python scripts/utilities/verify_dataset.py

# Fix weapon_emplacement gap in test split (preview first)
python scripts/utilities/fix_test_split.py --dry-run
python scripts/utilities/fix_test_split.py

# Create reduced 15K-image training subset
python scripts/utilities/reduce_dataset.py

# Run full 3-dataset merge pipeline (from raw zip files)
python scripts/dataset/dataset_pipeline.py

# Build refined dataset with weak-class upsampling
python scripts/dataset/build_refined_dataset.py
```

---

## 📈 Training Results

### YOLO26m — Best Run (run1-6, 30 epochs)

| Metric | Value |
|---|:---:|
| **mAP@50** | **73.53%** |
| **mAP@50-95** | **52.08%** |
| **Precision** | 65.61% |
| **Recall** | 69.55% |
| **Training Time** | ~3.66 hours (30 epochs) |
| **Best Epoch** | 30 (consistent improvement throughout) |

#### Training Progression

| Epoch | mAP@50 | mAP@50-95 | Box Loss | Cls Loss |
|:---:|:---:|:---:|:---:|:---:|
| 1 | 31.50 | 13.94 | 1.730 | 2.330 |
| 5 | 44.79 | 26.72 | 1.513 | 1.694 |
| 10 | 52.01 | 33.89 | 1.374 | 1.417 |
| 15 | 60.95 | 40.90 | 1.270 | 1.214 |
| 20 | 68.07 | 47.20 | 1.182 | 1.063 |
| 25 | 71.96 | 50.54 | 0.987 | 0.628 |
| **30** | **73.53** | **52.08** | **0.955** | **0.584** |

> Mosaic augmentation was disabled at epoch 20 (`close_mosaic: 10`) for stable late-stage fine-tuning. The model showed no signs of early stopping, suggesting potential for additional epochs.

---

## 🧠 Explainable AI — Technical Details

### ULTRA D-RISE (Detector-focused Perturbation Saliency)

Based on [D-RISE (CVPR 2021)](https://arxiv.org/abs/2006.03204) with significant enhancements:

| Feature | Implementation |
|---|---|
| **Mask Generation** | 32×32 grid, bicubic upscaling to 640×640, random crop offsets to prevent grid artifacts |
| **Soft Masks** | Gaussian blur (σ=21) applied to binary masks for smoother perturbations |
| **Mask Count** | 1024 masks per target detection |
| **Scoring** | IoU^1.5 × Confidence^2.0 — stronger weighting for faithful detections |
| **Post-processing** | Min-max normalization → Gaussian smooth (kernel=31) → γ=1.5 sharpening → re-normalization |
| **Matching** | Class-aware IoU matching between perturbed and original detections |

**Trade-off:** Higher fidelity than gradient methods, but computationally expensive (~1024 forward passes per detection).

### Multi-Scale EigenCAM (Activation-based Saliency)

| Feature | Implementation |
|---|---|
| **Target Layers** | P4 (layer 19, 40×40 — localization) + P5 (layer 22, 20×20 — semantics) |
| **Fusion Weights** | P4: 0.45 (localization), P5: 0.55 (semantic understanding) |
| **Normalization** | Percentile-based (2nd–98th percentile clipping) |
| **Thresholding** | Activations below 0.35 suppressed to zero (removes noise) |
| **Smoothing** | Gaussian blur (kernel=11) post-fusion |
| **Colormap** | JET heatmap overlay on original image |

**Trade-off:** Near real-time execution, but less faithful to the detector's actual reasoning compared to D-RISE.

---

## 💻 Hardware & Performance

| Component | Specification |
|---|---|
| **GPU** | NVIDIA RTX 4070 Laptop GPU (8 GB VRAM) |
| **CUDA** | 12.4 |
| **TensorRT** | 10.16 |
| **PyTorch** | 2.6.0+cu124 |
| **Training Precision** | FP16 (AMP) |
| **Inference Precision** | FP16 (TensorRT engine) |

| Pipeline | Performance |
|---|---|
| TensorRT Detection | Real-time (640×640 input) |
| BoTSORT Tracking | Real-time with visualization overlays |
| EigenCAM XAI | Near real-time per image |
| D-RISE XAI | ~1024 forward passes per target detection |

---

## ⚙️ Configuration System

All paths are managed through a centralized `config.py` module:

```python
from config import *

# Available path constants:
# DATASET_DIR, TRAIN_IMAGES, VAL_IMAGES, TEST_IMAGES, DATA_YAML
# WEIGHTS_DIR, YOLO26_WEIGHTS, TENSORRT_ENGINE
# OUTPUTS_DIR, TRACKING_OUTPUTS, XAI_OUTPUTS, DRISE_OUTPUTS, PLOTS_OUTPUTS
# CONFIGS_DIR, BOTSORT_CONFIG, BYTETRACK_CONFIG
# YOLO26_TRAIN_CONFIG, RTDETR_TRAIN_CONFIG
# VIDEOS_DIR, RUNS_DIR
```

Training and tracker hyperparameters are stored as YAML configs in `configs/training/` and `configs/trackers/` respectively.

---

## 🔮 Future Work

- [ ] ONNX deployment benchmarking (cross-platform inference)
- [ ] DeepSORT vs. BoTSORT comparative evaluation
- [ ] Streamlit / Gradio interactive demo interface
- [ ] Multi-camera tracking support
- [ ] Automated benchmarking and metrics reporting scripts
- [ ] INT8 quantization for edge deployment
- [ ] Re-ID integration for BoTSORT (currently disabled)

---

## 📚 References

1. **D-RISE** — Petsiuk, V., et al. *"Black-box Explanation of Object Detectors via Saliency Maps."* CVPR 2021. [arXiv:2006.03204](https://arxiv.org/abs/2006.03204)
2. **V-RISE** — *"Improving D-RISE for Visual Explanations."* [arXiv:2209.09202](https://arxiv.org/abs/2209.09202)
3. **G-CAME** — *"Gradient-weighted Class Activation Mapping for Object Detection."* [arXiv:2404.13417](https://arxiv.org/html/2404.13417v1)
4. **EigenCAM** — Muhammad, M.B., Yeasin, M. *"Eigen-CAM: Class Activation Map using Principal Components."* IJCNN 2020.
5. **BoTSORT** — Aharon, N., et al. *"BoT-SORT: Robust Associations Multi-Pedestrian Tracking."* 2022. [arXiv:2206.14651](https://arxiv.org/abs/2206.14651)
6. **RT-DETRv2** — Zhao, Y., et al. *"DETRs Beat YOLOs on Real-time Object Detection."* CVPR 2024.
7. **Ultralytics YOLO** — [https://docs.ultralytics.com](https://docs.ultralytics.com)

---

## 📄 License

This project is intended for **educational and research purposes** only. It was developed as part of an internship project. The datasets used are sourced from publicly available repositories (Roboflow, Kaggle).

---

<p align="center">
  <sub>Built with ❤️ using PyTorch, Ultralytics, TensorRT, and OpenCV</sub>
</p>
