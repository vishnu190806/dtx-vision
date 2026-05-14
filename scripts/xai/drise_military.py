# drise_military_ultra.py
#
# ULTRA D-RISE for YOLO26m
# Research-grade detector explainability
#
# Improvements over basic D-RISE:
# ✓ soft Gaussian masks
# ✓ random offset masks
# ✓ anti-grid artifacts
# ✓ smoother saliency
# ✓ confidence-weighted attribution
# ✓ IoU matching
# ✓ high-resolution perturbations
# ✓ adaptive normalization
# ✓ RTX 4070 optimized
#
# Based on:
# D-RISE (CVPR 2021)
# VRISE improvements
# Recent perturbation saliency research
#
# References:
# D-RISE paper:
# https://arxiv.org/abs/2006.03204
#
# VRISE:
# https://arxiv.org/abs/2209.09202
#
# G-CAME comparison:
# https://arxiv.org/html/2404.13417v1

import os
import cv2
import sys
import time
import random
import argparse
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")

from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent.parent

sys.path.append(str(ROOT))

from config import *

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

WEIGHTS = YOLO26_WEIGHTS

TEST_DIR = TEST_IMAGES

OUTPUT_DIR = DRISE_OUTPUTS

IMG_SIZE = 640

CONF_THRESH = 0.20

DEVICE = "cuda"

# ULTRA SETTINGS

NUM_MASKS = 1024

MASK_GRID = 32

MASK_PROB = 0.5

GAUSSIAN_MASKS = True

SMOOTH_KERNEL = 31

HEATMAP_ALPHA = 0.35


CLASS_NAMES = {
    0: "tank",
    1: "armored_vehicle",
    2: "military_aircraft",
    3: "artillery",
    4: "military_truck",
    5: "weapon_emplacement",
}


CLASS_COLORS = {
    0: (255, 80, 80),
    1: (80, 180, 255),
    2: (80, 255, 120),
    3: (255, 180, 80),
    4: (180, 80, 255),
    5: (255, 255, 80),
}


for d in [
    OUTPUT_DIR,
    f"{OUTPUT_DIR}/single",
]:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print(" ULTRA D-RISE — YOLO26m ")
print("=" * 60)

print(f"[INFO] Loading: {WEIGHTS}")

model = YOLO(WEIGHTS)

print(f"[INFO] Device: {DEVICE}")
print(f"[INFO] NUM_MASKS: {NUM_MASKS}")
print(f"[INFO] MASK_GRID: {MASK_GRID}")


# ─────────────────────────────────────────────────────────────
# IOU
# ─────────────────────────────────────────────────────────────

def compute_iou(boxA, boxB):

    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])

    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    interW = max(0, xB - xA)
    interH = max(0, yB - yA)

    interArea = interW * interH

    boxAArea = (
        (boxA[2] - boxA[0]) *
        (boxA[3] - boxA[1])
    )

    boxBArea = (
        (boxB[2] - boxB[0]) *
        (boxB[3] - boxB[1])
    )

    union = (
        boxAArea +
        boxBArea -
        interArea +
        1e-6
    )

    return interArea / union


# ─────────────────────────────────────────────────────────────
# SOFT RANDOM MASKS
# ─────────────────────────────────────────────────────────────

def generate_mask():

    grid = (
        np.random.rand(MASK_GRID, MASK_GRID)
        < MASK_PROB
    ).astype(np.float32)

    cell_size = IMG_SIZE // MASK_GRID

    up_h = (MASK_GRID + 1) * cell_size
    up_w = (MASK_GRID + 1) * cell_size

    mask = cv2.resize(
        grid,
        (up_w, up_h),
        interpolation=cv2.INTER_CUBIC
    )

    # random crop offset
    x = np.random.randint(0, cell_size)
    y = np.random.randint(0, cell_size)

    mask = mask[
        y:y + IMG_SIZE,
        x:x + IMG_SIZE
    ]

    if GAUSSIAN_MASKS:

        mask = cv2.GaussianBlur(
            mask,
            (21, 21),
            0
        )

    mask = np.clip(mask, 0, 1)

    return mask.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# DETECTION
# ─────────────────────────────────────────────────────────────

def detect(image):

    results = model.predict(
        image,
        imgsz=IMG_SIZE,
        conf=CONF_THRESH,
        device=DEVICE,
        verbose=False
    )

    r = results[0]

    detections = []

    if r.boxes is not None and len(r.boxes):

        for box in r.boxes:

            detections.append({
                "xyxy": box.xyxy[0].cpu().numpy(),
                "conf": float(box.conf[0].cpu()),
                "cls": int(box.cls[0].cpu()),
            })

    return detections


# ─────────────────────────────────────────────────────────────
# D-RISE
# ─────────────────────────────────────────────────────────────

def drise(image, target_det):

    h, w = image.shape[:2]

    saliency = np.zeros(
        (h, w),
        dtype=np.float32
    )

    target_box = target_det["xyxy"]

    target_cls = target_det["cls"]

    print("\n  [INFO] Running ULTRA D-RISE")

    start = time.time()

    for i in range(NUM_MASKS):

        mask = generate_mask()

        masked = (
            image.astype(np.float32) *
            mask[..., None]
        ).astype(np.uint8)

        detections = detect(masked)

        score = 0.0

        for det in detections:

            if det["cls"] != target_cls:
                continue

            iou = compute_iou(
                target_box,
                det["xyxy"]
            )

            conf = det["conf"]

            # stronger weighting
            det_score = (
                (iou ** 1.5) *
                (conf ** 2.0)
            )

            score = max(
                score,
                det_score
            )

        saliency += (
            mask * score
        )

        if (i + 1) % 64 == 0:

            elapsed = time.time() - start

            print(
                f"    {i+1}/{NUM_MASKS} "
                f"elapsed={elapsed:.1f}s"
            )

    # normalize

    saliency -= saliency.min()

    saliency /= (
        saliency.max() + 1e-8
    )

    # heavy smoothing

    saliency = cv2.GaussianBlur(
        saliency,
        (SMOOTH_KERNEL, SMOOTH_KERNEL),
        0
    )

    # sharpen dynamic range

    saliency = saliency ** 1.5

    saliency -= saliency.min()

    saliency /= (
        saliency.max() + 1e-8
    )

    return saliency.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# VISUALIZATION
# ─────────────────────────────────────────────────────────────

def overlay_heatmap(image, saliency):

    heatmap = np.uint8(
        255 * saliency
    )

    heatmap = cv2.applyColorMap(
        heatmap,
        cv2.COLORMAP_JET
    )

    overlay = cv2.addWeighted(
        image,
        1.0 - HEATMAP_ALPHA,
        heatmap,
        HEATMAP_ALPHA,
        0
    )

    return overlay


def draw_boxes(image, detections):

    out = image.copy()

    for det in detections:

        x1, y1, x2, y2 = map(
            int,
            det["xyxy"]
        )

        cls = det["cls"]

        color = CLASS_COLORS[cls]

        cv2.rectangle(
            out,
            (x1, y1),
            (x2, y2),
            color,
            2
        )

        label = (
            f"{CLASS_NAMES[cls]} "
            f"{det['conf']:.2f}"
        )

        cv2.putText(
            out,
            label,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255,255,255),
            1,
            cv2.LINE_AA
        )

    return out


# ─────────────────────────────────────────────────────────────
# SINGLE IMAGE
# ─────────────────────────────────────────────────────────────

def process_image(img_path):

    print("\n" + "=" * 60)
    print(f"[IMAGE] {img_path}")
    print("=" * 60)

    image = cv2.imread(str(img_path))

    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    detections = detect(image)

    print(f"  Detections: {len(detections)}")

    if not detections:
        return

    for i, det in enumerate(detections):

        print(
            f"    {i+1}. "
            f"{CLASS_NAMES[det['cls']]} "
            f"conf={det['conf']:.3f}"
        )

    # highest confidence target

    target = max(
        detections,
        key=lambda x: x["conf"]
    )

    print(
        f"\n  [TARGET] "
        f"{CLASS_NAMES[target['cls']]} "
        f"conf={target['conf']:.3f}"
    )

    saliency = drise(
        image,
        target
    )

    overlay = overlay_heatmap(
        image,
        saliency
    )

    overlay = draw_boxes(
        overlay,
        detections
    )

    stem = Path(img_path).stem

    out_path = (
        f"{OUTPUT_DIR}/single/"
        f"{stem}_ultra_drise.png"
    )

    cv2.imwrite(
        out_path,
        overlay
    )

    print(f"\n  [SAVED] {out_path}")


# ─────────────────────────────────────────────────────────────
# AUTO MODE
# ─────────────────────────────────────────────────────────────

def auto_mode(n=5):

    print("\n" + "=" * 60)
    print(f"[AUTO] Selecting {n} images")
    print("=" * 60)

    imgs = (
        list(Path(TEST_DIR).glob("*.jpg")) +
        list(Path(TEST_DIR).glob("*.png")) +
        list(Path(TEST_DIR).glob("*.jpeg"))
    )

    random.shuffle(imgs)

    selected = []

    for p in imgs:

        image = cv2.imread(str(p))

        image = cv2.resize(
            image,
            (IMG_SIZE, IMG_SIZE)
        )

        dets = detect(image)

        if dets:
            selected.append(p)

        if len(selected) >= n:
            break

    for p in selected:
        process_image(p)


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--image",
        type=str,
        default=None
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="auto",
        choices=["auto", "single"]
    )

    parser.add_argument(
        "--n",
        type=int,
        default=5
    )

    args = parser.parse_args()

    if args.image:

        process_image(args.image)

    else:

        auto_mode(args.n)

    print(f"\n[COMPLETE] → {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()