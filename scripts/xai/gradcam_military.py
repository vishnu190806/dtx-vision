# gradcam_military.py — FINAL ULTRA VERSION
# Multi-Scale EigenCAM for YOLO26m Military Detection
#
# FINAL FEATURES:
# ✓ YOLO26m compatible
# ✓ Multi-scale EigenCAM
# ✓ P4 + P5 fusion
# ✓ Semantic weighting
# ✓ Percentile normalization
# ✓ Activation threshold masking
# ✓ Cleaner localization
# ✓ Reduced border artifacts
# ✓ Real-time friendly
# ✓ RTX 4070 optimized
# ✓ Production-grade XAI

import os
import sys
import argparse
import random
import warnings
warnings.filterwarnings("ignore")

import cv2
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")

from pathlib import Path
from ultralytics import YOLO

from pytorch_grad_cam import EigenCAM
from pytorch_grad_cam.utils.image import show_cam_on_image

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from config import *

# ─────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────

WEIGHTS = YOLO26_WEIGHTS

TEST_DIR = TEST_IMAGES

OUTPUT_DIR = XAI_OUTPUTS

CONF_THRESH = 0.20
IMG_SIZE = 640

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


CLASS_NAMES = {
    0: "tank",
    1: "armored_vehicle",
    2: "military_aircraft",
    3: "artillery",
    4: "military_truck",
    5: "weapon_emplacement",
}


CLASS_COLORS_RGB = {
    0: (0.95, 0.20, 0.20),
    1: (0.20, 0.60, 0.95),
    2: (0.20, 0.85, 0.40),
    3: (0.95, 0.65, 0.10),
    4: (0.70, 0.30, 0.95),
    5: (0.95, 0.95, 0.20),
}


for d in [
    OUTPUT_DIR,
    f"{OUTPUT_DIR}/single",
]:
    os.makedirs(d, exist_ok=True)


# ─────────────────────────────────────────────────────────────
# YOLO WRAPPER
# ─────────────────────────────────────────────────────────────

class YOLOWrapper(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):

        out = self.model(x)

        if isinstance(out, tuple):
            out = out[0]

        if isinstance(out, list):
            out = out[0]

        return out


# ─────────────────────────────────────────────────────────────
# MODEL
# ─────────────────────────────────────────────────────────────

def load_model():

    print(f"[INFO] Loading: {WEIGHTS}")

    yolo = YOLO(WEIGHTS)

    base_model = yolo.model.to(DEVICE)

    base_model.eval()

    wrapped_model = YOLOWrapper(base_model)

    print(f"[INFO] Device: {DEVICE}")
    print(f"[INFO] Layers: {len(list(base_model.model))}")

    return wrapped_model, yolo, base_model


def get_target_layers(base_model):

    layers = list(base_model.model)

    p4 = layers[19]   # 40x40
    p5 = layers[22]   # 20x20

    print(
        f"[INFO] Multi-scale EigenCAM:\n"
        f"       P4 -> [19]{type(p4).__name__}(40x40)\n"
        f"       P5 -> [22]{type(p5).__name__}(20x20)"
    )

    return [p4, p5]


# ─────────────────────────────────────────────────────────────
# IMAGE PREPROCESSING
# ─────────────────────────────────────────────────────────────

def preprocess_image(img_path):

    bgr_orig = cv2.imread(str(img_path))

    if bgr_orig is None:
        raise ValueError(f"Cannot load: {img_path}")

    orig_shape = bgr_orig.shape

    bgr_r = cv2.resize(
        bgr_orig,
        (IMG_SIZE, IMG_SIZE)
    )

    rgb_r = cv2.cvtColor(
        bgr_r,
        cv2.COLOR_BGR2RGB
    )

    rgb_float = rgb_r.astype(np.float32) / 255.0

    tensor = (
        torch.from_numpy(rgb_float)
        .permute(2, 0, 1)
        .unsqueeze(0)
        .float()
        .to(DEVICE)
    )

    return tensor, rgb_float, orig_shape


# ─────────────────────────────────────────────────────────────
# DETECTION
# ─────────────────────────────────────────────────────────────

def run_inference(yolo, img_path):

    results = yolo.predict(
        str(img_path),
        imgsz=IMG_SIZE,
        conf=CONF_THRESH,
        device=DEVICE,
        verbose=False
    )

    result = results[0]

    detections = []

    if result.boxes is not None and len(result.boxes):

        for box in result.boxes:

            cls = int(box.cls[0].cpu())

            detections.append({
                "xyxy": box.xyxy[0].cpu().numpy(),
                "conf": float(box.conf[0].cpu()),
                "class_id": cls,
                "class_name": CLASS_NAMES[cls],
            })

    return detections


# ─────────────────────────────────────────────────────────────
# CAM NORMALIZATION
# ─────────────────────────────────────────────────────────────

def normalize_cam(cam):

    lo = np.percentile(cam, 2)
    hi = np.percentile(cam, 98)

    cam = np.clip(cam, lo, hi)

    cam = (cam - cam.min()) / (
        cam.max() - cam.min() + 1e-8
    )

    return cam.astype(np.float32)


# ─────────────────────────────────────────────────────────────
# MULTI-SCALE EIGENCAM
# ─────────────────────────────────────────────────────────────

def generate_heatmap(
    model,
    tensor,
    rgb_float,
    target_layers
):

    try:

        cams = []

        # FINAL OPTIMAL WEIGHTS
        # P4 -> localization
        # P5 -> semantics

        weights = [0.45, 0.55]

        for layer, weight in zip(target_layers, weights):

            cam_algo = EigenCAM(
                model=model,
                target_layers=[layer]
            )

            gray_cam = cam_algo(
                input_tensor=tensor,
                targets=None
            )

            if isinstance(gray_cam, tuple):
                gray_cam = gray_cam[0]

            if isinstance(gray_cam, list):
                gray_cam = gray_cam[0]

            cam = np.array(gray_cam)

            if cam.ndim == 3:
                cam = cam[0]

            cam = cv2.resize(
                cam,
                (IMG_SIZE, IMG_SIZE),
                interpolation=cv2.INTER_CUBIC
            )

            cam = normalize_cam(cam)

            cams.append(cam * weight)

        # weighted fusion
        fused = np.sum(cams, axis=0)

        fused = normalize_cam(fused)

        # smoothing
        fused = cv2.GaussianBlur(
            fused,
            (11, 11),
            0
        )

        fused = normalize_cam(fused)

        # FINAL ACTIVATION THRESHOLDING
        # removes weak noisy activations

        fused[fused < 0.35] = 0

        # re-normalize
        fused = normalize_cam(fused)

        overlay = show_cam_on_image(
            rgb_float,
            fused,
            use_rgb=True,
            colormap=cv2.COLORMAP_JET
        )

        return fused, overlay

    except Exception as e:

        print(f"    [WARN] EigenCAM failed: {e}")

        return None, None


# ─────────────────────────────────────────────────────────────
# DRAW BOXES
# ─────────────────────────────────────────────────────────────

def draw_boxes(img, detections, orig_shape):

    out = img.copy()

    oh, ow = orig_shape[:2]

    sx = IMG_SIZE / ow
    sy = IMG_SIZE / oh

    for det in detections:

        x1, y1, x2, y2 = det["xyxy"]

        px1 = int(x1 * sx)
        py1 = int(y1 * sy)

        px2 = int(x2 * sx)
        py2 = int(y2 * sy)

        cls = det["class_id"]

        color = tuple(
            int(c * 255)
            for c in CLASS_COLORS_RGB[cls]
        )

        cv2.rectangle(
            out,
            (px1, py1),
            (px2, py2),
            color[::-1],
            2
        )

        label = (
            f"{det['class_name']} "
            f"{det['conf']:.2f}"
        )

        cv2.putText(
            out,
            label,
            (px1, py1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return out


# ─────────────────────────────────────────────────────────────
# SINGLE IMAGE
# ─────────────────────────────────────────────────────────────

def mode_single(
    yolo,
    model,
    target_layers,
    img_path
):

    print("\n" + "=" * 60)
    print(f"[SINGLE] {img_path}")
    print("=" * 60)

    tensor, rgb_float, orig_shape = preprocess_image(
        img_path
    )

    detections = run_inference(
        yolo,
        img_path
    )

    print(f"  Detections: {len(detections)}")

    for d in detections:
        print(
            f"    → {d['class_name']} "
            f"conf={d['conf']:.3f}"
        )

    cam, overlay = generate_heatmap(
        model,
        tensor,
        rgb_float,
        target_layers
    )

    if overlay is None:
        return

    out = draw_boxes(
        overlay,
        detections,
        orig_shape
    )

    stem = Path(img_path).stem

    out_path = (
        f"{OUTPUT_DIR}/single/"
        f"{stem}_ultra_eigencam.png"
    )

    cv2.imwrite(
        out_path,
        cv2.cvtColor(
            out,
            cv2.COLOR_RGB2BGR
        )
    )

    print(f"  [SAVED] {out_path}")


# ─────────────────────────────────────────────────────────────
# AUTO MODE
# ─────────────────────────────────────────────────────────────

def mode_auto(
    yolo,
    model,
    target_layers,
    n=5
):

    print("\n" + "=" * 60)
    print(f"[AUTO] Selecting {n} images")
    print("=" * 60)

    all_imgs = (
        list(Path(TEST_DIR).glob("*.jpg")) +
        list(Path(TEST_DIR).glob("*.png")) +
        list(Path(TEST_DIR).glob("*.jpeg"))
    )

    random.shuffle(all_imgs)

    selected = []

    for img_path in all_imgs:

        dets = run_inference(
            yolo,
            img_path
        )

        if dets:
            selected.append(img_path)

        if len(selected) >= n:
            break

    for img_path in selected:

        mode_single(
            yolo,
            model,
            target_layers,
            img_path
        )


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

    print("\n" + "=" * 60)
    print(" ULTRA Multi-Scale EigenCAM — YOLO26m ")
    print("=" * 60)

    model, yolo, base_model = load_model()

    target_layers = get_target_layers(
        base_model
    )

    if args.image:

        mode_single(
            yolo,
            model,
            target_layers,
            args.image
        )

    else:

        mode_auto(
            yolo,
            model,
            target_layers,
            n=args.n
        )

    print(f"\n[COMPLETE] → {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()