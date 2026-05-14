"""
train.py — Military Object Detection Training Launcher
Trains YOLO26 (primary) and RT-DETRv2 (comparison) sequentially.
Run: python scripts/train.py --model yolo26
     python scripts/train.py --model rtdetr
     python scripts/train.py --model both
"""

import argparse
import time
import torch
from pathlib import Path
from ultralytics import YOLO
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from config import *
# ── Paths ──────────────────────────────────────────────────────────────────────
YOLO_CFG = YOLO26_TRAIN_CONFIG

RTDETR_CFG = RTDETR_TRAIN_CONFIG

IMAGE_EXTS = ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")


def count_images(folder: Path) -> int:
    return sum(len(list(folder.glob(ext))) for ext in IMAGE_EXTS)


def check_environment():
    """Verify GPU and dataset are ready before training."""
    print("\n" + "="*60)
    print("  Environment Check")
    print("="*60)

    # GPU
    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        vram_gb = gpu.total_memory / 1e9
        print(f"  ✓ GPU : {gpu.name}")
        print(f"  ✓ VRAM: {vram_gb:.1f} GB")
        if vram_gb < 6:
            print("  ⚠ Less than 6GB VRAM — consider reducing batch size")
    else:
        print("  ✗ No GPU found — training will be very slow!")
        raise SystemExit("Aborting: GPU required.")
    
    print(f"  ✓ data.yaml: {DATA_YAML}")

    # Dataset
    assert DATA_YAML.exists(), f"data.yaml not found at {DATA_YAML}"
    train_n = count_images(TRAIN_IMAGES)
    val_n   = count_images(VAL_IMAGES)
    test_n  = count_images(TEST_IMAGES)
    print(f"  ✓ Dataset: train={train_n}, val={val_n}, test={test_n}")
    if train_n == 0:
        raise SystemExit("Aborting: No training images found.")
    print("="*60 + "\n")


def train_yolo26():
    print("\n" + "="*60)
    print("  Training: YOLO26x (Primary Model)")
    print("="*60 + "\n")

    # yolo26x.pt auto-downloads from Ultralytics on first run
    model = YOLO("yolo26m.pt")

    start = time.time()
    results = model.train(
        cfg=str(YOLO_CFG),
        data=str(DATA_YAML),
    )
    elapsed = (time.time() - start) / 3600
    print(f"\n✓ YOLO26 training complete in {elapsed:.2f} hours")
    print(f"  Best weights: {results.save_dir}/weights/best.pt")
    return results


def train_rtdetr():
    print("\n" + "="*60)
    print("  Training: RT-DETRv2 (Comparison Model)")
    print("="*60 + "\n")

    # YOLO() wrapper handles RT-DETR natively in Ultralytics
    # rtdetr-l.pt auto-downloads from Ultralytics on first run
    # Note: amp=True for now is set in rtdetr_train.yaml to check/prevent NaN instability
    model = YOLO("rtdetr-l.pt")

    start = time.time()
    results = model.train(
        cfg=str(RTDETR_CFG),
        data=str(DATA_YAML),
    )
    elapsed = (time.time() - start) / 3600
    print(f"\n✓ RT-DETRv2 training complete in {elapsed:.2f} hours")
    print(f"  Best weights: {results.save_dir}/weights/best.pt")
    return results


def main():
    parser = argparse.ArgumentParser(description="Military Object Detection Trainer")
    parser.add_argument(
        "--model",
        choices=["yolo26", "rtdetr", "both"],
        default="yolo26",
        help="Which model to train (default: yolo26)"
    )
    args = parser.parse_args()

    check_environment()

    if args.model == "yolo26":
        train_yolo26()

    elif args.model == "rtdetr":
        train_rtdetr()

    elif args.model == "both":
        print("Training both models sequentially...")
        train_yolo26()
        print("\nStarting RT-DETRv2 after YOLO26...\n")
        train_rtdetr()
        print("\n✓ Both models trained successfully!")


if __name__ == "__main__":
    main()
