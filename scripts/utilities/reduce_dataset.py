"""
reduce_dataset.py — Create smaller training subset for quick experiments

Run:
    python scripts/reduce_dataset.py
"""

import random
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from config import *

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────

random.seed(42)

TARGET_IMAGES = 15000

TRAIN_LABELS = DATASET_DIR / "labels" / "train"

NEW_IMG = DATASET_DIR / "images" / "train_reduced"
NEW_LBL = DATASET_DIR / "labels" / "train_reduced"

IMAGE_EXTS = [
    "*.jpg",
    "*.jpeg",
    "*.png",
    "*.JPG",
    "*.JPEG",
    "*.PNG"
]

# ─────────────────────────────────────────────────────────────
# Collect images
# ─────────────────────────────────────────────────────────────

imgs = []

for ext in IMAGE_EXTS:
    imgs.extend(TRAIN_IMAGES.glob(ext))

print(f"\nOriginal images: {len(imgs)}")

if len(imgs) < TARGET_IMAGES:
    raise SystemExit(
        f"Requested {TARGET_IMAGES} images "
        f"but only found {len(imgs)}"
    )

selected = random.sample(imgs, TARGET_IMAGES)

# ─────────────────────────────────────────────────────────────
# Create output dirs
# ─────────────────────────────────────────────────────────────

NEW_IMG.mkdir(parents=True, exist_ok=True)
NEW_LBL.mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────
# Copy image-label pairs
# ─────────────────────────────────────────────────────────────

count = 0
skipped = 0

for img_path in selected:

    stem = img_path.stem
    lbl_path = TRAIN_LABELS / f"{stem}.txt"

    if not lbl_path.exists():
        skipped += 1
        continue

    dst_img = NEW_IMG / img_path.name
    dst_lbl = NEW_LBL / lbl_path.name

    if dst_img.exists() or dst_lbl.exists():
        print(f"[SKIP] Already exists: {img_path.name}")
        skipped += 1
        continue

    shutil.copy2(img_path, dst_img)
    shutil.copy2(lbl_path, dst_lbl)

    count += 1

# ─────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("  Reduced Dataset Creation Complete")
print("=" * 60)

print(f"  Copied : {count} image-label pairs")
print(f"  Skipped: {skipped}")

print(f"\n  Images → {NEW_IMG}")
print(f"  Labels → {NEW_LBL}")

print("=" * 60 + "\n")