"""
verify_dataset.py — Dataset health check + visualization
Run before training to confirm everything is in order.
Run: python scripts/verify_dataset.py
"""

import os
import random
import yaml
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path
from collections import defaultdict
from PIL import Image
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from config import *
RESULTS_DIR.mkdir(exist_ok=True)
# ── Config ─────────────────────────────────────────────────────────────────────
with open(DATA_YAML) as f:
    cfg = yaml.safe_load(f)

CLASS_NAMES = cfg["names"]  # dict {0: 'tank', 1: ...}
SPLITS      = ["train", "val", "test"]
COLORS      = ["#e74c3c","#3498db","#2ecc71","#f39c12","#9b59b6","#1abc9c"]


# ── 1. Count annotations per class per split ───────────────────────────────────
def count_annotations():
    print("\n" + "="*60)
    print("  Annotation Counts per Class per Split")
    print("="*60)

    totals = defaultdict(int)
    split_data = {}

    for split in SPLITS:
        label_dir = DATASET_DIR / "labels" / split
        counts = defaultdict(int)

        for lf in label_dir.glob("*.txt"):
            with open(lf) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        cls = int(line.split()[0])
                        counts[cls] += 1
                        totals[cls] += 1

        split_data[split] = counts
        print(f"\n  [{split.upper()}]")
        for cid, cname in CLASS_NAMES.items():
            print(f"    {cname:<22} : {counts[cid]:>6}")

    print(f"\n  [TOTAL]")
    for cid, cname in CLASS_NAMES.items():
        print(f"    {cname:<22} : {totals[cid]:>6}")

    return split_data, totals


# ── 2. Plot class distribution bar chart ──────────────────────────────────────
def plot_class_distribution(totals):
    names  = [CLASS_NAMES[i] for i in range(len(CLASS_NAMES))]
    counts = [totals[i] for i in range(len(CLASS_NAMES))]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, counts, color=COLORS, edgecolor="black", linewidth=0.5)

    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"{count:,}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_title("Class Distribution — Full Dataset", fontsize=14, fontweight="bold")
    ax.set_xlabel("Class")
    ax.set_ylabel("Annotation Count")
    ax.set_yscale("log")  # Log scale to show imbalance clearly
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x):,}"))
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()

    out = RESULTS_DIR / "class_distribution.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"\n  ✓ Class distribution plot saved → {out}")


# ── 3. Sample image visualization with bounding boxes ─────────────────────────
def visualize_samples(n=12):
    img_dir   = TRAIN_IMAGES
    label_dir = DATASET_DIR / "labels" / "train"

    all_imgs = list(img_dir.glob("*.[jp][pn]g"))

    if not all_imgs:
        raise SystemExit(f"No images found in {img_dir}")

    samples = random.sample(all_imgs, min(n, len(all_imgs)))

    cols = 4
    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, rows * 4))
    axes = axes.flatten()

    for ax, img_path in zip(axes, samples):
        img = Image.open(img_path).convert("RGB")
        W, H = img.size
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(img_path.name[:30], fontsize=7)

        lf = label_dir / (img_path.stem + ".txt")
        if lf.exists():
            with open(lf) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
                    x1 = (cx - bw/2) * W
                    y1 = (cy - bh/2) * H
                    rect = patches.Rectangle(
                        (x1, y1), bw*W, bh*H,
                        linewidth=2, edgecolor=COLORS[cls % len(COLORS)],
                        facecolor="none"
                    )
                    ax.add_patch(rect)
                    ax.text(x1, y1 - 3, CLASS_NAMES[cls],
                            fontsize=7, color="white",
                            bbox=dict(facecolor=COLORS[cls % len(COLORS)],
                                      alpha=0.8, pad=1))

    # Hide unused axes
    for ax in axes[len(samples):]:
        ax.axis("off")

    plt.suptitle("Sample Training Images with Annotations", fontsize=13, fontweight="bold")
    plt.tight_layout()

    out = RESULTS_DIR / "sample_annotations.png"
    plt.savefig(out, dpi=150)
    plt.close()
    print(f"  ✓ Sample annotation visualization saved → {out}")


# ── 4. Image size distribution ─────────────────────────────────────────────────
def check_image_sizes():
    print("\n  Checking image sizes (sample of 500)...")
    img_dir = TRAIN_IMAGES
    all_imgs = list(img_dir.glob("*.[jp][pn]g"))

    if not all_imgs:
        raise SystemExit(f"No images found in {img_dir}")

    samples = random.sample(all_imgs, min(500, len(all_imgs)))

    sizes = []
    for p in samples:
        try:
            with Image.open(p) as im:
                sizes.append(im.size)
        except Exception:
            pass

    widths  = [s[0] for s in sizes]
    heights = [s[1] for s in sizes]
    print(f"    Width  — min:{min(widths)}, max:{max(widths)}, mean:{np.mean(widths):.0f}")
    print(f"    Height — min:{min(heights)}, max:{max(heights)}, mean:{np.mean(heights):.0f}")

    non_standard = [(w,h) for w,h in sizes if w != 640 or h != 640]
    if non_standard:
        print(f"    ⚠ {len(non_standard)}/{len(sizes)} sampled images are not 640×640 (YOLO will resize automatically)")
    else:
        print(f"    ✓ All sampled images are 640×640")


# ── Main ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Military Dataset Verification")
    print("="*60)

    split_data, totals = count_annotations()
    plot_class_distribution(totals)
    visualize_samples(n=12)
    check_image_sizes()

    print("\n" + "="*60)
    print("  ✓ Verification complete. Check results/ for plots.")
    print("="*60 + "\n")
