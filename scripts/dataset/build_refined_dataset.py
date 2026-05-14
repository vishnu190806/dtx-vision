import os
import shutil
from pathlib import Path
from collections import Counter

# ============================================================
# PATHS
# ============================================================

from config import *

CURRENT_DATASET = ROOT / "dataset"

FULL_DATASET = (
    ROOT /
    "dataset_full_backup/dataset"
)

OUTPUT_DATASET = DATASET_DIR

# ============================================================
# CLASS DEFINITIONS
# ============================================================

CLASS_NAMES = {
    0: "tank",
    1: "armored_vehicle",
    2: "military_aircraft",
    3: "artillery",
    4: "military_truck",
    5: "weapon_emplacement"
}

# Weak classes we want to strengthen
TARGET_CLASSES = {3, 4, 5}

# Desired target counts
TARGET_COUNTS = {
    3: 1000,   # artillery
    4: 1200,   # military_truck
    5: 1200    # weapon_emplacement
}

IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

# ============================================================
# HELPERS
# ============================================================

def ensure_dirs():
    for split in ["train", "val", "test"]:
        (OUTPUT_DATASET / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DATASET / "labels" / split).mkdir(parents=True, exist_ok=True)

def copy_current_dataset():

    print("\n[1/5] Copying current dataset...")

    for split in ["train", "val", "test"]:

        src_img = CURRENT_DATASET / "images" / split
        src_lbl = CURRENT_DATASET / "labels" / split

        dst_img = OUTPUT_DATASET / "images" / split
        dst_lbl = OUTPUT_DATASET / "labels" / split

        for file in src_img.iterdir():
            shutil.copy2(file, dst_img / file.name)

        for file in src_lbl.iterdir():
            shutil.copy2(file, dst_lbl / file.name)

    print("✓ Current dataset copied")

def parse_label_file(label_path):

    classes = set()

    if not label_path.exists():
        return classes

    with open(label_path, "r") as f:
        lines = f.readlines()

    for line in lines:

        parts = line.strip().split()

        if len(parts) >= 5:
            cls = int(parts[0])
            classes.add(cls)

    return classes

def count_current_classes():

    counts = Counter()

    train_labels = OUTPUT_DATASET / "labels" / "train"

    for lbl in train_labels.glob("*.txt"):

        with open(lbl, "r") as f:
            lines = f.readlines()

        for line in lines:

            parts = line.strip().split()

            if len(parts) >= 5:
                cls = int(parts[0])
                counts[cls] += 1

    return counts

def find_image_for_label(label_path, image_dir):

    stem = label_path.stem

    for ext in IMAGE_EXTS:

        candidate = image_dir / f"{stem}{ext}"

        if candidate.exists():
            return candidate

    return None

def add_weak_class_samples():

    print("\n[2/5] Adding weak-class refinement samples...")

    current_counts = count_current_classes()

    print("\nCurrent class counts:")

    for cls_id, cls_name in CLASS_NAMES.items():
        print(f"{cls_name:20s}: {current_counts[cls_id]}")

    added_counts = Counter()

    full_train_labels = FULL_DATASET / "labels" / "train"
    full_train_images = FULL_DATASET / "images" / "train"

    refined_train_labels = OUTPUT_DATASET / "labels" / "train"
    refined_train_images = OUTPUT_DATASET / "images" / "train"

    existing_files = set([x.stem for x in refined_train_labels.glob("*.txt")])

    for lbl_file in full_train_labels.glob("*.txt"):

        if lbl_file.stem in existing_files:
            continue

        classes = parse_label_file(lbl_file)

        relevant = classes.intersection(TARGET_CLASSES)

        if not relevant:
            continue

        should_add = False

        for cls in relevant:

            total_after = current_counts[cls] + added_counts[cls]

            if total_after < TARGET_COUNTS[cls]:
                should_add = True
                break

        if not should_add:
            continue

        img_file = find_image_for_label(lbl_file, full_train_images)

        if img_file is None:
            continue

        shutil.copy2(lbl_file, refined_train_labels / lbl_file.name)
        shutil.copy2(img_file, refined_train_images / img_file.name)

        with open(lbl_file, "r") as f:
            lines = f.readlines()

        for line in lines:

            parts = line.strip().split()

            if len(parts) >= 5:
                cls = int(parts[0])
                added_counts[cls] += 1

    print("\nAdded refinement samples:")

    for cls_id in TARGET_CLASSES:
        print(f"{CLASS_NAMES[cls_id]:20s}: +{added_counts[cls_id]}")

def copy_data_yaml():

    print("\n[3/5] Creating data.yaml...")

    yaml_content = f"""
path: {OUTPUT_DATASET}
train: images/train
val: images/val
test: images/test

names:
  0: tank
  1: armored_vehicle
  2: military_aircraft
  3: artillery
  4: military_truck
  5: weapon_emplacement
"""

    with open(OUTPUT_DATASET / "data.yaml", "w") as f:
        f.write(yaml_content.strip())

    print("✓ data.yaml created")

def print_final_stats():

    print("\n[4/5] Final dataset statistics")

    counts = count_current_classes()

    total = sum(counts.values())

    print("\nFinal class distribution:\n")

    for cls_id, cls_name in CLASS_NAMES.items():
        print(f"{cls_name:20s}: {counts[cls_id]}")

    print(f"\nTotal annotations: {total}")

def main():

    print("=" * 60)
    print("MILITARY DATASET REFINEMENT BUILDER")
    print("=" * 60)

    ensure_dirs()

    copy_current_dataset()

    add_weak_class_samples()

    copy_data_yaml()

    print_final_stats()

    print("\n[5/5] COMPLETE")

    print(f"\nRefined dataset created at:")
    print(OUTPUT_DATASET)

    print("\nRecommended next training command:\n")

    print(
        "yolo train "
        "model=runs/detect/results/yolo26/run1-6/weights/best.pt "
        "data=dataset_refined/data.yaml "
        "epochs=15 "
        "freeze=10 "
        "lr0=0.0001 "
        "imgsz=640 "
        "batch=8"
    )

if __name__ == "__main__":
    main()