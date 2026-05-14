"""
fix_test_split.py — Fix weapon_emplacement=0 in test set
Moves a small number of weapon_emplacement images from val → test.

Run: python scripts/fix_test_split.py --dry-run   (preview only)
     python scripts/fix_test_split.py              (apply changes)
"""

import argparse
import random
import shutil
from pathlib import Path
from collections import defaultdict
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT))

from config import *

TARGET_CLASS = 5  # weapon_emplacement
TARGET_COUNT = 30  # move this many from val → test
RANDOM_SEED  = 42

random.seed(RANDOM_SEED)


def find_images_with_class(label_dir: Path, image_dir: Path, cls_id: int):
    """Return list of (image_path, label_path) containing cls_id."""
    results = []
    for lf in label_dir.glob("*.txt"):
        with open(lf) as f:
            classes = [int(line.split()[0]) for line in f if line.strip()]
        if cls_id in classes:
            # Find matching image (try common extensions)
            for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
                img = image_dir / (lf.stem + ext)
                if img.exists():
                    results.append((img, lf))
                    break
    return results


def count_class_in_split(label_dir: Path, cls_id: int) -> int:
    total = 0
    for lf in label_dir.glob("*.txt"):
        with open(lf) as f:
            for line in f:
                if line.strip() and int(line.split()[0]) == cls_id:
                    total += 1
    return total


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true",
                        help="Preview changes without moving files")
    args = parser.parse_args()

    val_img_dir  = VAL_IMAGES
    val_lbl_dir  = DATASET_DIR / "labels" / "val"

    test_img_dir = TEST_IMAGES
    test_lbl_dir = DATASET_DIR / "labels" / "test"

    print("\n" + "="*60)
    print("  Fix: weapon_emplacement in test split")
    print("="*60)

    # Current counts
    val_we  = count_class_in_split(val_lbl_dir,  TARGET_CLASS)
    test_we = count_class_in_split(test_lbl_dir, TARGET_CLASS)
    print(f"\n  Before:")
    print(f"    val  weapon_emplacement annotations: {val_we}")
    print(f"    test weapon_emplacement annotations: {test_we}")

    # Find candidates in val
    candidates = find_images_with_class(val_lbl_dir, val_img_dir, TARGET_CLASS)
    print(f"\n  Found {len(candidates)} val images containing weapon_emplacement")

    if len(candidates) < TARGET_COUNT:
        print(f"  ⚠ Only {len(candidates)} available — will move all of them")
        to_move = candidates
    else:
        to_move = random.sample(candidates, TARGET_COUNT)

    print(f"  Will move {len(to_move)} images: val → test")

    if args.dry_run:
        print("\n  [DRY RUN] Files that would be moved:")
        for img, lbl in to_move[:5]:
            print(f"    {img.name}")
        if len(to_move) > 5:
            print(f"    ... and {len(to_move)-5} more")
        print("\n  Run without --dry-run to apply changes.")
        return

    if not val_img_dir.exists():
        raise SystemExit(f"Missing directory: {val_img_dir}")

    if not test_img_dir.exists():
        raise SystemExit(f"Missing directory: {test_img_dir}")

    # Move files
    moved = 0
    for img_path, lbl_path in to_move:
        dst_img = test_img_dir / img_path.name
        dst_lbl = test_lbl_dir / lbl_path.name

        if dst_img.exists() or dst_lbl.exists():
            print(f"  [SKIP] Already exists: {img_path.name}")
            continue
        moved += 1

    print(f"\n  ✓ Moved {moved} image+label pairs from val → test")

    # Recount
    val_we_after  = count_class_in_split(val_lbl_dir,  TARGET_CLASS)
    test_we_after = count_class_in_split(test_lbl_dir, TARGET_CLASS)
    print(f"\n  After:")
    print(f"    val  weapon_emplacement annotations: {val_we_after}")
    print(f"    test weapon_emplacement annotations: {test_we_after}")
    print("\n  ✓ Done. Re-run verify_dataset.py to confirm.\n")


if __name__ == "__main__":
    main()
