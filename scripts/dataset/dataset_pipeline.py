"""
Military Object Detection — Master Dataset Pipeline
Extracts, remaps, merges and verifies all 3 datasets into 6 unified classes.

FINAL 6 CLASSES:
  0: tank
  1: armored_vehicle
  2: military_aircraft
  3: artillery
  4: military_truck
  5: weapon_emplacement
"""

import os, zipfile, shutil, random
from pathlib import Path
from collections import defaultdict

# ── CONFIG ────────────────────────────────────────────────────────────────────
from config import ROOT

PROJECT_ROOT = ROOT

DOWNLOADS = Path("/mnt/c/Users/Vishnu/Downloads")

RAW_DIR = PROJECT_ROOT / "dataset/raw"

FINAL_DIR = PROJECT_ROOT / "dataset"

ZIP_FILES = {
    "ds1_22k" : DOWNLOADS / "military object dataset22-34.yolo26.zip",
    "ds2_7k"  : DOWNLOADS / "Military objects in military environments.zip",
    "ds3_26k" : DOWNLOADS / "archive.zip",
}

# ── OUR TARGET CLASSES ────────────────────────────────────────────────────────
TARGET_CLASSES = {
    0: "tank",
    1: "armored_vehicle",
    2: "military_aircraft",
    3: "artillery",
    4: "military_truck",
    5: "weapon_emplacement",
}

# ── CLASS MAPS: old_class_id → new_class_id  (-1 = discard) ──────────────────

# Dataset 1: military object dataset22-34 (8 classes)
# 0:camouflage_soldier
# 1:civilian_vehicle
# 2:military_aircraft
# 3:military_tank
# 4:military_vehicle
# 5:military_warship
# 6:soldier
# 7:weapon

MAP_DS1 = {
    0: -1,  # camouflage_soldier → DISCARD
    1: -1,  # civilian_vehicle   → DISCARD
    2: 2,   # military_aircraft  → military_aircraft
    3: 0,   # military_tank      → tank
    4: 1,   # military_vehicle   → armored_vehicle
    5: -1,  # military_warship   → DISCARD
    6: -1,  # soldier            → DISCARD
    7: 5,   # weapon             → weapon_emplacement
}

# Dataset 2: Military objects in military environments
# 0:tank
# 1:drone
# 2:soldier
# 3:civilian

MAP_DS2 = {
    0: 0,   # tank     → tank
    1: -1,  # drone    → DISCARD
    2: -1,  # soldier  → DISCARD
    3: -1,  # civilian → DISCARD
}

# Dataset 3: Kaggle 12 classes
# 0:camouflage_soldier
# 1:weapon
# 2:military_tank
# 3:military_truck
# 4:military_vehicle
# 5:civilian
# 6:soldier
# 7:civilian_vehicle
# 8:military_artillery
# 9:trench
# 10:military_aircraft
# 11:military_warship

MAP_DS3 = {
    0:  -1, # camouflage_soldier → DISCARD
    1:  5,  # weapon             → weapon_emplacement
    2:  0,  # military_tank      → tank
    3:  4,  # military_truck     → military_truck
    4:  1,  # military_vehicle   → armored_vehicle
    5:  -1, # civilian           → DISCARD
    6:  -1, # soldier            → DISCARD
    7:  -1, # civilian_vehicle   → DISCARD
    8:  3,  # military_artillery → artillery
    9:  -1, # trench             → DISCARD
    10: 2,  # military_aircraft  → military_aircraft
    11: -1, # military_warship   → DISCARD
}

# ── STATS TRACKER ─────────────────────────────────────────────────────────────
stats = {
    "total_images_raw"      : 0,
    "total_images_kept"     : 0,
    "total_images_discarded": 0,
    "labels_per_class"      : defaultdict(int),
    "per_dataset"           : {},
}

# ── HELPER FUNCTIONS ──────────────────────────────────────────────────────────

def remap_label_file(src_path, dst_path, class_map):
    """
    Read YOLO label file and remap class IDs.
    """

    kept_lines = []

    try:
        with open(src_path, 'r') as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                parts = line.split()

                old_id = int(parts[0])

                new_id = class_map.get(old_id, -1)

                if new_id == -1:
                    continue

                new_line = f"{new_id} {' '.join(parts[1:])}"

                kept_lines.append(new_line)

                stats["labels_per_class"][TARGET_CLASSES[new_id]] += 1

    except Exception as e:
        print(f"    ⚠ Could not read {src_path}: {e}")
        return 0

    if kept_lines:
        dst_path.parent.mkdir(parents=True, exist_ok=True)

        with open(dst_path, 'w') as f:
            f.write('\n'.join(kept_lines) + '\n')

    return len(kept_lines)


def process_split(
    zip_ref,
    names_in_zip,
    img_prefix,
    lbl_prefix,
    split_name,
    class_map,
    ds_name,
    img_exts=('.jpg','.jpeg','.png')
):
    """
    Process one dataset split.
    """

    kept = 0
    discarded = 0

    label_lookup = {}

    for n in names_in_zip:
        if n.startswith(lbl_prefix) and n.endswith('.txt'):
            stem = Path(n).stem
            label_lookup[stem] = n

    img_list = [
        n for n in names_in_zip
        if n.startswith(img_prefix)
        and n.lower().endswith(img_exts)
    ]

    print(f"    [{split_name}] {len(img_list)} images found in zip")

    for img_zip_path in img_list:

        img_stem = Path(img_zip_path).stem
        img_ext  = Path(img_zip_path).suffix

        safe_stem = f"{ds_name}_{img_stem}"

        dst_img = FINAL_DIR / "images" / split_name / f"{safe_stem}{img_ext}"
        dst_lbl = FINAL_DIR / "labels" / split_name / f"{safe_stem}.txt"

        lbl_zip_path = label_lookup.get(img_stem)

        if lbl_zip_path is None:
            discarded += 1
            continue

        import tempfile

        with tempfile.NamedTemporaryFile(
            suffix='.txt',
            delete=False,
            mode='wb'
        ) as tmp:

            tmp.write(zip_ref.read(lbl_zip_path))
            tmp_path = Path(tmp.name)

        n_kept = remap_label_file(tmp_path, dst_lbl, class_map)

        tmp_path.unlink()

        if n_kept == 0:
            discarded += 1
            continue

        dst_img.parent.mkdir(parents=True, exist_ok=True)

        with zip_ref.open(img_zip_path) as src, open(dst_img, 'wb') as dst:
            dst.write(src.read())

        kept += 1

    stats["total_images_raw"]       += len(img_list)
    stats["total_images_kept"]      += kept
    stats["total_images_discarded"] += discarded

    return kept, discarded


# ── DATASET 1 ─────────────────────────────────────────────────────────────────

def process_ds1():

    print("\n" + "="*60)
    print("DATASET 1: military object dataset22-34")
    print("="*60)

    ds_name = "ds1"

    k_total = 0
    d_total = 0

    with zipfile.ZipFile(ZIP_FILES["ds1_22k"], 'r') as z:

        names = z.namelist()

        for split_zip, split_out in [
            ("train","train"),
            ("valid","val"),
            ("test","test")
        ]:

            img_prefix = f"{split_zip}/images/"
            lbl_prefix = f"{split_zip}/labels/"

            k, d = process_split(
                z,
                names,
                img_prefix,
                lbl_prefix,
                split_out,
                MAP_DS1,
                ds_name
            )

            print(f"    → kept {k}, discarded {d}")

            k_total += k
            d_total += d

    stats["per_dataset"]["ds1_22k"] = {
        "kept": k_total,
        "discarded": d_total
    }


# ── DATASET 2 ─────────────────────────────────────────────────────────────────

def process_ds2():

    print("\n" + "="*60)
    print("DATASET 2: Military objects in military environments")
    print("="*60)

    ds_name = "ds2"

    k_total = 0
    d_total = 0

    with zipfile.ZipFile(ZIP_FILES["ds2_7k"], 'r') as z:

        names = z.namelist()

        root = "Military objects in military environments/Dataset"

        for split_zip, split_out in [
            ("train","train"),
            ("test","test"),
            ("valid","val")
        ]:

            img_prefix = f"{root}/{split_zip}/images/"
            lbl_prefix = f"{root}/{split_zip}/labels/"

            k, d = process_split(
                z,
                names,
                img_prefix,
                lbl_prefix,
                split_out,
                MAP_DS2,
                ds_name
            )

            print(f"    [{split_zip}] → kept {k}, discarded {d}")

            k_total += k
            d_total += d

    stats["per_dataset"]["ds2_7k"] = {
        "kept": k_total,
        "discarded": d_total
    }


# ── DATASET 3 ─────────────────────────────────────────────────────────────────

def process_ds3():

    print("\n" + "="*60)
    print("DATASET 3: Kaggle military-assets-dataset")
    print("="*60)

    ds_name = "ds3"

    k_total = 0
    d_total = 0

    with zipfile.ZipFile(ZIP_FILES["ds3_26k"], 'r') as z:

        names = z.namelist()

        root = "military_object_dataset"

        for split_zip, split_out in [
            ("train","train"),
            ("val","val"),
            ("test","test")
        ]:

            img_prefix = f"{root}/{split_zip}/images/"
            lbl_prefix = f"{root}/{split_zip}/labels/"

            k, d = process_split(
                z,
                names,
                img_prefix,
                lbl_prefix,
                split_out,
                MAP_DS3,
                ds_name
            )

            print(f"    [{split_zip}] → kept {k}, discarded {d}")

            k_total += k
            d_total += d

    stats["per_dataset"]["ds3_26k"] = {
        "kept": k_total,
        "discarded": d_total
    }


# ── WRITE data.yaml ───────────────────────────────────────────────────────────

def write_data_yaml():

    yaml_content = f"""
# Military Object Detection — Unified Dataset

path: {FINAL_DIR}

train: images/train
val: images/val
test: images/test

nc: 6

names:
  0: tank
  1: armored_vehicle
  2: military_aircraft
  3: artillery
  4: military_truck
  5: weapon_emplacement
"""

    yaml_path = FINAL_DIR / "data.yaml"

    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    print(f"\n✅ data.yaml written to {yaml_path}")


# ── FINAL REPORT ──────────────────────────────────────────────────────────────

def print_report():

    print("\n" + "="*60)
    print("FINAL DATASET REPORT")
    print("="*60)

    print("\n📦 Per-dataset summary:")

    for ds, s in stats["per_dataset"].items():

        pct = 100 * s['kept'] / max(1, s['kept'] + s['discarded'])

        print(
            f"  {ds}: "
            f"{s['kept']} kept, "
            f"{s['discarded']} discarded "
            f"({pct:.1f}% retention)"
        )

    print("\n📊 Overall:")
    print(f"  Raw images processed : {stats['total_images_raw']:,}")
    print(f"  Images kept          : {stats['total_images_kept']:,}")
    print(f"  Images discarded     : {stats['total_images_discarded']:,}")

    print("\n🏷️ Annotations per class:")

    for cls_name, count in sorted(
        stats["labels_per_class"].items(),
        key=lambda x: -x[1]
    ):

        bar = "█" * min(40, count // 200)

        print(f"  {cls_name:<22} {count:>7,}  {bar}")

    print("\n📁 Final image counts:")

    for split in ["train", "val", "test"]:

        img_dir = FINAL_DIR / "images" / split
        lbl_dir = FINAL_DIR / "labels" / split

        if img_dir.exists():

            imgs = list(img_dir.glob("*"))

            lbls = (
                list(lbl_dir.glob("*.txt"))
                if lbl_dir.exists()
                else []
            )

            print(
                f"  {split:<6}: "
                f"{len(imgs):>6} images, "
                f"{len(lbls):>6} labels"
            )

    print("\n✅ Dataset pipeline complete!")
    print(f"   data.yaml is at: {FINAL_DIR}/data.yaml")
    print("   Ready for YOLO training.\n")


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    print("🚀 Military Object Detection — Dataset Pipeline")
    print(f"   Output directory: {FINAL_DIR}")
    print(f"   Target classes: {list(TARGET_CLASSES.values())}")

    # Clean old output
    for split in ["train", "val", "test"]:

        for kind in ["images", "labels"]:

            d = FINAL_DIR / kind / split

            if d.exists():
                shutil.rmtree(d)

            d.mkdir(parents=True, exist_ok=True)

    print("\n✅ Output directories cleaned and ready")

    process_ds1()
    process_ds2()
    process_ds3()

    write_data_yaml()

    print_report()
