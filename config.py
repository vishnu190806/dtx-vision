from pathlib import Path

# ROOT PROJECT DIRECTORY
ROOT = Path(__file__).resolve().parent


# ─────────────────────────────────────────────
# DATASETS
# ─────────────────────────────────────────────

DATASET_DIR = ROOT / "dataset_refined"

TRAIN_IMAGES = DATASET_DIR / "images/train"
VAL_IMAGES = DATASET_DIR / "images/val"
TEST_IMAGES = DATASET_DIR / "images/test"

DATA_YAML = DATASET_DIR / "data.yaml"


# ─────────────────────────────────────────────
# WEIGHTS
# ─────────────────────────────────────────────

WEIGHTS_DIR = ROOT / "weights"

YOLO26_WEIGHTS = WEIGHTS_DIR / "best.pt"

TENSORRT_ENGINE = WEIGHTS_DIR / "best.engine"


# ─────────────────────────────────────────────
# OUTPUTS
# ─────────────────────────────────────────────

OUTPUTS_DIR = ROOT / "outputs"

TRACKING_OUTPUTS = OUTPUTS_DIR / "tracking"

XAI_OUTPUTS = OUTPUTS_DIR / "xai"

DRISE_OUTPUTS = OUTPUTS_DIR / "drise"

PLOTS_OUTPUTS = OUTPUTS_DIR / "plots"

# Backward compatibility aliases
RESULTS_DIR = TRACKING_OUTPUTS

RUNS_DIR = ROOT / "runs"
# ─────────────────────────────────────────────
# VIDEOS
# ─────────────────────────────────────────────

VIDEOS_DIR = ROOT / "test_videos"


# ─────────────────────────────────────────────
# CONFIGS
# ─────────────────────────────────────────────

CONFIGS_DIR = ROOT / "configs"

TRACKERS_DIR = CONFIGS_DIR / "trackers"

TRAINING_CONFIGS_DIR = CONFIGS_DIR / "training"

DEPLOYMENT_CONFIGS_DIR = CONFIGS_DIR / "deployment"


BOTSORT_CONFIG = (
    TRACKERS_DIR /
    "botsort_military_v2.yaml"
)

BYTETRACK_CONFIG = (
    TRACKERS_DIR /
    "bytetrack_military.yaml"
)

TRACKING_OUTPUTS.mkdir(parents=True, exist_ok=True)
XAI_OUTPUTS.mkdir(parents=True, exist_ok=True)
DRISE_OUTPUTS.mkdir(parents=True, exist_ok=True)
PLOTS_OUTPUTS.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

YOLO26_TRAIN_CONFIG = (
    TRAINING_CONFIGS_DIR /
    "yolo26_train.yaml"
)

RTDETR_TRAIN_CONFIG = (
    TRAINING_CONFIGS_DIR /
    "rtdetr_train.yaml"
)