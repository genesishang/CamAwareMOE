"""Paths and constants shared by every script. Edit the paths to match your machine."""
import os
from pathlib import Path

# Folder that contains es-train/, es-val/, es-test/ (the unzipped ImageNet-ES download).
IMAGENET_ES_ROOT = Path(os.environ.get("ES_ROOT", "data/ImageNet-ES"))
# Folder that contains wnids.txt and train/ (the unzipped tiny-imagenet-200 download).
TINY_IMAGENET_ROOT = Path(os.environ.get("TINY_ROOT", "data/tiny-imagenet-200"))

# Folder containing all downloaded VizWiz images (any subfolders, e.g. train/ val/).
VIZWIZ_ROOT = Path(os.environ.get("VIZWIZ_ROOT", "data/VizWiz"))
# JSON file(s) listing the VizWiz-Classification test photos, which generator 2 must never see.
# Comma-separated; e.g. classification_gt.json (keys are filenames) and/or annotations.json.
VIZWIZ_EXCLUDE = [p for p in os.environ.get("VIZWIZ_EXCLUDE", "").split(",") if p]

# Where generated index files go.
INDEX_DIR = Path(os.environ.get("INDEX_DIR", "data/index"))
ES_INDEX = INDEX_DIR / "imagenet_es.csv"
TINY_INDEX = INDEX_DIR / "tiny_imagenet.csv"
CLASSES_FILE = INDEX_DIR / "classes.txt"
VIZWIZ_POOL_INDEX = INDEX_DIR / "vizwiz_pool.csv"

# ImageNet-ES folder names for each split's 1,000 clean reference images.
REF_DIR = {"es-val": "sampled_tin_no_resize", "es-test": "sampled_tin_no_resize2"}

# Splits. Validation scenes: 5 per class -> 4 train + 1 tune. Tiny-ImageNet: 450 train + 50 tune.
N_TUNE_SCENES_PER_CLASS = 1
N_TINY_TUNE_PER_CLASS = 50

SEED = 0
IMG_EXT = {".jpg", ".jpeg", ".png"}
