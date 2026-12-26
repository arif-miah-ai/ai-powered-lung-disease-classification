"""Paths, input limits and immutable dataset label contract."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"
MODEL_PATH = MODEL_DIR / "best_model.keras"
META_PATH = MODEL_DIR / "metadata.json"
MAX_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 20_000_000
MAX_BATCH = 8
MAX_BATCH_BYTES = 40 * 1024 * 1024
NOTICE = ("Research demonstration only. Not a medical diagnosis. "
          "Model labels are dataset categories; a Normal prediction does not rule out disease.")

def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))

def read_metadata():
    meta = read_json(META_PATH)
    labels = read_json(MODEL_DIR / "class_labels.json")
    if [labels[str(i)] for i in range(len(labels))] != meta["class_names"]:
        raise ValueError("Metadata and class labels disagree.")
    return meta

def env_flag(name: str, default=False):
    return os.getenv(name, str(default)).lower().strip() in {"1","true","yes","on"}
