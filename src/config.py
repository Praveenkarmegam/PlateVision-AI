import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
ASSETS_DIR = ROOT_DIR / "assets"

MODEL_PATH = MODELS_DIR / "best.pt"
OCR_MODEL_DIR = MODELS_DIR / "easyocr"
METADATA_PATH = MODELS_DIR / "metadata.json"

with open(ROOT_DIR / "config.json", encoding="utf-8") as file:
    CONFIG = json.load(file)

IMAGE_SIZE = CONFIG["image_size"]
DETECTION_CONFIDENCE = CONFIG["detection_confidence"]
IOU_THRESHOLD = CONFIG["iou_threshold"]
CROP_PADDING = CONFIG["crop_padding"]
OCR_CONFIDENCE_THRESHOLD = CONFIG["ocr_confidence_threshold"]

DEVICE = "cpu"

MAX_UPLOAD_SIZE_MB = CONFIG["max_upload_size_mb"]
SUPPORTED_FORMATS = CONFIG["supported_formats"]

MAX_IMAGE_PIXELS = 20_000_000
MAX_IMAGE_DIMENSION = 1920