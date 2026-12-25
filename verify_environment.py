
import sys
import platform
from pathlib import Path

import torch
import torchvision
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import ultralytics
import easyocr

from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parent

MODEL_PATH = ROOT_DIR / "models" / "best.pt"

OCR_MODEL_DIR = ROOT_DIR / "models" / "easyocr"


print("=" * 55)
print("PLATEVISION AI - ENVIRONMENT VERIFICATION")
print("=" * 55)

print("\nSystem Information")

print("Python:", sys.version.split()[0])
print("Platform:", platform.system())
print("Processor:", platform.processor())
print("CUDA Available:", torch.cuda.is_available())

print("\nPackage Versions")

print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("OpenCV:", cv2.__version__)
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Streamlit:", st.__version__)
print("Ultralytics:", ultralytics.__version__)

print("\nModel Verification")

assert MODEL_PATH.exists(), "YOLO model missing!"

print("YOLO Model:", MODEL_PATH.exists())

model = YOLO(str(MODEL_PATH))

model.to("cpu")

print("YOLO Classes:", model.names)
print("YOLO Model Loaded: SUCCESS")

print("\nOCR Verification")

ocr_files = list(OCR_MODEL_DIR.glob("*.pth"))

assert len(ocr_files) >= 2, "OCR model files missing!"

print("OCR Model Files:", len(ocr_files))

reader = easyocr.Reader(
    ["en"],
    gpu=False,
    model_storage_directory=str(OCR_MODEL_DIR),
    download_enabled=False,
    verbose=False
)

print("EasyOCR Loaded: SUCCESS")

print("\nInference Smoke Test")

dummy_image = np.zeros(
    (640, 640, 3),
    dtype=np.uint8
)

results = model.predict(
    dummy_image,
    device="cpu",
    imgsz=640,
    verbose=False
)

print("YOLO Inference: SUCCESS")
print("Detected Plates:", len(results[0].boxes))

ocr_results = reader.readtext(
    dummy_image,
    detail=1
)

print("OCR Inference: SUCCESS")

print("=" * 55)
print("ENVIRONMENT VERIFICATION COMPLETED")
print("=" * 55)
