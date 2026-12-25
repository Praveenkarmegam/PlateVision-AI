import cv2
import numpy as np

from src.config import CROP_PADDING


def crop_license_plate(
    image,
    bbox,
    padding=CROP_PADDING
):

    h, w = image.shape[:2]

    x1, y1, x2, y2 = map(float, bbox)

    pad_x = (x2 - x1) * padding
    pad_y = (y2 - y1) * padding

    x1 = max(0, int(np.floor(x1 - pad_x)))
    y1 = max(0, int(np.floor(y1 - pad_y)))

    x2 = min(w, int(np.ceil(x2 + pad_x)))
    y2 = min(h, int(np.ceil(y2 + pad_y)))

    if x2 <= x1 or y2 <= y1:
        return None

    crop = image[y1:y2, x1:x2]

    return crop.copy() if crop.size else None


def preprocess_plate(plate):

    if plate is None or plate.size == 0:
        return {}

    h, w = plate.shape[:2]

    scale = min(
        5.0,
        max(1.0, 128 / h),
        1600 / w
    )

    resized = cv2.resize(
        plate,
        (
            max(1, round(w * scale)),
            max(1, round(h * scale))
        ),
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    denoised = cv2.bilateralFilter(
        enhanced,
        5,
        50,
        50
    )

    blurred = cv2.GaussianBlur(
        denoised,
        (0, 0),
        1.0
    )

    sharpened = cv2.addWeighted(
        denoised,
        1.5,
        blurred,
        -0.5,
        0
    )

    _, binary = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    adaptive = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        7
    )

    return {
        "original": resized,
        "grayscale": gray,
        "enhanced": denoised,
        "sharpened": sharpened,
        "binary": binary,
        "adaptive": adaptive
    }