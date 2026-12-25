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

    scale = min(4.0, max(1.0, 96 / h))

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
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    denoised = cv2.bilateralFilter(
        enhanced,
        5,
        50,
        50
    )

    _, binary = cv2.threshold(
        denoised,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return {
        "original": resized,
        "grayscale": gray,
        "enhanced": denoised,
        "binary": binary
    }