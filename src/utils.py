import io
import json
import cv2
import numpy as np
import pandas as pd

from PIL import Image, ImageOps

from src.config import (
    MAX_UPLOAD_SIZE_MB,
    MAX_IMAGE_PIXELS,
    MAX_IMAGE_DIMENSION
)


def decode_image(content):

    if not content:
        raise ValueError("Empty image file")

    if len(content) > MAX_UPLOAD_SIZE_MB * 1024 ** 2:

        raise ValueError(
            f"Maximum file size is "
            f"{MAX_UPLOAD_SIZE_MB} MB"
        )

    try:

        with Image.open(io.BytesIO(content)) as image:

            if image.format not in {
                "JPEG", "PNG", "WEBP"
            }:
                raise ValueError(
                    "Unsupported image format"
                )

            if image.width * image.height > MAX_IMAGE_PIXELS:

                raise ValueError(
                    "Image resolution is too large"
                )

            image = ImageOps.exif_transpose(image)
            image = image.convert("RGB")

            image.thumbnail(
                (
                    MAX_IMAGE_DIMENSION,
                    MAX_IMAGE_DIMENSION
                ),
                Image.Resampling.LANCZOS
            )

            rgb = np.array(image)

    except Exception as error:

        raise ValueError(
            f"Unable to process image: {error}"
        ) from error

    return cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )


def to_rgb(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


def encode_image(image, extension=".png"):

    success, buffer = cv2.imencode(
        extension,
        image
    )

    if not success:
        raise ValueError("Image encoding failed")

    return buffer.tobytes()


def get_serializable_results(result):

    return {
        "total_plates": result["total_plates"],
        "recognized_plates": result["recognized_plates"],
        "needs_review": result["needs_review"],
        "detection_time_ms": result["detection_time_ms"],
        "total_time_ms": result["total_time_ms"],
        "mode": result["mode"],
        "plates": [
            {
                key: value
                for key, value in plate.items()
                if key != "crop"
            }
            for plate in result["plates"]
        ]
    }


def export_json(result):

    return json.dumps(
        get_serializable_results(result),
        indent=4
    ).encode("utf-8")


def export_csv(result):

    records = []

    for plate in result["plates"]:

        records.append({
            "Plate ID": plate["plate_id"],
            "Plate Number": plate["plate_number"],
            "Detection Confidence (%)": round(
                plate["detection_confidence"] * 100,
                2
            ),
            "OCR Confidence (%)": round(
                plate["ocr_confidence"] * 100,
                2
            ),
            "Indian Format Match": plate["format_valid"],
            "Plate Type": plate["plate_type"],
            "Status": plate["status"],
            "Preprocessing": plate["preprocessing"],
            "OCR Time (ms)": round(
                plate["ocr_time_ms"],
                2
            )
        })

    return pd.DataFrame(
        records
    ).to_csv(index=False).encode("utf-8-sig")