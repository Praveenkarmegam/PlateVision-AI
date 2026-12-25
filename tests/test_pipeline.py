from unittest.mock import Mock
from threading import Lock

import numpy as np
import pytest

from src.pipeline import PlateVisionPipeline


@pytest.fixture
def pipeline():

    instance = PlateVisionPipeline.__new__(
        PlateVisionPipeline
    )

    instance.detector = Mock()
    instance.recognizer = Mock()
    instance.lock = Lock()

    return instance


@pytest.fixture
def image():

    return np.zeros(
        (200, 300, 3),
        dtype=np.uint8
    )


def test_no_detection(pipeline, image):

    pipeline.detector.detect.return_value = []

    result = pipeline.process(image)

    assert result["total_plates"] == 0
    assert result["recognized_plates"] == 0
    assert result["plates"] == []


@pytest.mark.parametrize(
    "text, score, expected_status",
    [
        ("TN70AB1234", 0.90, "Text Extracted"),
        ("TN70AB1234", 0.30, "Needs Review"),
        ("", 0.0, "Not Recognized")
    ]
)
def test_recognition_status(
    pipeline,
    image,
    text,
    score,
    expected_status
):

    pipeline.detector.detect.return_value = [
        {
            "bbox": [50, 50, 200, 100],
            "confidence": 0.90
        }
    ]

    pipeline.recognizer.recognize.return_value = {
        "plate_number": text,
        "ocr_confidence": score,
        "format_valid": bool(text),
        "plate_type": "Indian Standard",
        "method": "original",
        "candidates": []
    }

    result = pipeline.process(image)

    assert result["total_plates"] == 1

    assert (
        result["plates"][0]["status"]
        == expected_status
    )


def test_invalid_image(pipeline):

    with pytest.raises(ValueError):

        pipeline.process(None)


def test_multiple_plates(pipeline, image):

    pipeline.detector.detect.return_value = [
        {
            "bbox": [10, 10, 100, 50],
            "confidence": 0.90
        },
        {
            "bbox": [120, 80, 250, 130],
            "confidence": 0.85
        }
    ]

    pipeline.recognizer.recognize.return_value = {
        "plate_number": "TN70AB1234",
        "ocr_confidence": 0.85,
        "format_valid": True,
        "plate_type": "Indian Standard",
        "method": "original",
        "candidates": []
    }

    result = pipeline.process(image)

    assert result["total_plates"] == 2
    assert result["recognized_plates"] == 2