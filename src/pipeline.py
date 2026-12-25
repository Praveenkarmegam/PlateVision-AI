import time
import cv2

from threading import Lock

from src.detector import LicensePlateDetector
from src.recognizer import LicensePlateRecognizer
from src.preprocessing import crop_license_plate

from src.config import (
    DETECTION_CONFIDENCE,
    OCR_CONFIDENCE_THRESHOLD
)


class PlateVisionPipeline:

    def __init__(self):

        self.detector = LicensePlateDetector()
        self.recognizer = LicensePlateRecognizer()

        self.lock = Lock()

    def process(
        self,
        image,
        confidence=DETECTION_CONFIDENCE,
        mode="balanced"
    ):

        with self.lock:

            return self._process(
                image,
                confidence,
                mode
            )

    def _process(self, image, confidence, mode):

        if image is None or image.size == 0:
            raise ValueError("Invalid input image")

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Expected a BGR image")

        start = time.perf_counter()

        annotated = image.copy()

        detection_start = time.perf_counter()

        detections = self.detector.detect(
            image,
            confidence
        )

        detection_time = (
            time.perf_counter() - detection_start
        ) * 1000

        plates = []

        for index, detection in enumerate(detections):

            bbox = detection["bbox"]

            crop = crop_license_plate(image, bbox)

            if crop is None:
                continue

            ocr_start = time.perf_counter()

            recognition = self.recognizer.recognize(
                crop,
                mode=mode
            )

            ocr_time = (
                time.perf_counter() - ocr_start
            ) * 1000

            text = recognition["plate_number"]
            score = recognition["ocr_confidence"]

            if not text:

                status = "Not Recognized"
                color = (0, 0, 255)

            elif score < OCR_CONFIDENCE_THRESHOLD:

                status = "Needs Review"
                color = (0, 165, 255)

            else:

                status = "Text Extracted"
                color = (0, 200, 0)

            h, w = image.shape[:2]

            x1, y1, x2, y2 = map(int, bbox)

            x1 = max(0, min(w - 1, x1))
            x2 = max(0, min(w - 1, x2))

            y1 = max(0, min(h - 1, y1))
            y2 = max(0, min(h - 1, y2))

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = text or "Unrecognized"

            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

            plates.append({
                "plate_id": index + 1,
                "plate_number": text,
                "detection_confidence": detection[
                    "confidence"
                ],
                "ocr_confidence": score,
                "format_valid": recognition[
                    "format_valid"
                ],
                "plate_type": recognition[
                    "plate_type"
                ],
                "preprocessing": recognition["method"],
                "candidates": recognition["candidates"],
                "status": status,
                "bbox": bbox,
                "ocr_time_ms": ocr_time,
                "crop": crop
            })

        return {
            "annotated_image": annotated,
            "total_plates": len(plates),
            "recognized_plates": sum(
                bool(plate["plate_number"])
                for plate in plates
            ),
            "needs_review": sum(
                plate["status"] == "Needs Review"
                for plate in plates
            ),
            "plates": plates,
            "detection_time_ms": detection_time,
            "total_time_ms": (
                time.perf_counter() - start
            ) * 1000,
            "mode": mode
        }