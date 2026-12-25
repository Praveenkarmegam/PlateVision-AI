import easyocr
import numpy as np

from src.config import OCR_MODEL_DIR
from src.preprocessing import preprocess_plate
from src.validator import (
    clean_plate_text,
    validate_plate_format
)


class LicensePlateRecognizer:

    def __init__(self):

        OCR_MODEL_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        self.reader = easyocr.Reader(
            ["en"],
            gpu=False,
            model_storage_directory=str(OCR_MODEL_DIR),
            download_enabled=False,
            verbose=False
        )

    @staticmethod
    def sort_results(results):

        items = []

        for bbox, text, confidence in results:

            points = np.array(bbox)

            items.append({
                "text": text,
                "confidence": float(confidence),
                "x": float(points[:, 0].mean()),
                "y": float(points[:, 1].mean()),
                "height": float(
                    points[:, 1].max()
                    - points[:, 1].min()
                )
            })

        if not items:
            return []

        items.sort(key=lambda item: item["y"])

        tolerance = max(
            5.0,
            np.median([
                item["height"]
                for item in items
            ]) * 0.5
        )

        rows = []

        for item in items:

            if not rows:
                rows.append([item])
                continue

            current_y = np.mean([
                value["y"]
                for value in rows[-1]
            ])

            if abs(item["y"] - current_y) <= tolerance:
                rows[-1].append(item)
            else:
                rows.append([item])

        ordered = []

        for row in rows:

            row.sort(key=lambda item: item["x"])
            ordered.extend(row)

        return ordered

    def recognize(self, plate, mode="balanced"):

        if mode not in {
            "fast", "balanced", "thorough"
        }:
            raise ValueError("Invalid OCR mode")

        variants = preprocess_plate(plate)

        mode_variants = {
            "fast": ["original"],
            "balanced": ["original", "enhanced"],
            "thorough": list(variants.keys())
        }

        candidates = []
        attempted = set()

        def run_variant(method):

            if method not in variants:
                return

            if method in attempted:
                return

            attempted.add(method)

            results = self.reader.readtext(
                variants[method],
                detail=1,
                paragraph=False,
                allowlist=(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "0123456789"
                ),
                decoder="greedy",
                workers=0
            )

            ordered = self.sort_results(results)

            if not ordered:
                return

            raw_text = " ".join(
                item["text"]
                for item in ordered
            )

            text = clean_plate_text(raw_text)

            if not text:
                return

            weights = [
                max(
                    1,
                    len(clean_plate_text(item["text"]))
                )
                for item in ordered
            ]

            confidence = float(
                np.average(
                    [
                        item["confidence"]
                        for item in ordered
                    ],
                    weights=weights
                )
            )

            validation = validate_plate_format(text)

            candidates.append({
                "raw_text": raw_text,
                "plate_number": text,
                "ocr_confidence": confidence,
                "format_valid": validation["valid"],
                "plate_type": validation["type"],
                "method": method
            })

        # Initial OCR attempts

        for method in mode_variants[mode]:

            run_variant(method)

        # Additional attempts for uncertain results

        if mode == "balanced":

            best_confidence = max(
                (
                    item["ocr_confidence"]
                    for item in candidates
                ),
                default=0.0
            )

            if best_confidence < 0.60:

                for method in [
                    "sharpened",
                    "binary",
                    "adaptive"
                ]:

                    run_variant(method)

        if not candidates:

            return {
                "raw_text": "",
                "plate_number": "",
                "ocr_confidence": 0.0,
                "format_valid": False,
                "plate_type": "Not Recognized",
                "method": None,
                "candidates": []
            }

        candidates.sort(
            key=lambda item: item["ocr_confidence"],
            reverse=True
        )

        best = candidates[0]

        return {
            **best,
            "candidates": candidates
        }

        variants = preprocess_plate(plate)

        if mode == "fast":

            variants = {
                name: image
                for name, image in variants.items()
                if name == "original"
            }

        elif mode == "balanced":

            variants = {
                name: image
                for name, image in variants.items()
                if name in ["original", "enhanced"]
            }

        candidates = []

        for method, image in variants.items():

            results = self.reader.readtext(
                image,
                detail=1,
                paragraph=False,
                allowlist=(
                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
                    "0123456789"
                ),
                workers=0
            )

            ordered = self.sort_results(results)

            if not ordered:
                continue

            raw_text = " ".join(
                item["text"]
                for item in ordered
            )

            text = clean_plate_text(raw_text)

            if not text:
                continue

            weights = [
                max(
                    1,
                    len(clean_plate_text(item["text"]))
                )
                for item in ordered
            ]

            confidence = float(
                np.average(
                    [
                        item["confidence"]
                        for item in ordered
                    ],
                    weights=weights
                )
            )

            validation = validate_plate_format(text)

            candidates.append({
                "raw_text": raw_text,
                "plate_number": text,
                "ocr_confidence": confidence,
                "format_valid": validation["valid"],
                "plate_type": validation["type"],
                "method": method
            })

        if not candidates:

            return {
                "raw_text": "",
                "plate_number": "",
                "ocr_confidence": 0.0,
                "format_valid": False,
                "plate_type": "Not Recognized",
                "method": None,
                "candidates": []
            }

        best = max(
            candidates,
            key=lambda item: item["ocr_confidence"]
        )

        return {
            **best,
            "candidates": candidates
        }