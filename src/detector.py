from ultralytics import YOLO

from src.config import (
    MODEL_PATH,
    DEVICE,
    IMAGE_SIZE,
    IOU_THRESHOLD,
    DETECTION_CONFIDENCE
)


class LicensePlateDetector:

    def __init__(self):

        if not MODEL_PATH.is_file():
            raise FileNotFoundError(
                f"Model not found: {MODEL_PATH}"
            )

        self.model = YOLO(str(MODEL_PATH))
        self.model.to(DEVICE)

    def detect(
        self,
        image,
        confidence=DETECTION_CONFIDENCE
    ):

        results = self.model.predict(
            source=image,
            imgsz=IMAGE_SIZE,
            conf=float(confidence),
            iou=IOU_THRESHOLD,
            device=DEVICE,
            verbose=False
        )

        detections = []

        for box in results[0].boxes:

            detections.append({
                "bbox": box.xyxy[0].cpu().tolist(),
                "confidence": float(box.conf.item())
            })

        return detections