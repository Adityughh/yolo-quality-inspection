"""
YOLOv8 inference wrapper for manufacturing defect detection.
Handles model loading, single image inference, and RTSP stream processing.
"""
import os
import uuid
import logging
from pathlib import Path
from datetime import datetime
from typing import List, Optional

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)

DEFECT_CLASSES = ["scratch", "dent", "crack", "discoloration", "missing_component"]
SEVERITY_THRESHOLDS = {"high": 0.85, "medium": 0.65, "low": 0.0}


def get_severity(confidence: float) -> str:
    for level, threshold in SEVERITY_THRESHOLDS.items():
        if confidence >= threshold:
            return level
    return "low"


class DefectDetector:
    def __init__(self, model_path: str = "models/best.pt"):
        self.model_path = model_path
        self.model: Optional[YOLO] = None
        self._load_model()

    def _load_model(self):
        if Path(self.model_path).exists():
            self.model = YOLO(self.model_path)
            logger.info(f"Loaded YOLOv8 model from {self.model_path}")
        else:
            logger.warning(f"Model not found at {self.model_path}. Run training/train.py first.")

    def detect(self, image: np.ndarray, conf_threshold: float = 0.25) -> dict:
        """Run defect detection on a single image."""
        if self.model is None:
            raise RuntimeError("Model not loaded.")

        results = self.model.predict(image, conf=conf_threshold, verbose=False)
        detections = []

        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls.item())
                conf = float(box.conf.item())
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
                class_name = DEFECT_CLASSES[cls_id] if cls_id < len(DEFECT_CLASSES) else f"class_{cls_id}"

                detections.append({
                    "class": class_name,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2],
                    "severity": get_severity(conf),
                })

        return {
            "detections": detections,
            "defect_count": len(detections),
            "image_id": f"img_{uuid.uuid4().hex[:8]}",
            "processed_at": datetime.utcnow().isoformat() + "Z",
        }

    def annotate_image(self, image: np.ndarray, detections: List[dict]) -> np.ndarray:
        """Draw bounding boxes and labels on image."""
        colors = {
            "scratch": (0, 0, 255),
            "dent": (255, 0, 0),
            "crack": (0, 165, 255),
            "discoloration": (0, 255, 0),
            "missing_component": (128, 0, 128),
        }
        annotated = image.copy()
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            color = colors.get(det["class"], (255, 255, 255))
            label = f"{det['class']} {det['confidence']:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
        return annotated
