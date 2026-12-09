"""Abstract base interface and standardized output contract for detectors."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, TypedDict

import numpy as np


class DetectionResult(TypedDict):
    """Standardized detection output schema returned by all detectors."""

    label: str
    class_id: int
    confidence: float
    bbox: List[int]  # [x1, y1, x2, y2]


class BaseDetector(ABC):
    """Abstract base class that all object detection backends must inherit."""

    def __init__(self, config: Dict[str, Any]) -> None:
        self.config: Dict[str, Any] = config
        self.conf_threshold: float = float(config.get("conf_threshold", 0.5))

        raw_classes = config.get("target_classes")
        self.target_classes: List[int] = (
            [int(cls_id) for cls_id in raw_classes] if raw_classes is not None else []
        )

    @staticmethod
    def resolve_label(names: Any, class_id: int) -> str:
        """Resolve a human-readable class name from a dict or sequence mapping."""
        if isinstance(names, dict):
            return str(names.get(class_id, class_id))
        if isinstance(names, (list, tuple)) and 0 <= class_id < len(names):
            return str(names[class_id])
        return str(class_id)

    @staticmethod
    def build_detection(
        label: str,
        class_id: int,
        confidence: float,
        coords: Any,
        frame_width: int,
        frame_height: int,
    ) -> Dict[str, Any]:
        """Clamp bounding box to frame bounds and format standardized detection dict."""
        x1 = max(0, min(frame_width, int(round(coords[0]))))
        y1 = max(0, min(frame_height, int(round(coords[1]))))
        x2 = max(0, min(frame_width, int(round(coords[2]))))
        y2 = max(0, min(frame_height, int(round(coords[3]))))
        return {
            "label": label,
            "class_id": int(class_id),
            "confidence": float(confidence),
            "bbox": [x1, y1, x2, y2],
        }

    def extract_detections_from_boxes(
        self,
        results: Any,
        frame_width: int,
        frame_height: int,
        fallback_names: Any = None,
    ) -> List[Dict[str, Any]]:
        """Extract, filter, and standardize detections from box-based inference results."""
        target_class_set = set(self.target_classes)
        detections: List[Dict[str, Any]] = []

        for result in results:
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) == 0:
                continue

            names = getattr(result, "names", None) or fallback_names or {}
            for coords, conf_val, cls_val in zip(
                boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()
            ):
                confidence = float(conf_val)
                class_id = int(cls_val)

                if confidence < self.conf_threshold:
                    continue
                if target_class_set and class_id not in target_class_set:
                    continue

                detections.append(
                    self.build_detection(
                        label=self.resolve_label(names, class_id),
                        class_id=class_id,
                        confidence=confidence,
                        coords=coords,
                        frame_width=frame_width,
                        frame_height=frame_height,
                    )
                )

        return detections

    @abstractmethod
    def predict(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Run object detection on a single BGR frame.

        Args:
            frame: Input image array (H, W, C).

        Returns:
            List of detection dictionaries, each following the schema:
            ``{"label": str, "class_id": int, "confidence": float, "bbox": [x1, y1, x2, y2]}``
            where ``bbox`` coordinates are integers.
        """
