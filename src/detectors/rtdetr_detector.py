"""Ultralytics RT-DETR (Real-Time Detection Transformer) detector implementation."""

import logging
from typing import Any, Dict, List, Optional

import numpy as np
from ultralytics import RTDETR

from src.detectors.base_detector import BaseDetector

logger = logging.getLogger(__name__)


class RTDETRDetector(BaseDetector):
    """Object detector powered by Ultralytics RT-DETR."""

    def __init__(self, config: Dict[str, Any]) -> None:
        super().__init__(config)
        rtdetr_cfg: Dict[str, Any] = config.get("rtdetr", {}) or {}
        self.weights: str = str(rtdetr_cfg.get("weights", "rtdetr-l.pt"))
        self.device: str = str(rtdetr_cfg.get("device", "cpu"))
        self._model: RTDETR = self._load_model()

    def _load_model(self) -> RTDETR:
        """Load the Ultralytics RT-DETR model from configured weights."""
        logger.info(
            "Loading RT-DETR model from weights=%r on device=%r",
            self.weights,
            self.device,
        )
        return RTDETR(self.weights)

    def predict(self, frame: np.ndarray) -> List[Dict[str, Any]]:
        """Run RT-DETR inference on a frame and return standardized detections."""
        if frame is None or getattr(frame, "size", 0) == 0:
            return []

        height, width = frame.shape[:2]
        classes_arg: Optional[List[int]] = (
            self.target_classes if self.target_classes else None
        )

        results = self._model.predict(
            source=frame,
            conf=self.conf_threshold,
            classes=classes_arg,
            device=self.device,
            verbose=False,
        )
        return self.extract_detections_from_boxes(
            results=results,
            frame_width=width,
            frame_height=height,
            fallback_names=getattr(self._model, "names", {}),
        )
