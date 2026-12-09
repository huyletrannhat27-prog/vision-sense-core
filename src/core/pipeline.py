"""Main vision processing pipeline orchestrator."""

import logging
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import yaml

from src.analytics.size_estimator import DEFAULT_CALIBRATION_PATH, SizeEstimator
from src.capture.video_stream import VideoStream
from src.capture.window_stream import WindowStream
from src.core.event_bus import EventBus
from src.detectors.base_detector import BaseDetector
from src.tracking.tracker import ObjectTracker
from src.utils.visualizer import Visualizer

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_CONFIG_PATH = PROJECT_ROOT / "configs" / "models.yaml"


class VisionPipeline:
    """Coordinates video capture, detection, analytics, tracking, events, and rendering."""

    EVENT_DETECTIONS_READY = "DETECTIONS_READY"

    def __init__(
        self,
        stream: Union[VideoStream, WindowStream],
        detector: BaseDetector,
        event_bus: EventBus,
        size_estimator: Optional[SizeEstimator] = None,
        tracker: Optional[ObjectTracker] = None,
        visualizer: Optional[Visualizer] = None,
        config: Optional[Dict[str, Any]] = None,
        window_name: str = "Vision Sense Core",
        show_window: bool = True,
        enable_measurement: bool = True,
        enable_tracking: Optional[bool] = None,
        calibration_path: Optional[Path] = None,
    ) -> None:
        self.stream = stream
        self.detector = detector
        self.event_bus = event_bus
        self.config = config if config is not None else self._load_default_models_config()
        self.enable_measurement = enable_measurement

        if size_estimator is not None:
            self.size_estimator: Optional[SizeEstimator] = size_estimator
        elif self.enable_measurement:
            self.size_estimator = SizeEstimator(
                calibration_config=calibration_path or DEFAULT_CALIBRATION_PATH
            )
        else:
            self.size_estimator = None

        if enable_tracking is None:
            self.enable_tracking = bool(self.config.get("enable_tracking", True))
        else:
            self.enable_tracking = bool(enable_tracking)

        if tracker is not None:
            self.tracker: Optional[ObjectTracker] = tracker
        elif self.enable_tracking:
            tracking_cfg = self.config.get("tracking", {}) or {}
            self.tracker = ObjectTracker(
                iou_threshold=float(tracking_cfg.get("iou_threshold", 0.3)),
                max_age=int(tracking_cfg.get("max_age", 30)),
                high_conf_threshold=float(self.config.get("conf_threshold", 0.5)),
                ema_alpha=float(tracking_cfg.get("ema_alpha", 0.25)),
            )
        else:
            self.tracker = None

        self.visualizer = visualizer or Visualizer()
        self.window_name = window_name
        self.show_window = show_window
        self._running = False

    @staticmethod
    def _load_default_models_config() -> Dict[str, Any]:
        """Load default models.yaml when explicit pipeline config is not supplied."""
        if not DEFAULT_MODELS_CONFIG_PATH.is_file():
            return {}
        with DEFAULT_MODELS_CONFIG_PATH.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    def _estimate_sizes(
        self,
        detections: List[Dict[str, Any]],
        frame: np.ndarray,
    ) -> List[Dict[str, Any]]:
        """Run size estimation between detection and tracking/event emission."""
        if not self.enable_measurement or self.size_estimator is None:
            return detections
        return self.size_estimator.estimate(frame, detections)

    def _track_objects(
        self,
        detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Assign persistent track IDs and apply EMA smoothing when tracking is enabled."""
        if not self.enable_tracking or self.tracker is None:
            return detections
        return self.tracker.update(detections)

    def process_frame(
        self,
        frame: np.ndarray,
        fps: Optional[float] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Process a single frame through detection, sizing, tracking, events, and drawing."""
        detections = self.detector.predict(frame)
        detections = self._estimate_sizes(detections, frame)
        detections = self._track_objects(detections)
        self.event_bus.emit(self.EVENT_DETECTIONS_READY, detections)
        annotated_frame = self.visualizer.draw(frame, detections, fps=fps)
        return annotated_frame, detections

    def run(self) -> None:
        """Start the real-time frame capture, detection, tracking, event, and display loop."""
        self._running = True
        fps_smoothed = 0.0
        prev_time = time.perf_counter()

        try:
            self.stream.open()
            logger.info(
                "VisionPipeline started (source=%r, measurement=%s, tracking=%s).",
                self.stream.source,
                self.enable_measurement,
                self.enable_tracking,
            )

            while self._running:
                ok, frame = self.stream.read()
                if not ok or frame is None:
                    logger.info("Video stream ended or frame unavailable. Stopping pipeline.")
                    break

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 0.0:
                    instant_fps = 1.0 / dt
                    fps_smoothed = (
                        instant_fps
                        if fps_smoothed == 0.0
                        else (0.9 * fps_smoothed + 0.1 * instant_fps)
                    )

                annotated_frame, _ = self.process_frame(frame, fps=fps_smoothed)

                if self.show_window:
                    cv2.imshow(self.window_name, annotated_frame)
                    if (cv2.waitKey(1) & 0xFF) == ord("q"):
                        logger.info("Exit requested by user ('q' pressed).")
                        break
        except KeyboardInterrupt:
            logger.info("Pipeline interrupted by user (Ctrl+C).")
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the processing loop and release camera/window resources."""
        self._running = False
        self.stream.release()
        if self.show_window:
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass
        logger.info("VisionPipeline stopped and resources released.")
