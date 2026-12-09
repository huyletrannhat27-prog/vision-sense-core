"""Object size and distance estimation using Pinhole Camera Model geometry."""

from collections.abc import Mapping
import logging
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Union

import numpy as np
import yaml

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_CALIBRATION_PATH = PROJECT_ROOT / "configs" / "calibration.yaml"


class SizeEstimator:
    """Estimates real-world height, width, and distance from 2D detections.

    Supports single-point pinhole geometry with camera tilt correction,
    ground-plane height projection, and an optional pluggable ``depth_estimator``
    (e.g., Depth Anything) for future monocular depth integration.
    """

    def __init__(
        self,
        calibration_config: Optional[Union[Mapping[str, Any], str, Path]] = None,
        depth_estimator: Optional[Any] = None,
    ) -> None:
        config = self._load_calibration_config(calibration_config)

        self.focal_length_px: float = float(config.get("focal_length_px", 800.0))
        if self.focal_length_px <= 0:
            raise ValueError(
                f"focal_length_px must be positive, got {self.focal_length_px}."
            )

        self.known_person_height_cm: float = float(
            config.get("known_person_height_cm", 170.0)
        )
        self.camera_height_cm: float = float(config.get("camera_height_cm", 120.0))
        self.camera_tilt_deg: float = float(config.get("camera_tilt_deg", 0.0))
        self.use_monocular_depth: bool = bool(config.get("use_monocular_depth", False))
        self.depth_estimator = depth_estimator

        self._tilt_rad: float = math.radians(self.camera_tilt_deg)
        self._cos_tilt: float = max(abs(math.cos(self._tilt_rad)), 1e-3)

    def update_focal_length(self, focal_length_px: float) -> None:
        """Update focal length in memory for live real-time recalibration."""
        value = float(focal_length_px)
        if value <= 0:
            raise ValueError(f"focal_length_px must be positive, got {value}.")
        self.focal_length_px = value

    @staticmethod
    def save_focal_length(
        focal_length_px: float,
        calibration_path: Union[str, Path] = DEFAULT_CALIBRATION_PATH,
    ) -> float:
        """Persist ``focal_length_px`` into ``configs/calibration.yaml``."""
        path = Path(calibration_path)
        rounded_value = round(float(focal_length_px), 2)
        if rounded_value <= 0:
            raise ValueError(f"focal_length_px must be positive, got {rounded_value}.")

        if path.is_file():
            content = path.read_text(encoding="utf-8")
            pattern = re.compile(r"^(focal_length_px\s*:\s*).*$", flags=re.MULTILINE)
            if pattern.search(content):
                updated = pattern.sub(rf"\g<1>{rounded_value}", content, count=1)
                path.write_text(updated, encoding="utf-8")
                return rounded_value

        data: Dict[str, Any] = {}
        if path.is_file():
            with path.open("r", encoding="utf-8") as file:
                data = yaml.safe_load(file) or {}
        data["focal_length_px"] = rounded_value
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)
        return rounded_value

    @staticmethod
    def _load_calibration_config(
        calibration_config: Optional[Union[Mapping[str, Any], str, Path]],
    ) -> Dict[str, Any]:
        """Load calibration parameters from a dict or YAML file path."""
        if isinstance(calibration_config, Mapping):
            return dict(calibration_config)

        path = (
            Path(calibration_config)
            if calibration_config is not None
            else DEFAULT_CALIBRATION_PATH
        )
        if not path.is_file():
            logger.warning(
                "Calibration file %s not found; using default pinhole parameters.",
                path,
            )
            return {}

        with path.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file) or {}

    def _query_depth_map(self, frame: Optional[np.ndarray]) -> Optional[np.ndarray]:
        """Run optional monocular depth estimator once per frame if enabled."""
        if (
            not self.use_monocular_depth
            or self.depth_estimator is None
            or frame is None
        ):
            return None

        if hasattr(self.depth_estimator, "predict"):
            return self.depth_estimator.predict(frame)
        if callable(self.depth_estimator):
            return self.depth_estimator(frame)
        return None

    @staticmethod
    def _extract_distance_cm_from_depth(
        depth_map: Optional[np.ndarray],
        bbox: List[int],
    ) -> Optional[float]:
        """Sample median depth (converted to cm) inside the central bbox region."""
        if depth_map is None or getattr(depth_map, "ndim", 0) < 2:
            return None

        x1, y1, x2, y2 = bbox
        h, w = depth_map.shape[:2]
        x1, x2 = max(0, x1), min(w, x2)
        y1, y2 = max(0, y1), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return None

        # Use central 50% crop of bbox to reduce background leakage around edges.
        pad_x = (x2 - x1) // 4
        pad_y = (y2 - y1) // 4
        roi = depth_map[y1 + pad_y : y2 - pad_y, x1 + pad_x : x2 - pad_x]
        if roi.size == 0:
            roi = depth_map[y1:y2, x1:x2]

        median_depth_m = float(np.median(roi))
        if median_depth_m <= 0:
            return None
        return median_depth_m * 100.0

    def _estimate_height_from_ground_plane(
        self,
        y1: int,
        y2: int,
        frame_height: int,
    ) -> Optional[float]:
        """Estimate height (cm) via ground-plane ray intersection when valid."""
        if self.camera_height_cm <= 0 or frame_height <= 0:
            return None

        # Skip ground-plane estimation if feet are likely clipped at bottom edge.
        if y2 >= frame_height - 2:
            return None

        cy = frame_height / 2.0
        foot_angle = self._tilt_rad + math.atan2(y2 - cy, self.focal_length_px)
        # Require ray to point meaningfully below the horizon to avoid blow-up.
        if foot_angle <= 0.02 or foot_angle >= (math.pi / 2.0 - 0.02):
            return None

        head_angle = self._tilt_rad + math.atan2(y1 - cy, self.focal_length_px)
        tan_foot = math.tan(foot_angle)
        tan_head = math.tan(head_angle)

        ground_distance_cm = self.camera_height_cm / tan_foot
        height_cm = ground_distance_cm * (tan_foot - tan_head)
        if height_cm <= 0:
            return None
        return height_cm

    def estimate(
        self,
        frame: Optional[np.ndarray],
        detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Enrich detections with real-world ``dimensions`` metadata.

        Args:
            frame: Current BGR frame (used for image geometry / optional depth map).
            detections: Standardized detection dicts from ``BaseDetector.predict()``.

        Returns:
            List of detection dictionaries, each augmented with:
            ``"dimensions": {"height_cm": float, "width_cm": float, "distance_m": float}``.
        """
        if not detections:
            return []

        frame_height = (
            int(frame.shape[0])
            if frame is not None and getattr(frame, "ndim", 0) >= 2
            else 0
        )
        depth_map = self._query_depth_map(frame)

        enriched: List[Dict[str, Any]] = []
        for det in detections:
            item = dict(det)
            bbox = det.get("bbox")
            if not bbox or len(bbox) != 4:
                item["dimensions"] = {
                    "height_cm": 0.0,
                    "width_cm": 0.0,
                    "distance_m": 0.0,
                }
                enriched.append(item)
                continue

            x1, y1, x2, y2 = (int(v) for v in bbox)
            w_px = max(0, x2 - x1)
            h_px = max(0, y2 - y1)

            if h_px <= 0 or w_px <= 0:
                item["dimensions"] = {
                    "height_cm": 0.0,
                    "width_cm": 0.0,
                    "distance_m": 0.0,
                }
                enriched.append(item)
                continue

            # 1. Estimate distance (cm) via optional depth model or pinhole model
            depth_distance_cm = self._extract_distance_cm_from_depth(
                depth_map, [x1, y1, x2, y2]
            )
            if depth_distance_cm is not None:
                distance_cm = depth_distance_cm
                height_cm = (h_px * distance_cm) / (
                    self.focal_length_px * self._cos_tilt
                )
            else:
                distance_cm = (
                    self.known_person_height_cm * self.focal_length_px * self._cos_tilt
                ) / h_px
                ground_height = self._estimate_height_from_ground_plane(
                    y1, y2, frame_height
                )
                height_cm = (
                    ground_height
                    if ground_height is not None
                    else (h_px * distance_cm) / (self.focal_length_px * self._cos_tilt)
                )

            # 2. Estimate real-world width (cm) using pinhole projection
            width_cm = (w_px * distance_cm) / self.focal_length_px
            distance_m = distance_cm / 100.0

            item["dimensions"] = {
                "height_cm": round(float(height_cm), 1),
                "width_cm": round(float(width_cm), 1),
                "distance_m": round(float(distance_m), 2),
            }
            enriched.append(item)

        return enriched
