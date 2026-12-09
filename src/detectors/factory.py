"""Factory and registry mapping for instantiating detector backends."""

from typing import Any, Dict, Type

from src.detectors.base_detector import BaseDetector
from src.detectors.rtdetr_detector import RTDETRDetector
from src.detectors.yolo_detector import YOLODetector

# Register new detector backends by adding a single entry below:
# e.g., "custom_cnn": CustomCNNDetector
DETECTOR_REGISTRY: Dict[str, Type[BaseDetector]] = {
    "yolo": YOLODetector,
    "rtdetr": RTDETRDetector,
}


def create_detector(config: Dict[str, Any]) -> BaseDetector:
    """Instantiate the active detector specified in ``config['active_model']``.

    Args:
        config: Parsed dictionary from ``configs/models.yaml``.

    Returns:
        An initialized instance of a ``BaseDetector`` subclass.

    Raises:
        ValueError: If ``active_model`` is missing or not registered.
    """
    active_model = str(config.get("active_model", "")).strip().lower()
    if not active_model:
        raise ValueError("Missing 'active_model' in detector configuration.")

    detector_cls = DETECTOR_REGISTRY.get(active_model)
    if detector_cls is None:
        supported = ", ".join(sorted(DETECTOR_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported detector model: {active_model!r}. "
            f"Available models: [{supported}]"
        )

    return detector_cls(config)


class DetectorFactory:
    """Object-oriented wrapper around ``create_detector`` and ``DETECTOR_REGISTRY``."""

    @staticmethod
    def create_detector(config: Dict[str, Any]) -> BaseDetector:
        """Create a detector instance from configuration."""
        return create_detector(config)
