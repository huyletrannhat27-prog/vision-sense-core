"""Application entrypoint for vision-sense-core."""

import argparse
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

import yaml

from src.analytics.size_estimator import SizeEstimator
from src.capture.video_stream import VideoStream, VideoStreamError
from src.core.event_bus import EventBus
from src.core.pipeline import VisionPipeline
from src.detectors.factory import create_detector

BASE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = BASE_DIR / "configs"


def load_yaml_config(path: Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse command-line arguments to override YAML configuration values."""
    parser = argparse.ArgumentParser(
        description="Vision Sense Core - Modular real-time computer vision system."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Override camera/video source (e.g., 0, iriun, rtsp://..., path/to/video.mp4).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override active detector model (e.g., yolo).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Override detection confidence threshold (0.0 - 1.0).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override inference device for the active model (e.g., cpu, cuda).",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=CONFIGS_DIR / "camera.yaml",
        help="Path to camera YAML configuration file.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=CONFIGS_DIR / "models.yaml",
        help="Path to models YAML configuration file.",
    )
    parser.add_argument(
        "--calibration-config",
        type=Path,
        default=CONFIGS_DIR / "calibration.yaml",
        help="Path to camera calibration YAML configuration file.",
    )
    parser.add_argument(
        "--no-measure",
        action="store_true",
        help="Disable real-world size estimation and run object detection only.",
    )
    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Run pipeline without opening an OpenCV display window.",
    )
    return parser.parse_args(argv)


def apply_cli_overrides(
    camera_config: Dict[str, Any],
    models_config: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Apply CLI flag overrides onto loaded YAML dictionaries in-place."""
    if args.source is not None:
        cleaned_source = args.source.strip()
        if cleaned_source.isdigit():
            camera_config["source"] = int(cleaned_source)
        elif cleaned_source.lower() == "iriun":
            camera_config["source"] = "iriun"
        else:
            camera_config["source"] = cleaned_source

    if args.model is not None:
        models_config["active_model"] = args.model

    if args.conf is not None:
        models_config["conf_threshold"] = args.conf

    if args.device is not None:
        active_model = str(models_config.get("active_model", "yolo")).strip().lower()
        model_block = models_config.setdefault(active_model, {})
        if isinstance(model_block, dict):
            model_block["device"] = args.device


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Initialize configurations, components, and run the vision pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    try:
        camera_config = load_yaml_config(args.camera_config)
        models_config = load_yaml_config(args.models_config)
        apply_cli_overrides(camera_config, models_config, args)

        event_bus = EventBus()
        stream = VideoStream(camera_config)
        detector = create_detector(models_config)

        enable_measurement = not args.no_measure
        size_estimator = (
            SizeEstimator(calibration_config=args.calibration_config)
            if enable_measurement
            else None
        )

        pipeline = VisionPipeline(
            stream=stream,
            detector=detector,
            event_bus=event_bus,
            size_estimator=size_estimator,
            config=models_config,
            show_window=not args.no_display,
            enable_measurement=enable_measurement,
        )
        pipeline.run()
        return 0
    except (FileNotFoundError, VideoStreamError, ValueError) as exc:
        logging.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
