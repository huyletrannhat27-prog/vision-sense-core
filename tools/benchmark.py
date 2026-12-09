"""Automated performance benchmark tool for vision-sense-core detectors.

Usage:
    python tools/benchmark.py --source data/samples/test.mp4 --models yolo rtdetr --frames 300
    python tools/benchmark.py --source iriun --models yolo rtdetr --frames 150
"""

import argparse
import copy
import csv
from datetime import datetime
import gc
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture.video_stream import VideoStream, VideoStreamError  # noqa: E402
from src.detectors.factory import DETECTOR_REGISTRY, create_detector  # noqa: E402

CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CAMERA_CONFIG = CONFIGS_DIR / "camera.yaml"
DEFAULT_MODELS_CONFIG = CONFIGS_DIR / "models.yaml"
DEFAULT_OUTPUT_CSV = PROJECT_ROOT / "reports" / "benchmark_results.csv"

logger = logging.getLogger(__name__)


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML configuration file into a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def normalize_source(raw_source: Any) -> Any:
    """Convert numeric string sources like '0' into integers."""
    if isinstance(raw_source, str):
        cleaned = raw_source.strip()
        if cleaned.isdigit():
            return int(cleaned)
        if cleaned.lower() == "iriun":
            return "iriun"
        return cleaned
    return raw_source


def _is_local_video_file(source: Any) -> bool:
    """Return True if source refers to an existing local file path."""
    if isinstance(source, int):
        return False
    if isinstance(source, str) and source.strip().lower() == "iriun":
        return False
    return Path(str(source)).is_file()


def iter_video_file_frames(
    file_path: Path,
    total_needed: int,
) -> Iterable[np.ndarray]:
    """Yield ``total_needed`` frames sequentially from a video file, looping at EOF."""
    cap = cv2.VideoCapture(str(file_path))
    if not cap.isOpened():
        cap.release()
        raise VideoStreamError(f"Unable to open video file: {file_path}")

    yielded = 0
    consecutive_failures = 0
    try:
        while yielded < total_needed:
            ok, frame = cap.read()
            if ok and frame is not None:
                consecutive_failures = 0
                yielded += 1
                yield frame
                continue

            # Reached EOF: rewind to frame 0 so shorter videos can still run N frames.
            if yielded > 0 and consecutive_failures == 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                consecutive_failures += 1
                continue

            raise VideoStreamError(
                f"Failed to read frames from video file: {file_path}"
            )
    finally:
        cap.release()


def iter_live_stream_frames(
    source: Any,
    camera_config: Dict[str, Any],
    total_needed: int,
) -> Iterable[np.ndarray]:
    """Yield ``total_needed`` frames from a webcam, Iriun, or RTSP stream."""
    stream_cfg = dict(camera_config)
    stream_cfg["source"] = source
    stream = VideoStream(stream_cfg)

    with stream:
        for _ in range(total_needed):
            ok, frame = stream.read()
            if not ok or frame is None:
                raise VideoStreamError(
                    f"Stream ended or frame unavailable from source: {source!r}"
                )
            yield frame


def release_detector_memory() -> None:
    """Trigger garbage collection and clear CUDA cache (if available) between runs."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def benchmark_single_model(
    model_name: str,
    base_models_config: Dict[str, Any],
    source: Any,
    camera_config: Dict[str, Any],
    warmup_frames: int,
    measure_frames: int,
    device_override: Optional[str] = None,
    conf_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Load one detector, run warm-up + measured frames, and return metric summary."""
    cfg = copy.deepcopy(base_models_config)
    cfg["active_model"] = model_name
    if conf_override is not None:
        cfg["conf_threshold"] = conf_override

    model_block = cfg.setdefault(model_name, {})
    if isinstance(model_block, dict) and device_override is not None:
        model_block["device"] = device_override

    weights = (
        str(model_block.get("weights", "N/A"))
        if isinstance(model_block, dict)
        else "N/A"
    )
    device = (
        str(model_block.get("device", "cpu"))
        if isinstance(model_block, dict)
        else "cpu"
    )

    logger.info(
        "Benchmarking model=%r (weights=%s, device=%s, warmup=%d, frames=%d)...",
        model_name,
        weights,
        device,
        warmup_frames,
        measure_frames,
    )

    detector = create_detector(cfg)
    total_needed = warmup_frames + measure_frames

    is_file = _is_local_video_file(source)
    frame_iter = (
        iter_video_file_frames(Path(str(source)), total_needed)
        if is_file
        else iter_live_stream_frames(source, camera_config, total_needed)
    )

    latencies_ms: List[float] = []
    confidences: List[float] = []
    total_detections = 0

    try:
        for frame_idx, frame in enumerate(frame_iter):
            t_start = time.perf_counter()
            detections = detector.predict(frame)
            t_end = time.perf_counter()

            if frame_idx < warmup_frames:
                continue

            latencies_ms.append((t_end - t_start) * 1000.0)
            total_detections += len(detections)
            for det in detections:
                confidences.append(float(det.get("confidence", 0.0)))
    finally:
        del detector
        release_detector_memory()

    measured_count = len(latencies_ms)
    total_time_ms = sum(latencies_ms)
    avg_latency_ms = (total_time_ms / measured_count) if measured_count > 0 else 0.0
    avg_fps = (1000.0 / avg_latency_ms) if avg_latency_ms > 0.0 else 0.0
    mean_confidence = (
        (sum(confidences) / len(confidences)) if confidences else 0.0
    )

    return {
        "model": model_name,
        "weights": weights,
        "device": device,
        "frames_measured": measured_count,
        "avg_inference_latency_ms": round(avg_latency_ms, 2),
        "avg_fps": round(avg_fps, 2),
        "mean_confidence": round(mean_confidence, 4),
        "total_detections": total_detections,
        "source": str(source),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def format_markdown_table(results: List[Dict[str, Any]]) -> str:
    """Format benchmark results into a clean Markdown/ASCII comparison table."""
    headers = [
        "Model",
        "Weights",
        "Device",
        "Frames",
        "Avg Latency (ms)",
        "Avg FPS",
        "Mean Confidence",
        "Total Detections",
    ]
    rows: List[List[str]] = [
        [
            str(r["model"]),
            str(r["weights"]),
            str(r["device"]),
            str(r["frames_measured"]),
            f"{r['avg_inference_latency_ms']:.2f}",
            f"{r['avg_fps']:.2f}",
            f"{r['mean_confidence']:.4f}",
            str(r["total_detections"]),
        ]
        for r in results
    ]

    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows))
        for col in range(len(headers))
    ]

    def _fmt_row(values: Sequence[str]) -> str:
        padded = [
            f" {val:<{widths[i]}} " for i, val in enumerate(values)
        ]
        return "|" + "|".join(padded) + "|"

    separator = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    lines = [_fmt_row(headers), separator, *(_fmt_row(row) for row in rows)]
    return "\n".join(lines)


def save_results_csv(results: List[Dict[str, Any]], output_path: Path) -> None:
    """Save benchmark metrics to a CSV file for reporting and slides."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model",
        "weights",
        "device",
        "frames_measured",
        "avg_inference_latency_ms",
        "avg_fps",
        "mean_confidence",
        "total_detections",
        "source",
        "timestamp",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for detector benchmarking."""
    parser = argparse.ArgumentParser(
        description="Benchmark object detection models in vision-sense-core."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Video file path, camera ID (0, 1), 'iriun', or RTSP URL.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DETECTOR_REGISTRY.keys()),
        help="List of registered model names to benchmark (e.g., yolo rtdetr).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        default=300,
        help="Number of frames to measure per model after warm-up (default: 300).",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Number of warm-up frames before measurement (default: 20).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override for all models (e.g., cpu, cuda).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Optional confidence threshold override (0.0 - 1.0).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_CSV,
        help="Output CSV path (default: reports/benchmark_results.csv).",
    )
    parser.add_argument(
        "--camera-config",
        type=Path,
        default=DEFAULT_CAMERA_CONFIG,
        help="Path to camera YAML configuration.",
    )
    parser.add_argument(
        "--models-config",
        type=Path,
        default=DEFAULT_MODELS_CONFIG,
        help="Path to models YAML configuration.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run benchmark across selected models, print comparison table, and save CSV."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if args.frames <= 0:
        logger.error("--frames must be greater than 0.")
        return 1
    if args.warmup < 0:
        logger.error("--warmup must be >= 0.")
        return 1

    try:
        camera_config = load_yaml(args.camera_config)
        models_config = load_yaml(args.models_config)
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    raw_source = (
        args.source if args.source is not None else camera_config.get("source", 0)
    )
    source = normalize_source(raw_source)

    results: List[Dict[str, Any]] = []
    for raw_model in args.models:
        model_name = raw_model.strip().lower()
        try:
            summary = benchmark_single_model(
                model_name=model_name,
                base_models_config=models_config,
                source=source,
                camera_config=camera_config,
                warmup_frames=args.warmup,
                measure_frames=args.frames,
                device_override=args.device,
                conf_override=args.conf,
            )
            results.append(summary)
        except (FileNotFoundError, VideoStreamError, ValueError, RuntimeError) as exc:
            logger.error("Failed to benchmark model %r: %s", model_name, exc)

    if not results:
        logger.error("No benchmark results were collected.")
        return 1

    print("\n=== VISION SENSE CORE - BENCHMARK RESULTS ===")
    print(f"Source: {source} | Warm-up: {args.warmup} frames | Measured: {args.frames} frames\n")
    print(format_markdown_table(results))

    save_results_csv(results, args.output)
    print(f"\nSaved benchmark CSV report to: {args.output}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
