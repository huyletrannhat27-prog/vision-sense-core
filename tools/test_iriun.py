"""Standalone diagnostic tool to scan cameras and preview Iriun Webcam.

Usage:
    python tools/test_iriun.py
    python tools/test_iriun.py --width 1280 --height 720 --max-index 5
"""

import argparse
from datetime import datetime
import logging
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture.video_stream import (  # noqa: E402
    VideoStream,
    VideoStreamError,
    _open_camera_capture,
)

CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CAMERA_CONFIG = CONFIGS_DIR / "camera.yaml"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

logger = logging.getLogger(__name__)


def load_camera_defaults() -> Dict[str, Any]:
    """Load width/height/fps defaults from configs/camera.yaml if available."""
    if not DEFAULT_CAMERA_CONFIG.is_file():
        return {"width": 1280, "height": 720, "fps": 30}
    with DEFAULT_CAMERA_CONFIG.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def get_enumerated_camera_names() -> Dict[int, str]:
    """Return a mapping of {camera_index: device_name} via cv2_enumerate_cameras."""
    names: Dict[int, str] = {}
    try:
        from cv2_enumerate_cameras import enumerate_cameras  # type: ignore

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cameras = list(enumerate_cameras(backend))
        if not cameras and backend != cv2.CAP_ANY:
            cameras = list(enumerate_cameras())

        for cam in cameras:
            raw_idx = int(cam.index)
            cam_backend = int(getattr(cam, "backend", 0) or 0)
            cam_index = (
                raw_idx - cam_backend
                if cam_backend > 0 and raw_idx >= cam_backend
                else raw_idx
            )
            cam_name = str(getattr(cam, "name", "") or "Unknown Device")
            names[cam_index] = cam_name
    except ImportError:
        pass
    return names


def scan_connected_cameras(
    max_index: int = 5,
    width: int = 1280,
    height: int = 720,
) -> List[Dict[str, Any]]:
    """Probe camera indices 0..max_index-1 and collect device info & resolution."""
    device_names = get_enumerated_camera_names()
    probe_indices = sorted(set(range(max_index)) | set(device_names.keys()))
    discovered: List[Dict[str, Any]] = []

    for idx in probe_indices:
        if idx < 0:
            continue
        cap = _open_camera_capture(idx)
        try:
            if not cap.isOpened():
                continue
            if width > 0:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            if height > 0:
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            discovered.append(
                {
                    "id": idx,
                    "name": device_names.get(idx, "Generic / Unnamed Camera"),
                    "width": actual_w,
                    "height": actual_h,
                    "fps": actual_fps,
                }
            )
        finally:
            cap.release()

    return discovered


def print_camera_table(cameras: List[Dict[str, Any]]) -> None:
    """Print discovered cameras to the terminal in a readable format."""
    print("\n=== DANH SÁCH CAMERA ĐANG KẾT NỐI ===")
    if not cameras:
        print("Không phát hiện thấy camera nào kết nối trên máy.")
        return

    for cam in cameras:
        fps_info = f"{cam['fps']:.1f} FPS" if cam["fps"] > 0 else "N/A"
        print(
            f"  [ID {cam['id']}] {cam['name']} | "
            f"Resolution: {cam['width']}x{cam['height']} | Reported FPS: {fps_info}"
        )
    print()


def draw_preview_hud(
    frame: np.ndarray,
    camera_id: int,
    fps: float,
    read_latency_ms: float,
    status_message: str,
) -> np.ndarray:
    """Render FPS, frame read latency, and shortcut hints onto a preview copy."""
    overlay = frame.copy()
    frame_h, frame_w = overlay.shape[:2]

    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        (
            f"Iriun Camera ID: {camera_id} | {frame_w}x{frame_h}",
            (255, 255, 255),
        ),
        (
            f"FPS: {fps:.1f} | Read Latency: {read_latency_ms:.2f} ms",
            (0, 255, 120),
        ),
        (
            "Shortcuts: [s] Save sample to data/samples/ | [q] Quit",
            (0, 220, 255),
        ),
    ]
    if status_message:
        lines.append((status_message, (180, 255, 180)))

    box_h = 18 + len(lines) * 28
    box_w = min(frame_w - 20, 620)
    cv2.rectangle(overlay, (10, 10), (10 + box_w, 10 + box_h), (20, 20, 20), cv2.FILLED)

    for idx, (text, color) in enumerate(lines):
        cv2.putText(
            overlay,
            text,
            (22, 36 + idx * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            color,
            2,
            cv2.LINE_AA,
        )

    return overlay


def save_sample_frame(frame: np.ndarray, samples_dir: Path = SAMPLES_DIR) -> Path:
    """Save the raw preview frame to data/samples/ with a timestamped filename."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    output_path = samples_dir / f"iriun_sample_{timestamp}.jpg"
    if not cv2.imwrite(str(output_path), frame):
        raise OSError(f"Failed to write sample image to {output_path}")
    return output_path


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the Iriun diagnostic tool."""
    defaults = load_camera_defaults()
    parser = argparse.ArgumentParser(
        description="Scan connected cameras and test Iriun Webcam stream."
    )
    parser.add_argument(
        "--max-index",
        type=int,
        default=5,
        help="Maximum camera index to probe during scan (default: 5).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=int(defaults.get("width", 1280)),
        help="Requested capture width in pixels.",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=int(defaults.get("height", 720)),
        help="Requested capture height in pixels.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=int(defaults.get("fps", 30)),
        help="Requested target FPS.",
    )
    return parser.parse_args()


def main() -> int:
    """Scan cameras, open Iriun Webcam preview, and handle sample capture."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    cameras = scan_connected_cameras(
        max_index=args.max_index,
        width=args.width,
        height=args.height,
    )
    print_camera_table(cameras)

    try:
        stream = VideoStream(
            source="iriun",
            width=args.width,
            height=args.height,
            fps=args.fps,
        )
    except (VideoStreamError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    camera_id = int(stream.source)
    window_name = f"Vision Sense Core - Iriun Test (ID {camera_id})"
    status_message = ""
    status_expire_time = 0.0

    print(
        f"Đang mở luồng xem trước Iriun Webcam (Camera ID = {camera_id})...\n"
        "Nhấn 's' để chụp ảnh mẫu vào data/samples/, nhấn 'q' để thoát."
    )

    try:
        with stream:
            prev_time = time.perf_counter()
            fps_smoothed = 0.0
            latency_smoothed_ms = 0.0

            while True:
                t_read_start = time.perf_counter()
                ok, frame = stream.read()
                t_read_end = time.perf_counter()

                if not ok or frame is None:
                    logger.warning("Không đọc được frame từ Iriun Webcam.")
                    break

                read_ms = (t_read_end - t_read_start) * 1000.0
                latency_smoothed_ms = (
                    read_ms
                    if latency_smoothed_ms == 0.0
                    else (0.9 * latency_smoothed_ms + 0.1 * read_ms)
                )

                dt = t_read_end - prev_time
                prev_time = t_read_end
                if dt > 0.0:
                    instant_fps = 1.0 / dt
                    fps_smoothed = (
                        instant_fps
                        if fps_smoothed == 0.0
                        else (0.9 * fps_smoothed + 0.1 * instant_fps)
                    )

                if status_message and time.perf_counter() > status_expire_time:
                    status_message = ""

                preview = draw_preview_hud(
                    frame,
                    camera_id=camera_id,
                    fps=fps_smoothed,
                    read_latency_ms=latency_smoothed_ms,
                    status_message=status_message,
                )
                cv2.imshow(window_name, preview)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s"):
                    saved_path = save_sample_frame(frame)
                    status_message = f"Saved: {saved_path.name}"
                    status_expire_time = time.perf_counter() + 3.0
                    print(f"[SAMPLE] Đã lưu ảnh mẫu tại: {saved_path}")
    except (VideoStreamError, OSError, ValueError) as exc:
        logger.error("Lỗi khi kiểm tra Iriun Webcam: %s", exc)
        return 1
    except KeyboardInterrupt:
        print("\nĐã dừng kiểm tra Iriun Webcam.")
    finally:
        stream.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
