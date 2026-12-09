"""Interactive single-point camera focal length calibration tool.

Usage:
    python tools/calibrate_camera.py
    python tools/calibrate_camera.py --height 170 --distance 250
"""

import argparse
import logging
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.capture.video_stream import VideoStream, VideoStreamError  # noqa: E402
from src.detectors.factory import create_detector  # noqa: E402
from src.utils.visualizer import Visualizer  # noqa: E402

CONFIGS_DIR = PROJECT_ROOT / "configs"
DEFAULT_CAMERA_CONFIG = CONFIGS_DIR / "camera.yaml"
DEFAULT_MODELS_CONFIG = CONFIGS_DIR / "models.yaml"
DEFAULT_CALIBRATION_CONFIG = CONFIGS_DIR / "calibration.yaml"

logger = logging.getLogger(__name__)


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file into a dictionary."""
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def save_focal_length(calibration_path: Path, focal_length_px: float) -> None:
    """Update ``focal_length_px`` in ``configs/calibration.yaml``."""
    rounded_value = round(float(focal_length_px), 2)

    if calibration_path.is_file():
        content = calibration_path.read_text(encoding="utf-8")
        pattern = re.compile(r"^(focal_length_px\s*:\s*).*$", flags=re.MULTILINE)
        if pattern.search(content):
            updated = pattern.sub(rf"\g<1>{rounded_value}", content, count=1)
            calibration_path.write_text(updated, encoding="utf-8")
            return

    data = load_yaml(calibration_path) if calibration_path.is_file() else {}
    data["focal_length_px"] = rounded_value
    calibration_path.parent.mkdir(parents=True, exist_ok=True)
    with calibration_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(data, file, sort_keys=False, allow_unicode=True)


def prompt_positive_float(prompt_text: str, default: Optional[float] = None) -> float:
    """Prompt the user in the terminal for a positive floating-point number."""
    while True:
        suffix = f" [mặc định: {default}]" if default is not None else ""
        raw = input(f"{prompt_text}{suffix}: ").strip()
        if not raw and default is not None:
            return float(default)
        try:
            value = float(raw)
        except ValueError:
            print("Giá trị không hợp lệ. Vui lòng nhập một số dương.")
            continue
        if value <= 0:
            print("Giá trị phải lớn hơn 0.")
            continue
        return value


def select_target_person(detections: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    """Select the primary person detection (largest bounding box by height)."""
    person_dets = [
        det
        for det in detections
        if det.get("class_id") == 0 or str(det.get("label", "")).lower() == "person"
    ]
    candidates = person_dets if person_dets else detections
    if not candidates:
        return None

    return max(
        candidates,
        key=lambda det: max(0, det["bbox"][3] - det["bbox"][1]),
    )


def draw_calibration_hud(
    frame: np.ndarray,
    target: Optional[Dict[str, Any]],
    real_height_cm: float,
    real_distance_cm: float,
    last_focal_px: Optional[float],
    status_message: str,
) -> np.ndarray:
    """Render calibration measurements and instructions onto the preview frame."""
    overlay = frame.copy()
    lines: List[Tuple[str, Tuple[int, int, int]]] = [
        (
            f"Height: {real_height_cm:.1f} cm | Distance: {real_distance_cm:.1f} cm",
            (255, 255, 255),
        ),
    ]

    if target is not None:
        x1, y1, x2, y2 = target["bbox"]
        pixel_height = max(0, y2 - y1)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 200, 255), 3, cv2.LINE_AA)
        lines.append((f"Detected pixel_height: {pixel_height} px", (0, 255, 255)))
    else:
        lines.append(("No person detected - step into frame", (0, 120, 255)))

    if last_focal_px is not None:
        lines.append((f"Saved focal_length_px: {last_focal_px:.2f}", (0, 255, 120)))

    if status_message:
        lines.append((status_message, (180, 255, 180)))

    lines.append(("Press 'c' to calibrate | 'q' to quit", (220, 220, 220)))

    box_h = 20 + len(lines) * 28
    cv2.rectangle(overlay, (10, 10), (540, 10 + box_h), (20, 20, 20), cv2.FILLED)

    for idx, (text, color) in enumerate(lines):
        y_pos = 38 + idx * 28
        cv2.putText(
            overlay,
            text,
            (22, y_pos),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )

    return overlay


def parse_args() -> argparse.Namespace:
    """Parse optional CLI overrides for calibration."""
    parser = argparse.ArgumentParser(
        description="Calibrate camera focal length (px) using a person detection."
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Override camera source from configs/camera.yaml.",
    )
    parser.add_argument(
        "--height",
        type=float,
        default=None,
        help="Actual height of the person in cm (skips terminal prompt if set).",
    )
    parser.add_argument(
        "--distance",
        type=float,
        default=None,
        help="Actual distance from camera to person in cm (skips prompt if set).",
    )
    return parser.parse_args()


def main() -> int:
    """Run interactive camera focal-length calibration."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args()

    try:
        camera_config = load_yaml(DEFAULT_CAMERA_CONFIG)
        models_config = load_yaml(DEFAULT_MODELS_CONFIG)
        calibration_config = (
            load_yaml(DEFAULT_CALIBRATION_CONFIG)
            if DEFAULT_CALIBRATION_CONFIG.is_file()
            else {}
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    if args.source is not None:
        camera_config["source"] = (
            int(args.source) if args.source.isdigit() else args.source
        )

    default_height = float(calibration_config.get("known_person_height_cm", 170.0))

    print("\n=== CÔNG CỤ HIỆU CHUẨN TIÊU CỰ CAMERA (vision-sense-core) ===")
    if args.height is not None:
        if args.height <= 0:
            logger.error("--height must be greater than 0.")
            return 1
        real_height_cm = float(args.height)
    else:
        real_height_cm = prompt_positive_float(
            "Nhập chiều cao thực tế của bạn (cm)",
            default=default_height,
        )

    if args.distance is not None:
        if args.distance <= 0:
            logger.error("--distance must be greater than 0.")
            return 1
        real_distance_cm = float(args.distance)
    else:
        real_distance_cm = prompt_positive_float(
            "Nhập khoảng cách thực tế đứng trước camera (cm)"
        )

    print(
        f"\nĐã thiết lập: Chiều cao = {real_height_cm:.1f} cm | "
        f"Khoảng cách = {real_distance_cm:.1f} cm."
    )
    print("Hãy đứng thẳng trước camera sao cho toàn thân nằm gọn trong khung hình.")
    print("Nhấn phím 'c' trên cửa sổ camera để đo & lưu tiêu cự, nhấn 'q' để thoát.\n")

    stream = VideoStream(camera_config)
    detector = create_detector(models_config)
    visualizer = Visualizer()
    window_name = "Vision Sense Core - Camera Calibration"

    last_focal_px: Optional[float] = None
    status_message = ""

    try:
        with stream:
            while True:
                ok, frame = stream.read()
                if not ok or frame is None:
                    logger.warning("Không đọc được frame từ nguồn video.")
                    break

                detections = detector.predict(frame)
                target = select_target_person(detections)

                annotated = visualizer.draw(frame, detections)
                preview = draw_calibration_hud(
                    annotated,
                    target=target,
                    real_height_cm=real_height_cm,
                    real_distance_cm=real_distance_cm,
                    last_focal_px=last_focal_px,
                    status_message=status_message,
                )

                cv2.imshow(window_name, preview)
                key = cv2.waitKey(1) & 0xFF

                if key in (ord("q"), 27):
                    break

                if key == ord("c"):
                    if target is None:
                        status_message = "Failed: no person detected!"
                        print("[CẢNH BÁO] Chưa phát hiện thấy người trong khung hình.")
                        continue

                    _, y1, _, y2 = target["bbox"]
                    pixel_height = y2 - y1
                    if pixel_height <= 0:
                        status_message = "Failed: invalid bounding box height!"
                        print("[CẢNH BÁO] Chiều cao bounding box không hợp lệ.")
                        continue

                    focal_length_px = (pixel_height * real_distance_cm) / real_height_cm
                    save_focal_length(DEFAULT_CALIBRATION_CONFIG, focal_length_px)
                    last_focal_px = round(focal_length_px, 2)
                    status_message = f"Calibration saved ({last_focal_px:.2f} px)!"

                    print(
                        f"[THÀNH CÔNG] pixel_height={pixel_height}px -> "
                        f"focal_length_px={last_focal_px:.2f} "
                        f"(đã lưu vào {DEFAULT_CALIBRATION_CONFIG})"
                    )
    except (VideoStreamError, FileNotFoundError, ValueError) as exc:
        logger.error("Calibration failed: %s", exc)
        return 1
    except KeyboardInterrupt:
        print("\nĐã dừng hiệu chuẩn.")
    finally:
        stream.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
