"""Threaded video stream capture for webcams, Iriun Webcam, RTSP/HTTP streams, and video files."""

from collections.abc import Mapping
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union
from urllib.parse import urlparse

import cv2
import numpy as np

logger = logging.getLogger(__name__)

VideoSource = Union[int, str, Path, Mapping[str, Any]]

_IRIUN_HELP_MESSAGE = (
    "Không tìm thấy tín hiệu Iriun Webcam (Iriun camera signal not found). "
    "Vui lòng kiểm tra:\n"
    "  1. Ứng dụng Iriun Webcam đã được mở trên cả điện thoại và máy tính (PC).\n"
    "  2. Điện thoại và PC đang kết nối chung mạng Wi-Fi, hoặc đã cắm cáp USB "
    "(bật USB Debugging trên Android nếu dùng USB).\n"
    "  (EN: Ensure the Iriun Webcam app is running on both phone & PC, and both "
    "devices share the same Wi-Fi network or are connected via USB.)"
)


class VideoStreamError(RuntimeError):
    """Raised when a video source cannot be opened or initialized."""


def _open_camera_capture(camera_index: int) -> cv2.VideoCapture:
    """Open a local/virtual camera index, preferring CAP_DSHOW on Windows."""
    if os.name == "nt":
        capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if capture.isOpened():
            return capture
        capture.release()
    return cv2.VideoCapture(camera_index)


def find_iriun_camera(max_index: int = 5) -> int:
    """Locate the Camera ID for Iriun Webcam.

    Uses ``cv2_enumerate_cameras`` (when installed) to match device names
    containing ``"Iriun"``. Otherwise probes indices ``0 .. max_index - 1``
    sequentially (preferring ``cv2.CAP_DSHOW`` on Windows) and falls back to
    ID ``1`` when a built-in webcam occupies ID ``0``.

    Args:
        max_index: Maximum number of camera indices to probe.

    Returns:
        Detected camera index for Iriun Webcam.

    Raises:
        VideoStreamError: If no Iriun Webcam device or signal can be found.
    """
    if max_index <= 0:
        raise ValueError(f"max_index must be positive, got {max_index}.")

    # 1. Prefer device-name enumeration via cv2_enumerate_cameras if available.
    try:
        from cv2_enumerate_cameras import enumerate_cameras  # type: ignore

        backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        cameras = list(enumerate_cameras(backend))
        if not cameras and backend != cv2.CAP_ANY:
            cameras = list(enumerate_cameras())

        for cam in cameras:
            cam_name = str(getattr(cam, "name", "") or "")
            if "iriun" in cam_name.lower():
                raw_idx = int(cam.index)
                cam_backend = int(getattr(cam, "backend", 0) or 0)
                cam_index = (
                    raw_idx - cam_backend
                    if cam_backend > 0 and raw_idx >= cam_backend
                    else raw_idx
                )
                logger.info(
                    "Found Iriun Webcam: %r at camera index %d.",
                    cam_name,
                    cam_index,
                )
                return cam_index

        if cameras:
            available_names = [
                f"{getattr(c, 'index', '?')}: {getattr(c, 'name', 'unknown')}"
                for c in cameras
            ]
            raise VideoStreamError(
                f"{_IRIUN_HELP_MESSAGE}\n"
                f"Thiết bị hiện có (Detected devices): {', '.join(available_names)}"
            )
    except ImportError:
        logger.debug(
            "cv2_enumerate_cameras is not installed; falling back to index probing."
        )

    # 2. Fallback: sequentially probe camera indices.
    available_indices: List[int] = []
    for idx in range(max_index):
        cap = _open_camera_capture(idx)
        try:
            if cap.isOpened():
                available_indices.append(idx)
        finally:
            cap.release()

    if not available_indices:
        raise VideoStreamError(_IRIUN_HELP_MESSAGE)

    # If built-in webcam is at ID 0 and a secondary camera exists, prefer ID 1.
    if 0 in available_indices and 1 in available_indices:
        logger.info(
            "Built-in webcam detected at ID 0; falling back to secondary camera ID 1 for Iriun."
        )
        return 1

    for idx in available_indices:
        if idx >= 1:
            logger.info("Using secondary camera ID %d for Iriun.", idx)
            return idx

    logger.warning(
        "Only camera ID 0 is available and cv2_enumerate_cameras is not installed "
        "to verify its name; using ID 0."
    )
    return available_indices[0]


class VideoStream:
    """Thread-safe, non-blocking video stream reader.

    Continuously grabs frames in a background daemon thread so that calls to
    ``read()`` always receive the most recent frame without buffer buildup
    or frame-lag (especially important for live RTSP/Iriun cameras).
    """

    def __init__(
        self,
        source: VideoSource = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        if isinstance(source, Mapping):
            raw_source = source.get("source", 0)
            width = int(source.get("width", width))
            height = int(source.get("height", height))
            fps = int(source.get("fps", fps))
        else:
            raw_source = source

        self._is_iriun: bool = (
            isinstance(raw_source, str) and raw_source.strip().lower() == "iriun"
        )
        if self._is_iriun:
            self.source: Union[int, str] = find_iriun_camera()
            self._is_file = False
        else:
            self.source, self._is_file = self._parse_source(raw_source)

        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)

        self._capture: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()

        self._ret: bool = False
        self._frame: Optional[np.ndarray] = None
        self._stream_fps: float = float(self.fps) if self.fps > 0 else 30.0

    @staticmethod
    def _parse_source(raw_source: Any) -> Tuple[Union[int, str], bool]:
        """Normalize ``source`` into an OpenCV-compatible value and detect file sources."""
        if isinstance(raw_source, bool) or raw_source is None:
            raise ValueError(f"Invalid video source: {raw_source!r}")

        if isinstance(raw_source, int):
            if raw_source < 0:
                raise ValueError(f"Camera index must be non-negative, got {raw_source}.")
            return raw_source, False

        if isinstance(raw_source, Path):
            raw_source = str(raw_source)

        if not isinstance(raw_source, str):
            raise TypeError(
                f"Unsupported video source type: {type(raw_source).__name__}."
            )

        cleaned = raw_source.strip()
        if not cleaned:
            raise ValueError("Video source string cannot be empty.")

        # Support numeric strings such as "0" or "1" as webcam indices.
        if cleaned.isdigit():
            return int(cleaned), False

        parsed = urlparse(cleaned)
        if parsed.scheme in {"rtsp", "rtsps", "http", "https", "rtp", "rtmp"}:
            return cleaned, False

        # Windows drive letters (e.g., C:\...) have length-1 scheme; treat as local file.
        return cleaned, True

    @property
    def is_running(self) -> bool:
        """Return True when the background capture thread is active."""
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop_event.is_set()
        )

    def start(self) -> "VideoStream":
        """Alias for ``open()`` to share a unified interface with ``WindowStream``."""
        return self.open()

    def open(self) -> "VideoStream":
        """Open the video source, grab the initial frame, and start capture thread.

        Returns:
            The opened ``VideoStream`` instance.

        Raises:
            FileNotFoundError: If ``source`` is a local video path that does not exist.
            VideoStreamError: If OpenCV fails to open or read from the source.
        """
        if self.is_running:
            return self

        if self._is_file:
            file_path = Path(str(self.source))
            if not file_path.is_file():
                raise FileNotFoundError(f"Video file not found: {file_path}")

        if isinstance(self.source, int):
            capture = _open_camera_capture(self.source)
        else:
            capture = cv2.VideoCapture(self.source)

        if not capture.isOpened():
            capture.release()
            if self._is_iriun:
                raise VideoStreamError(_IRIUN_HELP_MESSAGE)
            raise VideoStreamError(
                f"Unable to open video source: {self.source!r}. "
                "Verify camera connection, RTSP URL, or file path."
            )

        # Minimize internal buffer for live streams to reduce latency.
        if not self._is_file:
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self.width > 0:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height > 0:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps > 0 and not self._is_file:
            capture.set(cv2.CAP_PROP_FPS, self.fps)

        actual_w = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        logger.info(
            "Opened video source %r (resolution=%dx%d).",
            self.source,
            actual_w,
            actual_h,
        )

        detected_fps = capture.get(cv2.CAP_PROP_FPS)
        if detected_fps and detected_fps > 0:
            self._stream_fps = float(detected_fps)

        ret, frame = self._read_initial_frame(capture)
        if not ret or frame is None:
            capture.release()
            if self._is_iriun:
                raise VideoStreamError(_IRIUN_HELP_MESSAGE)
            raise VideoStreamError(
                f"Opened video source {self.source!r}, but failed to read initial frame."
            )

        with self._lock:
            self._capture = capture
            self._ret = True
            self._frame = frame
            self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"VideoStream-{self.source}",
            daemon=True,
        )
        self._thread.start()
        return self

    @staticmethod
    def _read_initial_frame(
        capture: cv2.VideoCapture,
        retries: int = 10,
        delay_sec: float = 0.1,
    ) -> Tuple[bool, Optional[np.ndarray]]:
        """Attempt initial frame acquisition with brief retries for camera warm-up."""
        for attempt in range(retries):
            ret, frame = capture.read()
            if ret and frame is not None:
                return True, frame
            if attempt < retries - 1:
                time.sleep(delay_sec)
        return False, None

    def _capture_loop(self) -> None:
        """Continuously grab frames in a background thread."""
        frame_interval = (1.0 / self._stream_fps) if self._is_file else 0.0

        while not self._stop_event.is_set():
            loop_start = time.perf_counter()

            capture = self._capture
            if capture is None or not capture.isOpened():
                with self._lock:
                    self._ret = False
                break

            ret, frame = capture.read()
            if not ret or frame is None:
                with self._lock:
                    self._ret = False
                if self._is_file:
                    logger.info("Reached end of video file: %s", self.source)
                else:
                    logger.warning("Failed to read frame from source: %s", self.source)
                self._stop_event.set()
                break

            with self._lock:
                self._ret = True
                self._frame = frame

            if frame_interval > 0.0:
                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0.0:
                    time.sleep(sleep_time)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return the latest captured frame without blocking on I/O.

        Returns:
            Tuple ``(success, frame)`` where ``frame`` is a copy of the latest
            ``numpy.ndarray`` frame, or ``(False, None)`` if unavailable.
        """
        with self._lock:
            if not self._ret or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self) -> None:
        """Alias for ``release()`` to share a unified interface with ``WindowStream``."""
        self.release()

    def release(self) -> None:
        """Stop the capture thread and release OpenCV VideoCapture resources."""
        self._stop_event.set()

        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None

        with self._lock:
            if self._capture is not None:
                self._capture.release()
                self._capture = None
            self._ret = False
            self._frame = None

    def __enter__(self) -> "VideoStream":
        return self.open()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.release()

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    stream = VideoStream(source=0, width=1280, height=720, fps=30)
    window_name = "Vision Sense Core - VideoStream Test"

    try:
        with stream:
            prev_time = time.perf_counter()
            fps_smoothed = 0.0

            while True:
                ok, frame = stream.read()
                if not ok or frame is None:
                    print("Stream ended or frame unavailable.")
                    break

                now = time.perf_counter()
                dt = now - prev_time
                prev_time = now
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps_smoothed = (
                        instant_fps
                        if fps_smoothed == 0.0
                        else (0.9 * fps_smoothed + 0.1 * instant_fps)
                    )

                cv2.putText(
                    frame,
                    f"FPS: {fps_smoothed:.1f}",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow(window_name, frame)

                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
    except (VideoStreamError, FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
    finally:
        stream.release()
        cv2.destroyAllWindows()
