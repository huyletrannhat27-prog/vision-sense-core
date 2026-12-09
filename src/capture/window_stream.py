"""Real-time application window capture stream using pygetwindow and mss."""

from collections.abc import Mapping
import logging
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import mss
from mss.exception import ScreenShotError
import numpy as np
import pygetwindow as gw

from src.capture.video_stream import VideoStreamError

logger = logging.getLogger(__name__)

_IGNORED_SYSTEM_TITLES = {
    "Program Manager",
    "Windows Input Experience",
    "Microsoft Text Input Application",
}


def _is_valid_window(win: Any) -> bool:
    """Return True if a pygetwindow object represents a visible, non-empty window."""
    title = str(getattr(win, "title", "") or "").strip()
    if not title or title in _IGNORED_SYSTEM_TITLES:
        return False

    width = int(getattr(win, "width", 0) or 0)
    height = int(getattr(win, "height", 0) or 0)
    if width <= 0 or height <= 0:
        return False

    if getattr(win, "isMinimized", False):
        return False

    if hasattr(win, "visible") and not getattr(win, "visible"):
        return False

    return True


def list_open_windows() -> List[str]:
    """List titles of all visible, non-empty application windows on screen."""
    titles: List[str] = []
    seen = set()

    for win in gw.getAllWindows():
        if not _is_valid_window(win):
            continue
        title = str(win.title).strip()
        if title not in seen:
            seen.add(title)
            titles.append(title)

    return titles


class WindowStream:
    """Thread-safe, high-FPS screen capture stream for a target application window.

    Dynamically tracks window coordinates via ``pygetwindow`` so moving or
    resizing the target application updates the captured region automatically,
    and captures BGR frames at high speed (>30 FPS) using ``mss``.
    """

    def __init__(
        self,
        window_title: Union[str, Mapping[str, Any]],
        fps: int = 60,
        width: Optional[int] = None,
        height: Optional[int] = None,
        match_partial: bool = True,
    ) -> None:
        if isinstance(window_title, Mapping):
            raw_title = window_title.get("source", "")
            fps = int(window_title.get("fps", fps))
            width = window_title.get("width", width)
            height = window_title.get("height", height)
        else:
            raw_title = window_title

        cleaned_title = str(raw_title or "").strip()
        if not cleaned_title:
            raise ValueError("Target window title cannot be empty.")

        self.window_title: str = cleaned_title
        self.source: str = cleaned_title
        self.fps: int = int(fps) if int(fps) > 0 else 60
        self.width: Optional[int] = int(width) if width else None
        self.height: Optional[int] = int(height) if height else None
        self.match_partial: bool = bool(match_partial)

        self._window: Optional[Any] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._first_frame_event = threading.Event()

        self._ret: bool = False
        self._frame: Optional[np.ndarray] = None
        self._startup_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        """Return True when the background capture thread is active."""
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop_event.is_set()
        )

    def _find_target_window(self) -> Optional[Any]:
        """Locate the target window (exact match first, then substring match)."""
        all_windows = gw.getAllWindows()
        target_lower = self.window_title.lower()

        # 1. Exact title match (case-insensitive)
        for win in all_windows:
            title = str(getattr(win, "title", "") or "").strip()
            if title.lower() == target_lower and _is_valid_window(win):
                return win

        # 2. Partial substring match
        if self.match_partial:
            for win in all_windows:
                title = str(getattr(win, "title", "") or "").strip()
                if target_lower in title.lower() and _is_valid_window(win):
                    return win

        return None

    @staticmethod
    def _clamp_region_to_virtual_screen(
        win: Any,
        virtual_monitor: Dict[str, int],
    ) -> Optional[Dict[str, int]]:
        """Compute an mss capture region clamped within the virtual desktop bounds."""
        v_left = int(virtual_monitor["left"])
        v_top = int(virtual_monitor["top"])
        v_right = v_left + int(virtual_monitor["width"])
        v_bottom = v_top + int(virtual_monitor["height"])

        w_left = int(getattr(win, "left", 0))
        w_top = int(getattr(win, "top", 0))
        w_right = w_left + int(getattr(win, "width", 0))
        w_bottom = w_top + int(getattr(win, "height", 0))

        left = max(v_left, w_left)
        top = max(v_top, w_top)
        right = min(v_right, w_right)
        bottom = min(v_bottom, w_bottom)

        width = right - left
        height = bottom - top
        if width <= 0 or height <= 0:
            return None

        return {"left": left, "top": top, "width": width, "height": height}

    def _resolve_live_window(self) -> Optional[Any]:
        """Refresh current tracked window coordinates or re-locate by title."""
        win = self._window
        if win is not None:
            try:
                title = str(getattr(win, "title", "") or "").strip()
                is_minimized = bool(getattr(win, "isMinimized", False))
                width = int(getattr(win, "width", 0) or 0)
                height = int(getattr(win, "height", 0) or 0)
                if title and (is_minimized or (width > 0 and height > 0)):
                    return win
            except Exception:
                pass
            self._window = None

        found = self._find_target_window()
        self._window = found
        return found

    def start(self) -> "WindowStream":
        """Find the target application window and start high-speed capture thread."""
        if self.is_running:
            return self

        target = self._find_target_window()
        if target is None:
            open_titles = list_open_windows()
            preview = ", ".join(open_titles[:10])
            raise VideoStreamError(
                f"Không tìm thấy cửa sổ ứng dụng khớp với {self.window_title!r}. "
                f"Các cửa sổ đang mở: [{preview}]"
            )

        self._window = target
        self._startup_error = None
        self._stop_event.clear()
        self._first_frame_event.clear()

        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"WindowStream-{self.window_title}",
            daemon=True,
        )
        self._thread.start()

        if not self._first_frame_event.wait(timeout=3.0):
            self.stop()
            raise VideoStreamError(
                f"Timed out waiting for initial frame from window {self.window_title!r}."
            )

        if self._startup_error is not None:
            err = self._startup_error
            self.stop()
            raise VideoStreamError(err)

        logger.info("WindowStream started for window %r.", target.title)
        return self

    def open(self) -> "WindowStream":
        """Alias for ``start()`` to match ``VideoStream`` interface."""
        return self.start()

    def _capture_loop(self) -> None:
        """Continuously grab frames from the moving window region via mss."""
        frame_interval = 1.0 / float(self.fps)

        # mss instances must be created inside the thread that calls grab()
        with mss.mss() as sct:
            virtual_monitor = sct.monitors[0]

            while not self._stop_event.is_set():
                loop_start = time.perf_counter()

                win = self._resolve_live_window()
                if win is None:
                    if not self._first_frame_event.is_set():
                        self._startup_error = (
                            f"Target window {self.window_title!r} is no longer available."
                        )
                        self._first_frame_event.set()
                    with self._lock:
                        self._ret = False
                    logger.info("Target window %r closed; stopping WindowStream.", self.window_title)
                    self._stop_event.set()
                    break

                if getattr(win, "isMinimized", False):
                    time.sleep(0.05)
                    continue

                region = self._clamp_region_to_virtual_screen(win, virtual_monitor)
                if region is None:
                    time.sleep(0.02)
                    continue

                try:
                    screenshot = sct.grab(region)
                    bgra = np.asarray(screenshot)
                    frame = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR)
                    if self.width and self.height and (
                        frame.shape[1] != self.width or frame.shape[0] != self.height
                    ):
                        frame = cv2.resize(
                            frame,
                            (self.width, self.height),
                            interpolation=cv2.INTER_LINEAR,
                        )
                except ScreenShotError as exc:
                    if not self._first_frame_event.is_set():
                        self._startup_error = (
                            f"Failed to capture window {self.window_title!r}: {exc}"
                        )
                        self._first_frame_event.set()
                        break
                    logger.warning("Transient screenshot error for %r: %s", self.window_title, exc)
                    time.sleep(0.02)
                    continue

                with self._lock:
                    self._ret = True
                    self._frame = frame

                if not self._first_frame_event.is_set():
                    self._first_frame_event.set()

                elapsed = time.perf_counter() - loop_start
                sleep_time = frame_interval - elapsed
                if sleep_time > 0.0:
                    time.sleep(sleep_time)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Return the latest captured BGR frame from the application window."""
        with self._lock:
            if not self._ret or self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self) -> None:
        """Stop the background capture thread and release frame buffers."""
        self._stop_event.set()
        self._first_frame_event.set()

        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        self._thread = None

        with self._lock:
            self._ret = False
            self._frame = None
        self._window = None

    def release(self) -> None:
        """Alias for ``stop()`` to match ``VideoStream`` interface."""
        self.stop()

    def __enter__(self) -> "WindowStream":
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.stop()

    def __del__(self) -> None:
        try:
            self.stop()
        except Exception:
            pass
