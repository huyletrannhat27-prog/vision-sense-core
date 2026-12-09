"""Video capture and screen/window stream handling modules."""

from src.capture.source_factory import create_stream
from src.capture.video_stream import VideoStream, VideoStreamError, find_iriun_camera
from src.capture.window_stream import WindowStream, list_open_windows

__all__ = [
    "VideoStream",
    "VideoStreamError",
    "WindowStream",
    "create_stream",
    "find_iriun_camera",
    "list_open_windows",
]
