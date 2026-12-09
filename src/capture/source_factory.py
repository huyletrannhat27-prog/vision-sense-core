"""Factory for creating VideoStream or WindowStream instances by source type."""

from collections.abc import Mapping
from typing import Any, Union

from src.capture.video_stream import VideoStream
from src.capture.window_stream import WindowStream

StreamType = Union[VideoStream, WindowStream]

_VIDEO_SOURCE_TYPES = {"camera", "iriun", "rtsp", "video"}
_WINDOW_SOURCE_TYPES = {"app_window"}


def create_stream(
    source_type: str,
    source_value: Any = None,
    **kwargs: Any,
) -> StreamType:
    """Create a capture stream matching ``source_type`` and ``source_value``.

    Args:
        source_type: One of ``"camera"``, ``"iriun"``, ``"rtsp"``, ``"video"``,
            or ``"app_window"``.
        source_value: Source identifier (camera ID, ``"iriun"``, RTSP URL,
            video file path, window title, or config mapping).
        **kwargs: Optional stream parameters such as ``width``, ``height``, ``fps``.

    Returns:
        An initialized ``VideoStream`` or ``WindowStream`` instance.

    Raises:
        ValueError: If ``source_type`` is not supported.
    """
    normalized_type = str(source_type or "").strip().lower()

    if normalized_type in _VIDEO_SOURCE_TYPES:
        if normalized_type == "iriun" and not isinstance(source_value, Mapping):
            source_value = "iriun"

        if isinstance(source_value, Mapping):
            merged = dict(source_value)
            if normalized_type == "iriun":
                merged["source"] = "iriun"
            merged.update(kwargs)
            return VideoStream(merged)

        return VideoStream(source=source_value, **kwargs)

    if normalized_type in _WINDOW_SOURCE_TYPES:
        if isinstance(source_value, Mapping):
            merged = dict(source_value)
            merged.update(kwargs)
            return WindowStream(merged)
        return WindowStream(window_title=source_value, **kwargs)

    supported = sorted(_VIDEO_SOURCE_TYPES | _WINDOW_SOURCE_TYPES)
    raise ValueError(
        f"Unsupported source_type: {source_type!r}. Supported types: {supported}"
    )
