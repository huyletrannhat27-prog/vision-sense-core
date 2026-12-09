"""Frame annotation and visualization utilities."""

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

# Distinct, high-contrast BGR palette cycled by track_id
_TRACK_PALETTE: Tuple[Tuple[int, int, int], ...] = (
    (0, 220, 120),   # Emerald
    (255, 190, 0),   # Sky Cyan
    (0, 165, 255),   # Orange
    (255, 105, 180), # Hot Pink
    (50, 220, 255),  # Gold
    (235, 120, 60),  # Cobalt Blue
    (180, 105, 255), # Coral Rose
    (120, 255, 60),  # Lime
    (255, 230, 80),  # Aqua
    (90, 90, 255),   # Vermilion
    (255, 130, 200), # Orchid
    (60, 200, 180),  # Teal
)


class Visualizer:
    """Draws bounding boxes, track IDs, dimension badges, rulers, and FPS overlays."""

    def __init__(
        self,
        box_color: Tuple[int, int, int] = (0, 220, 120),
        ruler_color: Tuple[int, int, int] = (0, 215, 255),
        text_color: Tuple[int, int, int] = (15, 15, 15),
        fps_color: Tuple[int, int, int] = (0, 255, 0),
        line_thickness: int = 2,
        font_scale: float = 0.55,
    ) -> None:
        self.box_color = box_color
        self.ruler_color = ruler_color
        self.text_color = text_color
        self.fps_color = fps_color
        self.line_thickness = line_thickness
        self.font_scale = font_scale
        self._font = cv2.FONT_HERSHEY_SIMPLEX

    def _color_for_detection(self, det: Dict[str, Any]) -> Tuple[int, int, int]:
        """Return a distinct BGR color for tracked objects, or default box_color."""
        track_id = det.get("track_id")
        if track_id is None:
            return self.box_color
        idx = abs(int(track_id) - 1) % len(_TRACK_PALETTE)
        return _TRACK_PALETTE[idx]

    def _contrast_text_color(self, bg_bgr: Tuple[int, int, int]) -> Tuple[int, int, int]:
        """Pick dark or light text color based on background badge luminance."""
        b, g, r = bg_bgr
        luminance = 0.299 * r + 0.587 * g + 0.114 * b
        return (15, 15, 15) if luminance >= 140 else (255, 255, 255)

    @staticmethod
    def _format_caption(det: Dict[str, Any]) -> str:
        """Build detection caption with optional track_id and dimensions."""
        raw_label = str(det.get("label", "object"))
        display_label = raw_label.capitalize()
        confidence = float(det.get("confidence", 0.0))

        track_id = det.get("track_id")
        id_prefix = f"ID #{int(track_id)} | " if track_id is not None else ""

        dims = det.get("dimensions")
        if isinstance(dims, dict) and {"height_cm", "width_cm", "distance_m"} <= dims.keys():
            height_cm = float(dims["height_cm"])
            width_cm = float(dims["width_cm"])
            distance_m = float(dims["distance_m"])
            return (
                f"{id_prefix}{display_label} ({confidence:.2f}) | "
                f"H: {height_cm:.0f} cm | W: {width_cm:.0f} cm | Dist: {distance_m:.1f} m"
            )

        if id_prefix:
            return f"{id_prefix}{display_label} ({confidence:.2f})"
        return f"{display_label}: {confidence:.2f}"

    def _draw_ruler_bars(
        self,
        frame: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
    ) -> None:
        """Draw compact height/width measurement ruler bars beside the bounding box."""
        frame_h, frame_w = frame.shape[:2]
        box_h = y2 - y1
        box_w = x2 - x1

        if box_h >= 24:
            offset = 10
            tick_half = 5
            if x2 + offset + tick_half < frame_w:
                ruler_x = x2 + offset
            elif x1 - offset - tick_half >= 0:
                ruler_x = x1 - offset
            else:
                ruler_x = max(tick_half, x2 - 8)

            cv2.line(frame, (ruler_x, y1), (ruler_x, y2), self.ruler_color, 2, cv2.LINE_AA)
            cap_left = max(0, ruler_x - tick_half)
            cap_right = min(frame_w - 1, ruler_x + tick_half)
            cv2.line(frame, (cap_left, y1), (cap_right, y1), self.ruler_color, 2, cv2.LINE_AA)
            cv2.line(frame, (cap_left, y2), (cap_right, y2), self.ruler_color, 2, cv2.LINE_AA)

            for ratio in (0.25, 0.5, 0.75):
                tick_y = int(round(y1 + box_h * ratio))
                tick_span = 4 if ratio == 0.5 else 2
                cv2.line(
                    frame,
                    (max(0, ruler_x - tick_span), tick_y),
                    (min(frame_w - 1, ruler_x + tick_span), tick_y),
                    self.ruler_color,
                    1,
                    cv2.LINE_AA,
                )

        if box_w >= 24 and y2 + 12 < frame_h:
            ruler_y = y2 + 8
            cv2.line(frame, (x1, ruler_y), (x2, ruler_y), self.ruler_color, 1, cv2.LINE_AA)
            cv2.line(
                frame,
                (x1, max(0, ruler_y - 4)),
                (x1, min(frame_h - 1, ruler_y + 4)),
                self.ruler_color,
                2,
                cv2.LINE_AA,
            )
            cv2.line(
                frame,
                (x2, max(0, ruler_y - 4)),
                (x2, min(frame_h - 1, ruler_y + 4)),
                self.ruler_color,
                2,
                cv2.LINE_AA,
            )

    def draw(
        self,
        frame: np.ndarray,
        detections: List[Dict[str, Any]],
        fps: Optional[float] = None,
    ) -> np.ndarray:
        """Render bounding boxes, track IDs, labels, rulers, and FPS onto a frame copy."""
        if frame is None:
            raise ValueError("Cannot visualize a None frame.")

        output = frame.copy()
        frame_h, frame_w = output.shape[:2]

        for det in detections:
            bbox = det.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = (int(v) for v in bbox)
            x1 = max(0, min(frame_w - 1, x1))
            y1 = max(0, min(frame_h - 1, y1))
            x2 = max(0, min(frame_w - 1, x2))
            y2 = max(0, min(frame_h - 1, y2))

            box_color = self._color_for_detection(det)
            label_text_color = self._contrast_text_color(box_color)
            caption = self._format_caption(det)

            cv2.rectangle(
                output,
                (x1, y1),
                (x2, y2),
                box_color,
                self.line_thickness,
                lineType=cv2.LINE_AA,
            )

            if isinstance(det.get("dimensions"), dict):
                self._draw_ruler_bars(output, x1, y1, x2, y2)

            (text_w, text_h), baseline = cv2.getTextSize(
                caption, self._font, self.font_scale, 1
            )
            pad_x = 6
            pad_y = 4
            badge_h = text_h + baseline + pad_y * 2
            badge_w = text_w + pad_x * 2

            badge_top = y1 - badge_h
            if badge_top < 0:
                badge_top = y1
            badge_bottom = min(frame_h - 1, badge_top + badge_h)

            badge_left = max(0, min(x1, frame_w - badge_w))
            badge_right = min(frame_w - 1, badge_left + badge_w)

            cv2.rectangle(
                output,
                (badge_left, badge_top),
                (badge_right, badge_bottom),
                box_color,
                cv2.FILLED,
            )
            cv2.putText(
                output,
                caption,
                (badge_left + pad_x, badge_bottom - baseline - pad_y),
                self._font,
                self.font_scale,
                label_text_color,
                1,
                cv2.LINE_AA,
            )

        if fps is not None:
            self._draw_fps(output, fps)

        return output

    def _draw_fps(self, frame: np.ndarray, fps: float) -> None:
        """Draw a clean FPS badge in the top-left corner of the frame."""
        fps_text = f"FPS: {fps:.1f}"
        font_scale = 0.75
        thickness = 2
        (text_w, text_h), baseline = cv2.getTextSize(
            fps_text, self._font, font_scale, thickness
        )

        x, y = 12, 12
        pad_x, pad_y = 10, 8
        cv2.rectangle(
            frame,
            (x, y),
            (x + text_w + pad_x * 2, y + text_h + baseline + pad_y * 2),
            (20, 20, 20),
            cv2.FILLED,
        )
        cv2.putText(
            frame,
            fps_text,
            (x + pad_x, y + text_h + pad_y),
            self._font,
            font_scale,
            self.fps_color,
            thickness,
            cv2.LINE_AA,
        )
