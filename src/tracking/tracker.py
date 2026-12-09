"""Lightweight multi-object tracker with Kalman prediction and EMA size smoothing."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _bbox_to_z(bbox: List[int]) -> np.ndarray:
    """Convert [x1, y1, x2, y2] to center-scale measurement [cx, cy, w, h]."""
    x1, y1, x2, y2 = bbox
    w = max(1.0, float(x2 - x1))
    h = max(1.0, float(y2 - y1))
    cx = float(x1) + w / 2.0
    cy = float(y1) + h / 2.0
    return np.array([cx, cy, w, h], dtype=np.float64)


def _z_to_bbox(state: np.ndarray) -> List[int]:
    """Convert state vector [cx, cy, w, h, ...] back to integer [x1, y1, x2, y2]."""
    cx, cy, w, h = float(state[0]), float(state[1]), max(1.0, float(state[2])), max(1.0, float(state[3]))
    x1 = int(round(cx - w / 2.0))
    y1 = int(round(cy - h / 2.0))
    x2 = int(round(cx + w / 2.0))
    y2 = int(round(cy + h / 2.0))
    return [x1, y1, x2, y2]


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape (len(boxes_a), len(boxes_b))."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

    a = boxes_a[:, None, :]  # (N, 1, 4)
    b = boxes_b[None, :, :]  # (1, M, 4)

    inter_x1 = np.maximum(a[..., 0], b[..., 0])
    inter_y1 = np.maximum(a[..., 1], b[..., 1])
    inter_x2 = np.minimum(a[..., 2], b[..., 2])
    inter_y2 = np.minimum(a[..., 3], b[..., 3])

    inter_w = np.maximum(0.0, inter_x2 - inter_x1)
    inter_h = np.maximum(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = np.maximum(0.0, a[..., 2] - a[..., 0]) * np.maximum(0.0, a[..., 3] - a[..., 1])
    area_b = np.maximum(0.0, b[..., 2] - b[..., 0]) * np.maximum(0.0, b[..., 3] - b[..., 1])
    union = area_a + area_b - inter_area

    return np.where(union > 0.0, inter_area / union, 0.0)


def _greedy_iou_match(
    iou_matrix: np.ndarray,
    iou_threshold: float,
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    """Match rows (tracks) to columns (detections) by descending IoU."""
    num_tracks, num_dets = iou_matrix.shape
    if num_tracks == 0 or num_dets == 0:
        return [], list(range(num_tracks)), list(range(num_dets))

    matches: List[Tuple[int, int]] = []
    matched_tracks = set()
    matched_dets = set()

    # Sort all candidate pairs above threshold by descending IoU.
    t_indices, d_indices = np.where(iou_matrix >= iou_threshold)
    if len(t_indices) > 0:
        scores = iou_matrix[t_indices, d_indices]
        order = np.argsort(-scores)
        for idx in order:
            t_idx = int(t_indices[idx])
            d_idx = int(d_indices[idx])
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            matches.append((t_idx, d_idx))
            matched_tracks.add(t_idx)
            matched_dets.add(d_idx)

    unmatched_tracks = [i for i in range(num_tracks) if i not in matched_tracks]
    unmatched_dets = [j for j in range(num_dets) if j not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


@dataclass
class _KalmanTrack:
    """Single tracked object with constant-velocity Kalman filter and EMA dimensions."""

    track_id: int
    class_id: int
    label: str
    initial_bbox: List[int]
    ema_alpha: float = 0.25
    time_since_update: int = 0
    hits: int = 1
    age: int = 1
    _ema_dims: Optional[Dict[str, float]] = field(default=None, init=False)

    def __post_init__(self) -> None:
        # State: [cx, cy, w, h, vx, vy, vw, vh]
        self._x = np.zeros(8, dtype=np.float64)
        self._x[:4] = _bbox_to_z(self.initial_bbox)

        self._F = np.eye(8, dtype=np.float64)
        for i in range(4):
            self._F[i, i + 4] = 1.0

        self._H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            self._H[i, i] = 1.0

        self._P = np.diag([10.0, 10.0, 10.0, 10.0, 100.0, 100.0, 100.0, 100.0])
        self._Q = np.diag([1.0, 1.0, 1.0, 1.0, 0.2, 0.2, 0.2, 0.2])
        self._R = np.diag([4.0, 4.0, 6.0, 6.0])
        self._I = np.eye(8, dtype=np.float64)

    def predict(self) -> List[int]:
        """Advance Kalman state by one frame and return predicted bbox."""
        self._x = self._F @ self._x
        self._x[2] = max(1.0, self._x[2])
        self._x[3] = max(1.0, self._x[3])
        self._P = self._F @ self._P @ self._F.T + self._Q
        self.age += 1
        self.time_since_update += 1
        return _z_to_bbox(self._x)

    def update(self, bbox: List[int], class_id: int, label: str) -> None:
        """Update Kalman state with a matched detection bounding box."""
        z = _bbox_to_z(bbox)
        y = z - (self._H @ self._x)
        S = self._H @ self._P @ self._H.T + self._R
        K = self._P @ self._H.T @ np.linalg.inv(S)

        self._x = self._x + (K @ y)
        self._x[2] = max(1.0, self._x[2])
        self._x[3] = max(1.0, self._x[3])
        self._P = (self._I - K @ self._H) @ self._P

        self.class_id = class_id
        self.label = label
        self.time_since_update = 0
        self.hits += 1

    def smooth_dimensions(
        self, raw_dimensions: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, float]]:
        """Apply Exponential Moving Average (EMA) smoothing to dimensions."""
        if not isinstance(raw_dimensions, dict):
            return None

        keys = ("height_cm", "width_cm", "distance_m")
        if not all(k in raw_dimensions for k in keys):
            return None

        current = {k: float(raw_dimensions[k]) for k in keys}
        if any(v <= 0.0 for v in current.values()):
            if self._ema_dims is None:
                return {
                    "height_cm": round(current["height_cm"], 1),
                    "width_cm": round(current["width_cm"], 1),
                    "distance_m": round(current["distance_m"], 2),
                }
            return {
                "height_cm": round(self._ema_dims["height_cm"], 1),
                "width_cm": round(self._ema_dims["width_cm"], 1),
                "distance_m": round(self._ema_dims["distance_m"], 2),
            }

        if self._ema_dims is None:
            self._ema_dims = dict(current)
        else:
            alpha = self.ema_alpha
            for k in keys:
                self._ema_dims[k] = alpha * current[k] + (1.0 - alpha) * self._ema_dims[k]

        return {
            "height_cm": round(self._ema_dims["height_cm"], 1),
            "width_cm": round(self._ema_dims["width_cm"], 1),
            "distance_m": round(self._ema_dims["distance_m"], 2),
        }

    @property
    def predicted_bbox(self) -> List[int]:
        return _z_to_bbox(self._x)


class ObjectTracker:
    """Detector-agnostic multi-object tracker with ByteTrack-style association and EMA.

    Assigns persistent ``track_id`` integers to detections from any
    ``BaseDetector`` and smooths ``dimensions`` fields across frames using an
    Exponential Moving Average (EMA) filter per ``track_id``.
    """

    def __init__(
        self,
        iou_threshold: float = 0.3,
        max_age: int = 30,
        high_conf_threshold: float = 0.5,
        ema_alpha: float = 0.25,
        class_consistent: bool = True,
    ) -> None:
        if not 0.0 < ema_alpha <= 1.0:
            raise ValueError(f"ema_alpha must be in (0, 1], got {ema_alpha}.")
        if max_age < 1:
            raise ValueError(f"max_age must be >= 1, got {max_age}.")

        self.iou_threshold = float(iou_threshold)
        self.max_age = int(max_age)
        self.high_conf_threshold = float(high_conf_threshold)
        self.ema_alpha = float(ema_alpha)
        self.class_consistent = bool(class_consistent)

        self._tracks: List[_KalmanTrack] = []
        self._next_id: int = 1

    def reset(self) -> None:
        """Clear all active tracks and reset track ID counter."""
        self._tracks.clear()
        self._next_id = 1

    def _associate(
        self,
        track_indices: List[int],
        det_indices: List[int],
        detections: List[Dict[str, Any]],
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """Compute IoU matrix (respecting class consistency if enabled) and match."""
        if not track_indices or not det_indices:
            return [], list(track_indices), list(det_indices)

        track_boxes = np.array(
            [self._tracks[i].predicted_bbox for i in track_indices], dtype=np.float64
        )
        det_boxes = np.array(
            [detections[j]["bbox"] for j in det_indices], dtype=np.float64
        )
        iou_matrix = _compute_iou_matrix(track_boxes, det_boxes)

        if self.class_consistent:
            for row_idx, t_idx in enumerate(track_indices):
                t_cls = self._tracks[t_idx].class_id
                for col_idx, d_idx in enumerate(det_indices):
                    if int(detections[d_idx].get("class_id", -1)) != t_cls:
                        iou_matrix[row_idx, col_idx] = 0.0

        matches, rem_t_pos, rem_d_pos = _greedy_iou_match(
            iou_matrix, self.iou_threshold
        )
        resolved_matches = [
            (track_indices[r], det_indices[c]) for r, c in matches
        ]
        unmatched_tracks = [track_indices[r] for r in rem_t_pos]
        unmatched_dets = [det_indices[c] for c in rem_d_pos]
        return resolved_matches, unmatched_tracks, unmatched_dets

    def update(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Track detections across frames, assigning ``track_id`` and EMA dimensions.

        Args:
            detections: Standardized detection dicts (optionally enriched with
                ``dimensions`` from ``SizeEstimator``).

        Returns:
            List of detection dictionaries with ``"track_id": int`` and
            EMA-smoothed ``"dimensions"`` (when present).
        """
        # 1. Predict next state for all active tracks
        for track in self._tracks:
            track.predict()

        valid_det_indices = [
            idx
            for idx, det in enumerate(detections)
            if isinstance(det.get("bbox"), (list, tuple)) and len(det["bbox"]) == 4
        ]

        if not valid_det_indices:
            self._tracks = [
                t for t in self._tracks if t.time_since_update <= self.max_age
            ]
            return [dict(det) for det in detections]

        # 2. ByteTrack-style two-stage association: high-confidence first, then low-conf
        high_det_indices = [
            idx
            for idx in valid_det_indices
            if float(detections[idx].get("confidence", 1.0)) >= self.high_conf_threshold
        ]
        low_det_indices = [
            idx
            for idx in valid_det_indices
            if float(detections[idx].get("confidence", 1.0)) < self.high_conf_threshold
        ]

        all_track_indices = list(range(len(self._tracks)))
        matches_high, unmatched_tracks, unmatched_high_dets = self._associate(
            all_track_indices, high_det_indices, detections
        )
        matches_low, _, _ = self._associate(
            unmatched_tracks, low_det_indices, detections
        )

        det_to_track: Dict[int, _KalmanTrack] = {}

        for t_idx, d_idx in matches_high + matches_low:
            det = detections[d_idx]
            track = self._tracks[t_idx]
            track.update(
                bbox=[int(v) for v in det["bbox"]],
                class_id=int(det.get("class_id", track.class_id)),
                label=str(det.get("label", track.label)),
            )
            det_to_track[d_idx] = track

        # 3. Spawn new tracks for unmatched high-confidence detections
        for d_idx in unmatched_high_dets:
            det = detections[d_idx]
            new_track = _KalmanTrack(
                track_id=self._next_id,
                class_id=int(det.get("class_id", -1)),
                label=str(det.get("label", "object")),
                initial_bbox=[int(v) for v in det["bbox"]],
                ema_alpha=self.ema_alpha,
            )
            self._next_id += 1
            self._tracks.append(new_track)
            det_to_track[d_idx] = new_track

        # 4. Build enriched output list preserving input order
        tracked_outputs: List[Dict[str, Any]] = []
        for idx, det in enumerate(detections):
            item = dict(det)
            track = det_to_track.get(idx)
            if track is not None:
                item["track_id"] = track.track_id
                smoothed_dims = track.smooth_dimensions(det.get("dimensions"))
                if smoothed_dims is not None:
                    item["dimensions"] = smoothed_dims
            tracked_outputs.append(item)

        # 5. Prune expired tracks
        self._tracks = [
            t for t in self._tracks if t.time_since_update <= self.max_age
        ]

        return tracked_outputs
