"""Streamlit real-time web interface for vision-sense-core.

Usage:
    streamlit run web_app.py
"""

import copy
import csv
from datetime import datetime
import io
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import streamlit as st
import yaml

from src.analytics.size_estimator import SizeEstimator
from src.capture.source_factory import create_stream
from src.capture.video_stream import VideoStreamError
from src.capture.window_stream import list_open_windows
from src.core.event_bus import EventBus
from src.core.pipeline import VisionPipeline
from src.detectors.base_detector import BaseDetector
from src.detectors.factory import DETECTOR_REGISTRY, create_detector
from src.tracking.tracker import ObjectTracker

BASE_DIR = Path(__file__).resolve().parent
CONFIGS_DIR = BASE_DIR / "configs"
CAMERA_CONFIG_PATH = CONFIGS_DIR / "camera.yaml"
MODELS_CONFIG_PATH = CONFIGS_DIR / "models.yaml"
CALIBRATION_CONFIG_PATH = CONFIGS_DIR / "calibration.yaml"

SOURCE_OPT_IRIUN = "Camera Điện thoại (Iriun Webcam)"
SOURCE_OPT_CAM_RTSP = "Webcam Máy tính / Camera IP (RTSP)"
SOURCE_OPT_APP_WINDOW = "Ứng dụng đang mở trên máy (App Window)"

MAX_DISPLAY_WIDTH = 960


def load_yaml_safe(path: Path) -> Dict[str, Any]:
    """Load YAML config safely, returning an empty dict if missing."""
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


@st.cache_resource(show_spinner="Đang tải mô hình AI...")
def get_cached_detector(
    model_name: str,
    weights: str,
    device: str,
    target_classes: Tuple[int, ...],
) -> BaseDetector:
    """Cache detector model weights across Streamlit reruns."""
    cfg = load_yaml_safe(MODELS_CONFIG_PATH)
    cfg["active_model"] = model_name
    cfg["target_classes"] = list(target_classes)
    model_block = cfg.setdefault(model_name, {})
    if isinstance(model_block, dict):
        model_block["weights"] = weights
        model_block["device"] = device
    return create_detector(cfg)


def init_session_state() -> None:
    """Initialize Streamlit session_state keys once."""
    defaults: Dict[str, Any] = {
        "is_running": False,
        "active_stream": None,
        "active_size_estimator": None,
        "open_windows": [],
        "source_status": "Chưa kết nối",
        "last_error": "",
        "last_fps": 0.0,
        "last_person_count": 0,
        "last_avg_height_cm": None,
        "latest_detections": [],
        "latest_rows": [],
        "report_history": {},
        "calibration_notice": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if not st.session_state["open_windows"]:
        try:
            st.session_state["open_windows"] = list_open_windows()
        except Exception:
            st.session_state["open_windows"] = []


def release_active_stream() -> None:
    """Stop and clear any active capture stream stored in session_state."""
    stream = st.session_state.get("active_stream")
    if stream is not None:
        try:
            stream.stop()
        except Exception:
            pass
        st.session_state["active_stream"] = None


def encode_frame_for_browser(
    frame_bgr: np.ndarray,
    max_width: int = MAX_DISPLAY_WIDTH,
    jpeg_quality: int = 82,
) -> Optional[bytes]:
    """Resize oversized frames and encode to JPEG bytes for fast Streamlit streaming."""
    if frame_bgr is None or frame_bgr.size == 0:
        return None

    h, w = frame_bgr.shape[:2]
    display_frame = frame_bgr
    if w > max_width:
        scale = max_width / float(w)
        new_h = max(1, int(round(h * scale)))
        display_frame = cv2.resize(
            frame_bgr, (max_width, new_h), interpolation=cv2.INTER_AREA
        )

    ok, encoded = cv2.imencode(
        ".jpg", display_frame, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
    )
    if not ok:
        return None
    return encoded.tobytes()


def format_detection_rows(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert pipeline detections into table rows for UI and CSV export."""
    rows: List[Dict[str, Any]] = []
    timestamp = datetime.now().strftime("%H:%M:%S")

    for idx, det in enumerate(detections, start=1):
        track_id = det.get("track_id")
        dims = det.get("dimensions") or {}
        has_dims = isinstance(dims, dict) and {"height_cm", "width_cm", "distance_m"} <= dims.keys()

        rows.append(
            {
                "Track ID": f"#{int(track_id)}" if track_id is not None else f"- ({idx})",
                "Đối tượng": str(det.get("label", "person")).capitalize(),
                "Độ tin cậy": round(float(det.get("confidence", 0.0)), 2),
                "Chiều cao (cm)": round(float(dims["height_cm"]), 1) if has_dims else None,
                "Bề ngang (cm)": round(float(dims["width_cm"]), 1) if has_dims else None,
                "Khoảng cách (m)": round(float(dims["distance_m"]), 2) if has_dims else None,
                "Cập nhật lúc": timestamp,
            }
        )
    return rows


def compute_avg_height(detections: List[Dict[str, Any]]) -> Optional[float]:
    """Compute average estimated height (cm) across detections with valid dimensions."""
    heights = [
        float(det["dimensions"]["height_cm"])
        for det in detections
        if isinstance(det.get("dimensions"), dict)
        and float(det["dimensions"].get("height_cm", 0.0)) > 0.0
    ]
    if not heights:
        return None
    return sum(heights) / len(heights)


def build_csv_bytes(rows: List[Dict[str, Any]]) -> bytes:
    """Serialize detection rows into UTF-8 BOM CSV bytes for Excel/reporting."""
    fieldnames = [
        "Track ID",
        "Đối tượng",
        "Độ tin cậy",
        "Chiều cao (cm)",
        "Bề ngang (cm)",
        "Khoảng cách (m)",
        "Cập nhật lúc",
    ]
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in fieldnames})
    return buffer.getvalue().encode("utf-8-sig")


def select_highest_confidence_person(
    detections: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Return the person detection with highest confidence, or None if absent."""
    person_dets = [
        det
        for det in detections
        if det.get("class_id") == 0 or str(det.get("label", "")).lower() == "person"
    ]
    candidates = person_dets if person_dets else detections
    if not candidates:
        return None
    return max(candidates, key=lambda det: float(det.get("confidence", 0.0)))


def handle_live_calibration(real_height_cm: float, distance_cm: float) -> None:
    """Calibrate focal_length_px from the highest-confidence person in current frame."""
    if not st.session_state["is_running"]:
        st.session_state["calibration_notice"] = (
            "warning",
            "Vui lòng bấm **Bắt đầu (Start)** để bật camera trước khi lấy mẫu hiệu chuẩn.",
        )
        return

    latest_detections: List[Dict[str, Any]] = st.session_state.get(
        "latest_detections", []
    )
    target = select_highest_confidence_person(latest_detections)
    if target is None:
        st.session_state["calibration_notice"] = (
            "warning",
            "Chưa phát hiện thấy người trong khung hình. Hãy đứng vào vùng quan sát và thử lại.",
        )
        return

    bbox = target.get("bbox")
    if not bbox or len(bbox) != 4:
        st.session_state["calibration_notice"] = (
            "warning",
            "Bounding box không hợp lệ để hiệu chuẩn. Vui lòng thử lại.",
        )
        return

    pixel_height = int(bbox[3]) - int(bbox[1])
    if pixel_height <= 0:
        st.session_state["calibration_notice"] = (
            "warning",
            "Chiều cao bounding box bằng 0, không thể tính tiêu cự.",
        )
        return

    focal_length_px = (pixel_height * float(distance_cm)) / float(real_height_cm)
    saved_focal = SizeEstimator.save_focal_length(
        focal_length_px, CALIBRATION_CONFIG_PATH
    )

    active_estimator = st.session_state.get("active_size_estimator")
    if isinstance(active_estimator, SizeEstimator):
        active_estimator.update_focal_length(saved_focal)

    st.session_state["calibration_notice"] = (
        "success",
        f"Hiệu chuẩn thành công! Focal Length mới: **{saved_focal:.2f} px** "
        f"(pixel_height={pixel_height} px, đã lưu vào `configs/calibration.yaml`).",
    )


def render_sidebar(
    camera_cfg: Dict[str, Any],
    models_cfg: Dict[str, Any],
) -> Dict[str, Any]:
    """Render sidebar controls and return selected stream + AI settings."""
    st.sidebar.title("⚙️ Điều khiển hệ thống")
    st.sidebar.markdown("---")

    # Step 1: Input Source Selection
    st.sidebar.subheader("Bước 1: Nguồn đầu vào (Source Type)")
    source_choice = st.sidebar.radio(
        "Chọn loại nguồn hình ảnh",
        options=[SOURCE_OPT_IRIUN, SOURCE_OPT_CAM_RTSP, SOURCE_OPT_APP_WINDOW],
        disabled=st.session_state["is_running"],
    )

    source_type = "iriun"
    source_value: Any = "iriun"
    source_label = "Iriun Webcam"

    if source_choice == SOURCE_OPT_IRIUN:
        source_type = "iriun"
        source_value = "iriun"
        source_label = "Iriun Webcam"
        st.sidebar.caption("Tự động dò tìm Camera ID của ứng dụng Iriun Webcam.")

    elif source_choice == SOURCE_OPT_CAM_RTSP:
        cam_mode = st.sidebar.radio(
            "Loại camera",
            options=["Webcam máy tính (ID)", "Camera IP (RTSP URL)"],
            horizontal=True,
            disabled=st.session_state["is_running"],
        )
        if cam_mode == "Webcam máy tính (ID)":
            source_type = "camera"
            cam_id = st.sidebar.selectbox(
                "Chọn Camera ID",
                options=[0, 1, 2, 3],
                index=0,
                disabled=st.session_state["is_running"],
            )
            source_value = int(cam_id)
            source_label = f"Webcam ID {cam_id}"
        else:
            source_type = "rtsp"
            rtsp_url = st.sidebar.text_input(
                "Nhập đường dẫn RTSP",
                value="rtsp://username:password@192.168.1.100:554/stream1",
                disabled=st.session_state["is_running"],
            )
            source_value = rtsp_url.strip()
            source_label = "Camera IP (RTSP)"

    else:
        source_type = "app_window"
        if st.sidebar.button(
            "🔄 Làm mới danh sách App",
            disabled=st.session_state["is_running"],
            use_container_width=True,
        ):
            try:
                st.session_state["open_windows"] = list_open_windows()
            except Exception as exc:
                st.sidebar.error(f"Không thể quét cửa sổ: {exc}")

        windows: List[str] = st.session_state["open_windows"]
        if windows:
            selected_window = st.sidebar.selectbox(
                "Chọn cửa sổ ứng dụng",
                options=windows,
                disabled=st.session_state["is_running"],
            )
            source_value = selected_window
            source_label = f"App: {selected_window[:28]}"
        else:
            source_value = ""
            source_label = "App Window (Trống)"
            st.sidebar.warning("Không tìm thấy cửa sổ ứng dụng nào đang mở.")

    st.sidebar.markdown("---")

    # Step 2: AI & Analytics Configuration
    st.sidebar.subheader("Bước 2: Cấu hình AI & Phân tích")
    available_models = list(DETECTOR_REGISTRY.keys())
    default_model = str(models_cfg.get("active_model", "yolo")).lower()
    default_idx = (
        available_models.index(default_model) if default_model in available_models else 0
    )

    selected_model = st.sidebar.selectbox(
        "Mô hình AI",
        options=available_models,
        index=default_idx,
        disabled=st.session_state["is_running"],
    )
    conf_threshold = st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.1,
        max_value=0.9,
        value=float(min(0.9, max(0.1, float(models_cfg.get("conf_threshold", 0.5))))),
        step=0.05,
    )
    enable_measurement = st.sidebar.toggle(
        "Đo kích thước thực tế (cm/m)",
        value=True,
        disabled=st.session_state["is_running"],
    )
    enable_tracking = st.sidebar.toggle(
        "Theo dõi đối tượng (Tracking ID)",
        value=bool(models_cfg.get("enable_tracking", True)),
        disabled=st.session_state["is_running"],
    )

    st.sidebar.markdown("---")

    # Start / Stop Buttons
    col_start, col_stop = st.sidebar.columns(2)
    start_clicked = col_start.button(
        "▶️ Bắt đầu (Start)",
        type="primary",
        disabled=st.session_state["is_running"],
        use_container_width=True,
    )
    stop_clicked = col_stop.button(
        "⏹️ Dừng (Stop)",
        disabled=not st.session_state["is_running"],
        use_container_width=True,
    )

    if stop_clicked:
        st.session_state["is_running"] = False
        st.session_state["source_status"] = "Đã dừng"
        release_active_stream()
        st.rerun()

    if start_clicked:
        if not source_value and source_value != 0:
            st.session_state["last_error"] = (
                "Vui lòng chọn hoặc nhập nguồn đầu vào hợp lệ trước khi bắt đầu."
            )
        else:
            st.session_state["last_error"] = ""
            st.session_state["calibration_notice"] = None
            st.session_state["report_history"] = {}
            st.session_state["latest_detections"] = []
            st.session_state["latest_rows"] = []
            st.session_state["is_running"] = True
            st.rerun()

    st.sidebar.markdown("---")

    # Calibration Expander
    calibration_cfg = load_yaml_safe(CALIBRATION_CONFIG_PATH)
    current_focal = float(calibration_cfg.get("focal_length_px", 800.0))

    with st.sidebar.expander("Hiệu chuẩn kích thước (Calibration)", expanded=False):
        st.caption(f"Tiêu cự hiện tại: **{current_focal:.2f} px**")
        cal_height_cm = st.number_input(
            "Chiều cao thực tế của người mẫu (cm)",
            min_value=30.0,
            max_value=260.0,
            value=170.0,
            step=1.0,
        )
        cal_distance_cm = st.number_input(
            "Khoảng cách đứng cách camera (cm)",
            min_value=30.0,
            max_value=2000.0,
            value=200.0,
            step=5.0,
        )
        if st.button("🎯 Lấy mẫu & Hiệu chuẩn ngay", use_container_width=True):
            handle_live_calibration(cal_height_cm, cal_distance_cm)

        notice = st.session_state.get("calibration_notice")
        if notice is not None:
            level, message = notice
            if level == "success":
                st.success(message)
            else:
                st.warning(message)

    return {
        "source_type": source_type,
        "source_value": source_value,
        "source_label": source_label,
        "model": selected_model,
        "conf_threshold": conf_threshold,
        "enable_measurement": enable_measurement,
        "enable_tracking": enable_tracking,
        "camera_cfg": camera_cfg,
        "models_cfg": models_cfg,
    }


def build_pipeline_for_session(settings: Dict[str, Any]) -> VisionPipeline:
    """Create stream, cached detector, and VisionPipeline for the active session."""
    models_cfg = copy.deepcopy(settings["models_cfg"])
    model_name = settings["model"]
    model_block = models_cfg.get(model_name, {}) or {}
    weights = str(model_block.get("weights", "yolov8n.pt" if model_name == "yolo" else "rtdetr-l.pt"))
    device = str(model_block.get("device", "cpu"))
    target_classes = tuple(int(c) for c in models_cfg.get("target_classes", [0]))

    detector = get_cached_detector(model_name, weights, device, target_classes)
    detector.conf_threshold = float(settings["conf_threshold"])

    stream_kwargs: Dict[str, Any] = {}
    if settings["source_type"] in {"camera", "iriun", "rtsp", "video"}:
        cam_cfg = settings["camera_cfg"]
        stream_kwargs = {
            "width": int(cam_cfg.get("width", 1280)),
            "height": int(cam_cfg.get("height", 720)),
            "fps": int(cam_cfg.get("fps", 30)),
        }
    else:
        stream_kwargs = {"fps": 60}

    stream = create_stream(
        source_type=settings["source_type"],
        source_value=settings["source_value"],
        **stream_kwargs,
    )

    event_bus = EventBus()

    def _record_event_rows(detections: List[Dict[str, Any]]) -> None:
        st.session_state["latest_detections"] = detections
        rows = format_detection_rows(detections)
        st.session_state["latest_rows"] = rows
        history: Dict[str, Dict[str, Any]] = st.session_state["report_history"]
        for row in rows:
            history[row["Track ID"]] = row

    event_bus.subscribe(VisionPipeline.EVENT_DETECTIONS_READY, _record_event_rows)

    size_estimator = (
        SizeEstimator(calibration_config=CALIBRATION_CONFIG_PATH)
        if settings["enable_measurement"]
        else None
    )
    st.session_state["active_size_estimator"] = size_estimator

    tracking_cfg = models_cfg.get("tracking", {}) or {}
    tracker = (
        ObjectTracker(
            iou_threshold=float(tracking_cfg.get("iou_threshold", 0.3)),
            max_age=int(tracking_cfg.get("max_age", 30)),
            high_conf_threshold=float(settings["conf_threshold"]),
            ema_alpha=float(tracking_cfg.get("ema_alpha", 0.25)),
        )
        if settings["enable_tracking"]
        else None
    )

    return VisionPipeline(
        stream=stream,
        detector=detector,
        event_bus=event_bus,
        size_estimator=size_estimator,
        tracker=tracker,
        config=models_cfg,
        show_window=False,
        enable_measurement=settings["enable_measurement"],
        enable_tracking=settings["enable_tracking"],
    )


def render_metrics_bar(
    placeholders: Tuple[Any, Any, Any, Any],
    status: str,
    fps: float,
    person_count: int,
    avg_height_cm: Optional[float],
) -> None:
    """Update the 4 real-time KPI metrics in-place."""
    ph_status, ph_fps, ph_count, ph_height = placeholders
    ph_status.metric("Trạng thái nguồn", status)
    ph_fps.metric("FPS thực tế", f"{fps:.1f}")
    ph_count.metric("Số người phát hiện", f"{person_count}")
    ph_height.metric(
        "Chiều cao trung bình (cm)",
        f"{avg_height_cm:.1f} cm" if avg_height_cm is not None else "N/A",
    )


def main() -> None:
    """Render the Streamlit application and run real-time processing loop."""
    st.set_page_config(
        page_title="Vision Sense Core - Real-time Dashboard",
        page_icon="👁️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_session_state()

    camera_cfg = load_yaml_safe(CAMERA_CONFIG_PATH)
    models_cfg = load_yaml_safe(MODELS_CONFIG_PATH)

    settings = render_sidebar(camera_cfg, models_cfg)

    st.title("👁️ Vision Sense Core — Giám sát & Đo kích thước Thời gian thực")

    if st.session_state["last_error"]:
        st.error(st.session_state["last_error"])

    cal_notice = st.session_state.get("calibration_notice")
    if cal_notice is not None:
        level, msg = cal_notice
        if level == "success":
            st.success(msg)
        else:
            st.warning(msg)

    # Top real-time metrics row
    m_cols = st.columns(4)
    metric_placeholders = (
        m_cols[0].empty(),
        m_cols[1].empty(),
        m_cols[2].empty(),
        m_cols[3].empty(),
    )
    render_metrics_bar(
        metric_placeholders,
        status=st.session_state["source_status"],
        fps=st.session_state["last_fps"],
        person_count=st.session_state["last_person_count"],
        avg_height_cm=st.session_state["last_avg_height_cm"],
    )

    col_video, col_data = st.columns([3, 2], gap="large")

    with col_video:
        st.subheader("Luồng hình ảnh Real-time")
        frame_placeholder = st.empty()
        if not st.session_state["is_running"]:
            frame_placeholder.info(
                "Chọn nguồn đầu vào ở thanh bên trái và nhấn **Bắt đầu (Start)** để chạy hệ thống."
            )

    with col_data:
        header_col, export_col = st.columns([2, 1])
        header_col.subheader("Bảng theo dõi Track ID")
        report_rows = list(st.session_state["report_history"].values())
        csv_bytes = build_csv_bytes(report_rows)
        export_col.download_button(
            label="📥 Tải báo cáo (.csv)",
            data=csv_bytes,
            file_name=f"vision_sense_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            disabled=len(report_rows) == 0,
            use_container_width=True,
        )
        table_placeholder = st.empty()
        if st.session_state["latest_rows"]:
            table_placeholder.dataframe(
                st.session_state["latest_rows"],
                use_container_width=True,
                hide_index=True,
            )
        else:
            table_placeholder.caption("Chưa có dữ liệu đối tượng được phát hiện.")

    if not st.session_state["is_running"]:
        return

    # Start streaming & processing through VisionPipeline
    release_active_stream()
    try:
        pipeline = build_pipeline_for_session(settings)
        pipeline.stream.open()
        st.session_state["active_stream"] = pipeline.stream
        st.session_state["source_status"] = f"Đang chạy ({settings['source_label']})"
    except (VideoStreamError, FileNotFoundError, ValueError) as exc:
        st.session_state["is_running"] = False
        st.session_state["source_status"] = "Lỗi kết nối"
        st.session_state["last_error"] = str(exc)
        release_active_stream()
        st.rerun()
        return

    prev_time = time.perf_counter()
    fps_smoothed = 0.0

    try:
        while st.session_state["is_running"]:
            ok, frame = pipeline.stream.read()
            if not ok or frame is None:
                st.session_state["is_running"] = False
                st.session_state["source_status"] = "Luồng kết thúc"
                break

            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0.0:
                instant_fps = 1.0 / dt
                fps_smoothed = (
                    instant_fps
                    if fps_smoothed == 0.0
                    else (0.9 * fps_smoothed + 0.1 * instant_fps)
                )

            annotated_frame, detections = pipeline.process_frame(
                frame, fps=fps_smoothed
            )

            avg_height = compute_avg_height(detections)
            person_count = len(detections)

            st.session_state["last_fps"] = fps_smoothed
            st.session_state["last_person_count"] = person_count
            st.session_state["last_avg_height_cm"] = avg_height

            render_metrics_bar(
                metric_placeholders,
                status=st.session_state["source_status"],
                fps=fps_smoothed,
                person_count=person_count,
                avg_height_cm=avg_height,
            )

            jpeg_bytes = encode_frame_for_browser(annotated_frame)
            if jpeg_bytes is not None:
                frame_placeholder.image(jpeg_bytes, use_container_width=True)

            latest_rows = st.session_state["latest_rows"]
            if latest_rows:
                table_placeholder.dataframe(
                    latest_rows,
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                table_placeholder.caption("Đang chờ phát hiện đối tượng...")
    finally:
        release_active_stream()


if __name__ == "__main__":
    main()
