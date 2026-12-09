# vision-sense-core

Hệ thống thị giác máy tính hướng mô-đun (Modular Computer Vision System) bằng Python hỗ trợ phát hiện con người thời gian thực, ước lượng kích thước/khoảng cách theo mô hình hình học camera, theo dõi đa đối tượng (Object Tracking + EMA) và mở rộng sự kiện qua Observer `EventBus`.

## Dành cho người dùng cuối (Khởi chạy 1-Click trên Windows)

Bạn không cần gõ lệnh terminal phức tạp để sử dụng ứng dụng Desktop **VisionSense AI**:

1. **Bước 1 (Chỉ làm 1 lần đầu):** Bấm đúp chuột vào file **`setup.bat`** để hệ thống tự động tạo môi trường ảo `venv` và cài đặt toàn bộ thư viện cần thiết (`requirements.txt`).
2. **Bước 2 (Sử dụng hằng ngày):** Bấm đúp chuột vào file **`VisionSense_App.bat`** để mở cửa sổ ứng dụng Desktop **VisionSense AI**, sau đó chọn nguồn **Camera** (Webcam / Iriun / RTSP) hoặc **Ứng dụng đang mở trên máy** cần nhận diện rồi bấm **Bắt đầu (Start)**.

---

## Cấu trúc thư mục

```text
vision-sense-core/
├── configs/
│   ├── camera.yaml          # Cấu hình nguồn video (Webcam, Iriun, RTSP, MP4)
│   ├── models.yaml          # Cấu hình mô hình AI (YOLO, RT-DETR, Tracking)
│   └── calibration.yaml     # Thông số hiệu chuẩn tiêu cự & lắp đặt camera
├── src/
│   ├── analytics/           # SizeEstimator ước lượng chiều cao, bề ngang, khoảng cách
│   ├── capture/             # VideoStream, WindowStream (App Window) & source_factory
│   ├── core/                # EventBus (Observer) và VisionPipeline điều phối
│   ├── detectors/           # BaseDetector, YOLODetector, RTDETRDetector và factory
│   ├── extensions/          # BaseExtension cho các module cảnh báo / giọng nói
│   ├── tracking/            # ObjectTracker (Kalman + IoU) & làm mượt kích thước EMA
│   └── utils/               # Visualizer vẽ bounding box, Track ID, thước đo và FPS
├── tools/
│   ├── benchmark.py         # Đánh giá hiệu năng đa mô hình & xuất CSV
│   ├── calibrate_camera.py  # Công cụ hiệu chuẩn tiêu cự camera 1 điểm
│   └── test_iriun.py        # Công cụ quét camera và kiểm tra kết nối Iriun Webcam
├── app.py                   # Entrypoint CLI chạy pipeline từ terminal
├── web_app.py               # Giao diện Web tương tác thời gian thực (Streamlit)
├── desktop_app.py           # Bộ bọc Desktop độc lập (PyWebView + Streamlit)
├── setup.bat                # Script cài đặt tự động 1-click trên Windows
└── VisionSense_App.bat      # Trình khởi chạy ứng dụng Desktop không hiện cửa sổ đen
```

## Cài đặt thủ công (Dành cho lập trình viên)

```bash
pip install -r requirements.txt
```

> Khuyến nghị (tùy chọn trên Windows): cài thêm `pip install cv2-enumerate-cameras` để hệ thống đọc chính xác tên thiết bị `"Iriun Webcam"` khi tự động dò Camera ID.

## Hướng dẫn sử dụng từ Terminal (CLI & Web)

Chạy pipeline với cấu hình mặc định trong `configs/`:

```bash
python app.py
```

Hoặc ghi đè nhanh qua tham số dòng lệnh:

```bash
# Chạy bằng webcam mặc định (ID 0) với YOLO
python app.py --source 0 --model yolo

# Chuyển sang mô hình RT-DETR với Iriun Webcam
python app.py --source iriun --model rtdetr

# Chạy với file video mẫu
python app.py --source data/raw/sample.mp4

# Chỉ chạy nhận diện đối tượng thuần túy (tắt đo kích thước)
python app.py --source 0 --no-measure

# Chạy giao diện Web trực tiếp trên trình duyệt
streamlit run web_app.py
```

Nhấn phím `q` trên cửa sổ OpenCV để thoát chương trình CLI an toàn.

### Hiệu chuẩn camera & Đánh giá hiệu năng (Benchmark)

```bash
# Hiệu chuẩn tiêu cự 1 điểm -> lưu vào configs/calibration.yaml
python tools/calibrate_camera.py

# Đánh giá và so sánh tốc độ/độ tin cậy giữa YOLO và RT-DETR -> lưu reports/benchmark_results.csv
python tools/benchmark.py --source data/samples/test.mp4 --models yolo rtdetr --frames 300
```

---

## Hướng dẫn kết nối Camera điện thoại qua Iriun Webcam

Bạn có thể biến điện thoại (Android/iOS) thành camera không dây hoặc USB độ phân giải cao cho `vision-sense-core` bằng **Iriun Webcam**:

### Bước 1: Chuẩn bị trên điện thoại và máy tính
1. Cài đặt và mở ứng dụng **Iriun Webcam** trên điện thoại và phần mềm **Iriun Webcam Server** trên máy tính (PC/Laptop).
2. Kết nối hai thiết bị bằng một trong hai cách:
   - **Qua Wi-Fi**: Điện thoại và máy tính kết nối cùng một mạng Wi-Fi.
   - **Qua cáp USB**: Cắm cáp USB trực tiếp từ điện thoại vào máy tính (với Android, hãy bật *USB Debugging / Gỡ lỗi USB* trong Developer Options).
3. Đảm bảo hình ảnh từ camera điện thoại đã hiển thị trên ứng dụng Iriun trên máy tính.

### Bước 2: Kiểm tra nhanh kết nối trước khi chạy AI
Chạy script kiểm tra độc lập:

```bash
python tools/test_iriun.py
```

Công cụ sẽ:
- Quét toàn bộ camera đang kết nối trên máy và in danh sách Camera ID, tên thiết bị, độ phân giải thực tế.
- Tự động nhận diện và mở cửa sổ xem trước luồng hình ảnh từ Iriun kèm thông số **FPS** và **độ trễ đọc frame (ms)**.
- Phím tắt trên cửa sổ xem trước:
  - `s`: Chụp ảnh mẫu lưu vào thư mục `data/samples/`.
  - `q`: Thoát an toàn.

### Bước 3: Chạy hệ thống nhận diện & đo kích thước với Iriun
Sau khi thấy hình ảnh ổn định ở Bước 2, mở bằng Desktop App (`VisionSense_App.bat` -> chọn **Camera Điện thoại (Iriun Webcam)**) hoặc chạy CLI:

```bash
python app.py --source iriun
```

Hoặc bạn có thể đặt cố định `source: "iriun"` trong `configs/camera.yaml` để chạy trực tiếp bằng `python app.py`. Nếu muốn hiệu chuẩn tiêu cự riêng cho camera điện thoại, chạy:

```bash
python tools/calibrate_camera.py --source iriun
```
