# vision-sense-core

Hệ thống thị giác máy tính hướng mô-đun (Modular Computer Vision System) bằng Python hỗ trợ phát hiện con người thời gian thực, ước lượng kích thước/khoảng cách theo mô hình hình học camera và mở rộng sự kiện qua Observer `EventBus`.

## Cấu trúc thư mục

```text
vision-sense-core/
├── configs/
│   ├── camera.yaml          # Cấu hình nguồn video (Webcam, Iriun, RTSP, MP4)
│   ├── models.yaml          # Cấu hình mô hình nhận diện (YOLO, ngưỡng conf, thiết bị)
│   └── calibration.yaml     # Thông số hiệu chuẩn tiêu cự & lắp đặt camera
├── src/
│   ├── analytics/           # SizeEstimator ước lượng chiều cao, bề ngang, khoảng cách
│   ├── capture/             # VideoStream đọc frame đa luồng (hỗ trợ CAP_DSHOW & Iriun)
│   ├── core/                # EventBus (Observer) và VisionPipeline điều phối
│   ├── detectors/           # BaseDetector, YOLODetector và DetectorFactory
│   ├── extensions/          # BaseExtension cho các module cảnh báo / giọng nói
│   └── utils/               # Visualizer vẽ bounding box, thước đo và FPS
├── tools/
│   ├── calibrate_camera.py  # Công cụ hiệu chuẩn tiêu cự camera 1 điểm
│   └── test_iriun.py        # Công cụ quét camera và kiểm tra kết nối Iriun Webcam
└── app.py                   # Entrypoint chính chạy pipeline từ terminal
```

## Cài đặt

```bash
pip install -r requirements.txt
```

> Khuyến nghị (tùy chọn trên Windows): cài thêm `pip install cv2-enumerate-cameras` để hệ thống đọc chính xác tên thiết bị `"Iriun Webcam"` khi tự động dò Camera ID.

## Hướng dẫn sử dụng cơ bản

Chạy pipeline với cấu hình mặc định trong `configs/`:

```bash
python app.py
```

Hoặc ghi đè nhanh qua tham số dòng lệnh:

```bash
# Chạy bằng webcam mặc định (ID 0)
python app.py --source 0 --model yolo

# Chạy với file video mẫu
python app.py --source data/raw/sample.mp4

# Chỉ chạy nhận diện đối tượng thuần túy (tắt đo kích thước)
python app.py --source 0 --no-measure
```

Nhấn phím `q` trên cửa sổ hiển thị để thoát chương trình an toàn.

### Hiệu chuẩn camera (để đo chiều cao/khoảng cách chính xác)

```bash
python tools/calibrate_camera.py
```

Nhập chiều cao thực tế và khoảng cách đứng trước camera (cm), sau đó bấm phím `c` trên cửa sổ camera để tự động tính và lưu `focal_length_px` vào `configs/calibration.yaml`.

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
Sau khi thấy hình ảnh ổn định ở Bước 2, khởi chạy hệ thống chính bằng:

```bash
python app.py --source iriun
```

Hoặc bạn có thể đặt cố định `source: "iriun"` trong `configs/camera.yaml` để chạy trực tiếp bằng `python app.py`. Nếu muốn hiệu chuẩn tiêu cự riêng cho camera điện thoại, chạy:

```bash
python tools/calibrate_camera.py --source iriun
```
