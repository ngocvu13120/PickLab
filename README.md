# PickLab — Local AI Photo Culling Studio (Windows & macOS)

Ứng dụng Desktop đa nền tảng (Python + **PySide6 / Qt6**) chuyên dùng để phân loại và lọc nhanh hàng ngàn ảnh sự kiện / chân dung / nghệ thuật (`.jpg` / `.jpeg`) hoàn toàn **Offline (Local)**.

## Cấu trúc thư mục

```text
PickLab/
├── main.py                       # Entry point, HiDPI & Dark Mode Qt6 bootstrap
├── requirements.txt              # Danh sách thư viện Python
├── core/
│   ├── models.py                 # Dataclasses: PhotoItem, AnalysisResult, BadReason, GoodTag, CullSettings
│   ├── file_manager.py           # Quét JPEG, Copy/Cut an toàn, send2trash, ghi Log TXT, xuất TXT
│   ├── thumbnail_cache.py        # Cache thumbnail 2 tầng (LRU RAM + Disk 400px), EXIF orientation, async QThreadPool
│   ├── model_manager.py          # Tự động quản lý & tải model AI cục bộ (~/.picklab/models hoặc ./models)
│   └── analyzer.py               # Pipeline CV/AI đọc ảnh 1 lần: Blur, Exposure, MediaPipe Face/EAR/Blendshapes, ONNX Aesthetic
├── ui/
│   ├── theme.py                  # Dark Mode QSS chuẩn Lightroom / Photo Mechanic
│   ├── progress_dialog.py        # ProgressBar, processed/total, ETA & nút Cancel
│   ├── photo_grid.py             # QListView ảo hóa 60fps + PhotoListModel + PhotoCardDelegate (tick, Giữ lại, Xóa)
│   ├── lightbox_viewer.py        # Xem phóng to 100% (Zoom/Pan, phím mũi tên ←/→, Space tick)
│   ├── ingestion_panel.py        # Bước 1: Chọn thư mục nguồn, Copy/Cut, chọn/tạo thư mục lưu
│   ├── review_bad_view.py        # Bước 3: Lưới ảnh hỏng, thanh trượt ≤10%, Giữ lại / Xóa vào Thùng rác + Log TXT
│   ├── review_best_view.py       # Bước 4: Lưới ảnh đẹp Top 3%–6%, Space tick, Xuất tên ảnh ra TXT
│   └── main_window.py            # Cửa sổ chính kết nối toàn bộ luồng nghiệp vụ
├── scripts/
│   └── download_models.py        # Script tải sẵn model AI offline
└── packaging/
    ├── picklab.spec              # Cấu hình PyInstaller cho Windows (.exe) và macOS (.app)
    ├── build_windows.ps1         # Script build Windows
    └── build_macos.sh            # Script build macOS (.app + .dmg)
```

## Cài đặt & Chạy thử (Dev Mode)

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/download_models.py
python main.py
```

### macOS (Terminal)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 scripts/download_models.py
python3 main.py
```

> **Ghi chú về ONNX Aesthetic Model (tùy chọn):**
> Mặc định `scripts/download_models.py` tải `face_landmarker.task` (~3.8 MB) từ Google MediaPipe. Nếu bạn muốn gắn thêm mô hình ONNX chấm điểm thẩm mỹ (ví dụ NIMA / MobileNet Aesthetic / CLIP+LAION xuất sang ONNX), chỉ cần đặt file `aesthetic_mobilenet.onnx` vào `~/.picklab/models/` (hoặc `./models/`). Ứng dụng sẽ tự động nhận diện và chạy qua `CoreMLExecutionProvider` (Mac Apple Silicon), `CUDAExecutionProvider`/`DmlExecutionProvider` (Windows), hoặc CPU.

## Đóng gói thành file chạy độc lập

- **Windows (`.exe`)**:
  ```powershell
  .\packaging\build_windows.ps1
  ```
  Kết quả: `dist\PickLab\PickLab.exe`

- **macOS (`.app` & `.dmg`)**:
  ```bash
  chmod +x packaging/build_macos.sh
  ./packaging/build_macos.sh
  ```
  Kết quả: `dist/PickLab.app` và `dist/PickLab-macOS.dmg`

### Lưu ý quyền truy cập Thư mục & Thùng rác trên macOS
1. `picklab.spec` đã khai báo sẵn các quyền `NSDesktopFolderUsageDescription`, `NSDocumentsFolderUsageDescription`, `NSDownloadsFolderUsageDescription`, `NSRemovableVolumesUsageDescription` và `NSAppleEventsUsageDescription` trong `Info.plist`.
2. Lần đầu chạy trên macOS, hệ thống sẽ hỏi quyền truy cập thư mục ảnh và quyền Finder/Trash — hãy chọn **Allow (Cho phép)**. Nếu lỡ từ chối, mở **System Settings → Privacy & Security → Files and Folders** (và **Full Disk Access** nếu đọc ổ ngoài) để bật lại cho **PickLab**.
