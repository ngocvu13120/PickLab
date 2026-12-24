# Hướng dẫn Đóng gói & Kiểm thử PickLab v1.0 (Windows & macOS)

Tài liệu này hướng dẫn chi tiết cách build bộ cài đặt độc lập (Standalone Installer) cho **Windows** và **macOS**, kiểm thử trên máy trắng (không có Python, không có Internet) và cách hướng dẫn người dùng vượt qua cảnh báo bảo mật lần đầu.

---

## 1. Chuẩn bị trước khi Build
- Python **3.10** (khuyến nghị) hoặc 3.11.
- Trên **Windows**: Cài thêm **Inno Setup 6** (miễn phí tại https://jrsoftware.org/isinfo.php) để tạo file `PickLab_v1.0_Setup.exe`.
- *(Tùy chọn 100% Air-Gapped)*: Mặc định `scripts/prepare_models.py` tải sẵn MediaPipe FaceDetector, FaceLandmarker và LAION Aesthetic head vào `assets/models/`. Nếu muốn đóng gói kèm cả weight OpenCLIP ViT-B-32 + pyiqa MUSIQ vào trong bộ cài (tăng dung lượng thêm ~450 MB), chạy trước:
  ```bash
  python scripts/prepare_models.py --with-clip-cache
  ```

---

## 2. Cách Build trên Windows

1. Mở **Command Prompt** hoặc **PowerShell** tại thư mục gốc `PickLab`.
2. Chạy script tự động:
   ```bat
   build_windows.bat
   ```
3. Kết quả xuất ra trong thư mục `release\`:
   - `release\PickLab_v1.0_Setup.exe` — Bộ cài đặt chuẩn (tạo Shortcut Desktop, Start Menu, Uninstaller).
   - `release\PickLabver1.0_Windows.zip` — File ZIP chứa bộ cài đặt để gửi người dùng.
   - `release\PickLabver1.0_Windows_Portable.zip` — Bản giải nén chạy thẳng `PickLab.exe` không cần cài.

---

## 3. Cách Build trên macOS (Apple Silicon & Intel)

1. Mở **Terminal** tại thư mục gốc `PickLab`.
2. Cấp quyền chạy và thực thi script:
   ```bash
   chmod +x build_macos.sh
   ./build_macos.sh
   ```
3. Kết quả xuất ra trong thư mục `release/`:
   - `release/PickLabver1.0_macOS.dmg` — Bộ cài đặt kéo thả vào `Applications`.
   - `release/PickLabver1.0_macOS.zip` — File nén chứa `PickLab.app`.

> **Build tự động cả 2 nền tảng trên Cloud (không cần máy Mac/Win thật):**
> Đẩy mã nguồn lên GitHub -> vào tab **Actions** -> chọn workflow **Build PickLab v1.0 Release (Windows & macOS)** -> bấm **Run workflow** (hoặc tạo tag `git tag v1.0.0 && git push origin v1.0.0`). GitHub sẽ tự build song song và xuất sẵn cả 2 bộ cài.

---

## 4. Checklist Kiểm thử trên Máy Trắng (Chống thiếu DLL / hiddenimports)

Trước khi gửi bản cài đặt cho người dùng, hãy kiểm tra trên máy ảo (Windows Sandbox / VM macOS) hoặc máy chưa cài Python và **tắt mạng (Offline)**:

1. **Khởi động không lỗi quyền ghi (`PermissionError`):**
   - Cài vào `C:\Program Files\PickLab` (Windows) hoặc `/Applications/PickLab.app` (macOS).
   - Mở app, đổi ngôn ngữ hoặc chỉnh độ nhạy AI rồi tắt đi mở lại -> kiểm tra file cấu hình được lưu tại:
     - Windows: `%LOCALAPPDATA%\PickLab\config.json`
     - macOS: `~/Library/Application Support/PickLab/config.json`
2. **Kiểm tra Crash Log:**
   - Nếu có bất kỳ lỗi thiếu DLL (`libraw`, `onnxruntime`, `mediapipe`) hoặc thiếu vocab `open_clip`, hộp thoại lỗi sẽ hiện đường dẫn tới file `crash_YYYYMMDD_HHMMSS.log` nằm trong thư mục `logs/` của user data dir.
3. **Kiểm tra đủ 4 luồng nghiệp vụ khi TẮT MẠNG:**
   - **Bước 1:** Copy/Cut 20+ ảnh `.JPG` -> bấm **LỌC ẢNH** -> xác nhận MediaPipe 2-Stage Face AI chạy mượt không hỏi tải model.
   - **Bước 2 (Ảnh Hỏng):** Xóa 1 ảnh -> kiểm tra ảnh nằm trong Recycle Bin / Trash và có file `log_xoa_anh_YYYYMMDD.txt`.
   - **Bước 3 (Ảnh Đẹp):** Space tick chọn -> Xuất tên ảnh ra `.TXT`.
   - **Bước 4 (Raw Pick):** Chọn thư mục chứa `.ARW`/`.CR3`/`.NEF` -> dán danh sách -> xác nhận hiện ảnh preview RAW (kiểm chứng `libraw` của `rawpy` đã được bundle đúng).

---

## 5. Hướng dẫn Người dùng Bỏ qua Cảnh báo Bảo mật Lần đầu (Bản chưa gắn chứng chỉ số thương mại)

Vì bộ cài v1.0 dùng thử chưa mua chứng chỉ ký số thương mại (EV Code Signing / Apple Developer ID Notarization), hệ điều hành sẽ hiện cảnh báo ở lần mở đầu tiên:

### Trên Windows (Windows Defender SmartScreen)
1. Khi màn hình xanh **"Windows protected your PC"** hiện lên, bấm vào dòng chữ **"More info" (Thông tin thêm)**.
2. Bấm nút **"Run anyway" (Vẫn chạy)** -> tiến hành cài đặt Next / Install bình thường.

### Trên macOS (Gatekeeper)
1. Kéo `PickLab.app` vào thư mục **Applications**.
2. **Cách 1 (Giao diện):** Mở thư mục Applications -> **Chuột phải (hoặc giữ Control + Click)** vào `PickLab.app` -> chọn **Open (Mở)** -> bấm **Open** một lần nữa để xác nhận.
3. **Cách 2 (Nếu macOS Sequoia/Sonoma báo "is damaged and can't be opened"):** Mở Terminal và chạy 1 lệnh duy nhất để gỡ cờ cách ly quarantine:
   ```bash
   xattr -cr /Applications/PickLab.app
   ```
   Sau đó mở **PickLab** bình thường như mọi ứng dụng khác.
