"""Internationalization (i18n) support for PickLab (Vietnamese & English)."""

from __future__ import annotations

from typing import Dict

SUPPORTED_LANGUAGES = ("vi", "en")

_TRANSLATIONS: Dict[str, Dict[str, str]] = {
    "vi": {
        "app_title": "PickLab v1.2.0 — Phần mềm Lọc Ảnh AI Cục Bộ",
        "tagline": "Lọc ảnh AI 100% Offline",
        "nav_ingest": "1. Nhập & Chuẩn bị ảnh",
        "nav_all": "2. Tất Cả Ảnh",
        "nav_bad": "3. Ảnh Hỏng",
        "nav_best": "4. Ảnh Đẹp",
        "nav_raw_pick": "5. Raw Pick",
        "btn_analyze_all": "🚀  LỌC ẢNH (Phân tích AI toàn bộ)",
        "btn_reanalyze": "🔄 Phân tích lại từ đầu",
        "btn_send_raw_pick": "🎞 Gửi sang Raw Pick",
        "status_summary": "Tổng JPG: {total:,}  •  Ảnh Đẹp: {good:,}  •  Ảnh Hỏng: {bad:,}  •  Bình thường: {normal:,}",
        "session_restored": "✓ Đã tự động khôi phục phiên làm việc trước ({count:,}/{total:,} ảnh) — sẵn sàng duyệt ngay!",
        # All Photos tab
        "all_title": "Tất Cả Ảnh — Toàn bộ kho JPG & Đồng bộ trạng thái",
        "all_stats": "Hiển thị: {shown:,} / {total:,} ảnh  •  Đã tick: {checked:,}",
        "all_filter_all": "Tất cả",
        "all_filter_normal": "Chưa phân loại (Bình thường)",
        "all_filter_good": "Đang ở Ảnh Đẹp",
        "all_filter_bad": "Đang ở Ảnh Hỏng",
        "all_filter_checked": "Đã tick",
        "all_sort_name_time": "Theo tên file / Thứ tự chụp",
        "all_sort_aesthetic": "Điểm đẹp giảm dần",
        "all_sort_badness": "Mức độ lỗi giảm dần",
        "btn_mark_good": "★ Thêm vào Ảnh Đẹp",
        "btn_mark_bad": "✖ Thêm vào Ảnh Hỏng",
        "btn_mark_normal": "↺ Trả về Bình thường",
        "badge_status_good": "★ Đẹp",
        "badge_status_bad": "✖ Hỏng",
        "badge_status_normal": "Bình thường",
        "badge_manual": "Thủ công",
        "lb_btn_good": "★ Ảnh Đẹp (1/P)",
        "lb_btn_bad": "✖ Ảnh Hỏng (2/X)",
        "lb_btn_normal": "↺ Bình thường (0)",
        "lb_shortcuts_all": (
            "Phím tắt:\n"
            "• ← / → : Chuyển ảnh\n"
            "• Space : Tick / Bỏ tick\n"
            "• 1 / P : Gán / Bỏ Ảnh Đẹp\n"
            "• 2 / X : Gán / Bỏ Ảnh Hỏng\n"
            "• 0 : Trả về Bình thường\n"
            "• Del : Xóa vào Thùng rác\n"
            "• Z / Double-click : Zoom 100%\n"
            "• Esc : Đóng"
        ),
        "best_stats": "{count:,} / {max_good:,} ảnh tối đa ({pct:.0f}% tổng JPG) • Đã tick xuất: {checked:,}",
        "btn_vlm_verify": "🔒 Vision AI (Tạm khóa - Sắp ra mắt)",
        "vlm_locked_note": "Vision AI Verifier (Tạm khóa — Sắp ra mắt ở bản cập nhật sau). Phiên bản này sử dụng 100% Local AI siêu tốc.",
        "btn_check_update": "⬆  Kiểm tra cập nhật",
        "btn_about": "ℹ  Giới thiệu (About)",
        "reason_subject_blur": "Out nét chủ thể",
        "reason_motion_blur": "Rung nhòe",
        "reason_smiling_closed": "Nhắm mắt khi cười (Nhẹ)",
        "reason_one_eye_closed": "Nhắm 1 mắt (Nhẹ)",
        "reason_looking_down": "Nhìn xuống",
        "filter_all": "Tất cả",
        "filter_severe": "Chỉ Lỗi nặng",
        "filter_minor": "Lỗi nhẹ",
        "filter_closed_eye": "Chỉ lỗi nhắm mắt",
        "filter_gaze": "Chỉ lỗi liếc mắt",
        "filter_exposure": "Chỉ lỗi phơi sáng",
        "filter_blur": "Chỉ lỗi out nét",
        "settings_sens_blur": "Độ nhạy Out nét / Mờ / Rung (1–10):",
        "settings_sens_blink": "Độ nhạy Nhắm mắt (1–10):",
        "settings_sens_gaze": "Độ nhạy Mắt liếc / Trợn / Biểu cảm lạ (1–10):",
        "settings_sens_exposure": "Độ nhạy Phơi sáng — Cháy sáng / Quá tối (1–10):",
        "settings_scale_hint": "Quy chuẩn thống nhất:  1 = Rất thoáng (ít bắt lỗi)  ←───→  10 = Rất nhạy / gắt (bắt nhiều lỗi hơn)",
        # Raw Pick
        "raw_title": "Raw Pick — Lựa & Trích xuất file RAW theo danh sách tên ảnh",
        "raw_sub": "Hỗ trợ mọi định dạng RAW (.ARW, .CR2, .CR3, .NEF, .RAF, .ORF, .RW2, .DNG, .PEF, .IIQ, .3FR...) — tuyệt đối loại trừ file JPEG.",
        "raw_src_placeholder": "Chọn thư mục chứa file RAW...",
        "raw_btn_src": "Chọn thư mục RAW...",
        "raw_chk_sub": "Quét bao gồm cả thư mục con",
        "raw_found_total": "Kho RAW: {count:,} file",
        "raw_input_label": "Dán danh sách tên ảnh (mỗi dòng 1 tên hoặc cách nhau dấu phẩy) hoặc tải từ file .TXT:",
        "raw_input_placeholder": "Ví dụ:\nXX_12456.JPG\n112233.JPG, 112234.JPG\nhoặc chỉ cần 112235",
        "raw_btn_load_txt": "📂 Tải file .TXT",
        "raw_btn_match": "🔍 Tìm & Khớp file RAW",
        "raw_btn_clear": "Xóa danh sách",
        "raw_match_stats": "Tìm thấy {matched:,} file RAW • Đã tick: {checked:,} • Không tìm thấy: {missing:,}",
        "raw_unmatched_title": "Không tìm thấy file RAW tương ứng ({count}):",
        "raw_btn_copy": "📋 Copy sang thư mục...",
        "raw_btn_cut": "✂ Cut (Di chuyển) sang thư mục...",
        "btn_settings": "⚙  Cài đặt độ nhạy AI",
        "lbl_language": "Ngôn ngữ:",
        "ai_engine_title": "AI Engine (100% Offline)",
        "face_ai_ready": "✓ Face AI: 2-Stage MediaPipe",
        "face_ai_missing": "⚠ Face AI: Chưa tải (~4 MB)",
        "aes_ai_onnx": "✓ Aesthetic: ONNX Model",
        "aes_ai_cv": "✓ Aesthetic: Local CV Engine",
        "btn_download_models": "Tải model Face AI",
        "status_ready": "Sẵn sàng • Chọn thư mục ảnh ở Bước 1 để bắt đầu.",
        # Bad reasons
        "reason_blur": "Out nét",
        "reason_under": "Quá tối",
        "reason_over": "Quá sáng",
        "reason_closed_eyes": "Nhắm mắt",
        "reason_sidelong_gaze": "Mắt liếc",
        "reason_wide_eyes": "Mắt trợn",
        "reason_awkward": "Biểu cảm lạ",
        # Good tags
        "tag_sharp": "Sắc nét",
        "tag_exposure": "Ánh sáng đẹp",
        "tag_composition": "Bố cục tốt",
        "tag_emotion": "Cảm xúc tốt",
        "tag_artistic": "Nghệ thuật",
        # Ingestion
        "ingest_title": "Bước 1: Nhập & Chuẩn bị kho ảnh (Ingestion & Staging)",
        "ingest_sub": "Chọn thư mục chứa ảnh JPEG (.jpg / .jpeg), sao chép hoặc di chuyển sang thư mục làm việc an toàn trước khi chạy phân tích AI cục bộ.",
        "ingest_src_header": "1. Thư mục nguồn chứa ảnh cần lọc",
        "ingest_no_folder": "Chưa chọn thư mục",
        "ingest_src_placeholder": "Chọn thư mục nguồn trên máy tính...",
        "ingest_btn_src": "Chọn thư mục nguồn...",
        "ingest_chk_sub": "Quét bao gồm cả các thư mục con (Subfolders)",
        "ingest_found_jpegs": "Tìm thấy: {count:,} ảnh JPEG",
        "ingest_no_jpegs": "Không tìm thấy file .jpg / .jpeg",
        "ingest_dst_header": "2. Thao tác file & Thư mục lưu (Thư mục làm việc)",
        "ingest_radio_copy": "Sao chép (Copy) — Giữ nguyên ảnh gốc ở thư mục nguồn",
        "ingest_radio_cut": "Di chuyển (Cut) — Chuyển ảnh sang thư mục làm việc",
        "ingest_dst_placeholder": "Chọn thư mục lưu (có thể tạo thư mục mới ngay trong hộp thoại)...",
        "ingest_btn_dst": "Chọn thư mục lưu...",
        "ingest_btn_new_folder": "+ Tạo thư mục mới",
        "ingest_btn_execute": "Thực thi chuẩn bị kho ảnh (Copy / Cut)",
        "ingest_btn_open_existing": "Mở thẳng thư mục đã có sẵn ảnh...",
        "ingest_ready_header": "3. Bắt đầu phân tích AI Offline",
        "ingest_ready_wait": "Hoàn tất Bước 1 để mở khóa 2 chức năng phân tích ảnh bằng AI cục bộ.",
        "ingest_ready_done": "✓ Sẵn sàng {count:,} ảnh JPEG trong thư mục làm việc: {path}",
        "btn_cull_bad": "🔍  Lựa ảnh hỏng (≤ 10%)",
        "btn_pick_best": "★  Lựa ảnh đẹp (Top 3% – 6%)",
        # Review Bad
        "bad_title": "Bước 3: Xem lại & Xử lý Ảnh hỏng",
        "bad_stats": "{count:,} ảnh hỏng ({pct:.1f}%) • Đã tick: {checked:,}",
        "bad_limit_lbl": "Giới hạn tối đa:",
        "bad_prioritize_eyes": "Ưu tiên bắt hết lỗi mắt/biểu cảm rõ (kể cả khi vượt nhẹ mốc 10%)",
        "card_size_lbl": "Cỡ thẻ:",
        "btn_select_all": "Chọn tất cả",
        "btn_deselect_all": "Bỏ chọn tất cả",
        "btn_keep_checked": "✓ Giữ lại ảnh đã tick",
        "btn_delete_checked": "🗑 Xóa ảnh đã tick",
        "btn_delete_all": "🗑 Xóa tất cả ảnh hỏng",
        "btn_open_log": "📄 Mở file Log xóa",
        "btn_keep": "Giữ lại",
        "btn_delete": "Xóa",
        "badge_bad": "Lỗi {pct}%",
        # Review Best
        "best_title": "Bước 4: Xem lại & Xuất danh sách Ảnh đẹp (Đã qua Cổng chặn lỗi mắt/nét)",
        "best_ratio_lbl": "Tỉ lệ Ảnh Đẹp:",
        "best_hint": "Mẹo: Nhấn Space để tick nhanh • Click ảnh để soi nét 100%",
        "chk_include_ext": "Giữ đuôi file (.jpg/.jpeg)",
        "btn_export_txt": "💾  Xuất tên ảnh ra TXT",
        # Lightbox
        "lb_title": "Xem ảnh chi tiết (Lightbox)",
        "lb_fit": "Vừa màn hình (Fit)",
        "lb_100": "Zoom 100% (Z)",
        "lb_close": "Đóng (Esc)",
        "lb_ai_header": "Phân tích AI / CV Chi tiết",
        "lb_prev": "← Ảnh trước",
        "lb_next": "Ảnh sau →",
        "lb_tick_on": "☑ Đã tick (Space)",
        "lb_tick_off": "☐ Tick chọn (Space)",
        "lb_keep": "✓ Giữ lại ảnh này",
        "lb_delete": "🗑 Xóa (vào Thùng rác)",
        "lb_shortcuts": (
            "Phím tắt:\n"
            "• ← / → : Chuyển ảnh\n"
            "• Space : Tick / Bỏ tick\n"
            "• Z / Double-click : Zoom 100%\n"
            "• Lăn chuột : Phóng to / Thu nhỏ\n"
            "• Esc : Đóng"
        ),
        # Settings Dialog
        "settings_title": "Cài đặt độ nhạy AI (Sensitivity Settings)",
        "settings_desc": "Tinh chỉnh ngưỡng bắt lỗi mắt & độ nét. Thay đổi được lưu vào config.json và áp dụng ngay lập tức mà không cần quét lại AI.",
        "settings_blink": "Ngưỡng Nhắm mắt / Lờ đờ (Blink):",
        "settings_gaze": "Ngưỡng Mắt liếc / Đảo mắt (Gaze):",
        "settings_wide": "Ngưỡng Mắt trợn (Wide):",
        "settings_blur": "Ngưỡng Out nét vùng mặt (FaceSharpness):",
        "settings_reset": "Khôi phục mặc định",
        "settings_apply": "Lưu & Áp dụng ngay",
        "settings_cancel": "Hủy",
        # Progress
        "btn_cancel": "Hủy (Cancel)",
        "loading": "Đang tải...",
    },
    "en": {
        "app_title": "PickLab v1.2.0 — Local AI Photo Culling Studio",
        "tagline": "100% Offline AI Photo Culling",
        "nav_ingest": "1. Ingest & Stage Photos",
        "nav_all": "2. All Photos",
        "nav_bad": "3. Bad Photos",
        "nav_best": "4. Best Photos",
        "nav_raw_pick": "5. Raw Pick",
        "btn_analyze_all": "🚀  ANALYZE & CULL PHOTOS",
        "btn_reanalyze": "🔄 Re-analyze From Scratch",
        "btn_send_raw_pick": "🎞 Send to Raw Pick",
        "status_summary": "Total JPG: {total:,}  •  Best: {good:,}  •  Bad: {bad:,}  •  Normal: {normal:,}",
        "session_restored": "✓ Previous session auto-restored ({count:,}/{total:,} photos) — ready to review!",
        # All Photos tab
        "all_title": "All Photos — Full Working Pool & Live Sync",
        "all_stats": "Showing: {shown:,} / {total:,} photos  •  Checked: {checked:,}",
        "all_filter_all": "All",
        "all_filter_normal": "Unclassified (Normal)",
        "all_filter_good": "In Best Photos",
        "all_filter_bad": "In Bad Photos",
        "all_filter_checked": "Checked",
        "all_sort_name_time": "Filename / Capture Time",
        "all_sort_aesthetic": "Aesthetic Score (High → Low)",
        "all_sort_badness": "Defect Severity (High → Low)",
        "btn_mark_good": "★ Add to Best",
        "btn_mark_bad": "✖ Add to Bad",
        "btn_mark_normal": "↺ Reset to Normal",
        "badge_status_good": "★ Best",
        "badge_status_bad": "✖ Bad",
        "badge_status_normal": "Normal",
        "badge_manual": "Manual",
        "lb_btn_good": "★ Best (1/P)",
        "lb_btn_bad": "✖ Bad (2/X)",
        "lb_btn_normal": "↺ Normal (0)",
        "lb_shortcuts_all": (
            "Shortcuts:\n"
            "• ← / → : Prev / Next photo\n"
            "• Space : Toggle check\n"
            "• 1 / P : Toggle Best\n"
            "• 2 / X : Toggle Bad\n"
            "• 0 : Reset to Normal\n"
            "• Del : Move to Trash\n"
            "• Z / Double-click : 100% Zoom\n"
            "• Esc : Close"
        ),
        "best_stats": "{count:,} / {max_good:,} max ({pct:.0f}% of JPG) • Checked: {checked:,}",
        "btn_vlm_verify": "🔒 Vision AI (Locked - Coming Soon)",
        "vlm_locked_note": "Vision AI Verifier (Locked — Coming in a future update). This version runs 100% fast Local AI.",
        "btn_check_update": "⬆  Check for Updates",
        "btn_about": "ℹ  About PickLab",
        "reason_subject_blur": "Subject Out of Focus",
        "reason_motion_blur": "Motion Blur",
        "reason_smiling_closed": "Smiling Eyes (Minor)",
        "reason_one_eye_closed": "One Eye Closed (Minor)",
        "reason_looking_down": "Looking Down",
        "filter_all": "All",
        "filter_severe": "Severe Only",
        "filter_minor": "Minor Only",
        "filter_closed_eye": "Closed Eyes Only",
        "filter_gaze": "Sidelong / Wide Gaze Only",
        "filter_exposure": "Exposure Defects Only",
        "filter_blur": "Blur / Out-of-Focus Only",
        "settings_sens_blur": "Blur / Out-of-Focus / Motion Sensitivity (1–10):",
        "settings_sens_blink": "Closed Eyes Sensitivity (1–10):",
        "settings_sens_gaze": "Gaze / Wide Eyes / Awkward Expr Sensitivity (1–10):",
        "settings_sens_exposure": "Exposure (Over / Underexposed) Sensitivity (1–10):",
        "settings_scale_hint": "Unified scale:  1 = Very lenient (fewer flagged)  ←───→  10 = Very strict (catches more defects)",
        # Raw Pick
        "raw_title": "Raw Pick — Match & Extract Camera RAW Files by Name List",
        "raw_sub": "Supports all major camera RAW formats (.ARW, .CR2, .CR3, .NEF, .RAF, .ORF, .RW2, .DNG, .PEF, .IIQ, .3FR...) — strictly excludes JPEG.",
        "raw_src_placeholder": "Select source folder containing RAW files...",
        "raw_btn_src": "Browse RAW Folder...",
        "raw_chk_sub": "Include subfolders",
        "raw_found_total": "RAW Pool: {count:,} files",
        "raw_input_label": "Paste photo names (one per line or comma-separated) or load from a .TXT file:",
        "raw_input_placeholder": "Example:\nXX_12456.JPG\n112233.JPG, 112234.JPG\nor simply 112235",
        "raw_btn_load_txt": "📂 Load .TXT File",
        "raw_btn_match": "🔍 Match RAW Files",
        "raw_btn_clear": "Clear",
        "raw_match_stats": "Matched {matched:,} RAW files • Checked: {checked:,} • Unmatched: {missing:,}",
        "raw_unmatched_title": "No matching RAW file found ({count}):",
        "raw_btn_copy": "📋 Copy to Folder...",
        "raw_btn_cut": "✂ Cut (Move) to Folder...",
        "btn_settings": "⚙  AI Sensitivity Settings",
        "lbl_language": "Language:",
        "ai_engine_title": "AI Engine (100% Offline)",
        "face_ai_ready": "✓ Face AI: 2-Stage MediaPipe",
        "face_ai_missing": "⚠ Face AI: Not downloaded (~4 MB)",
        "aes_ai_onnx": "✓ Aesthetic: ONNX Model",
        "aes_ai_cv": "✓ Aesthetic: Local CV Engine",
        "btn_download_models": "Download Face AI Models",
        "status_ready": "Ready • Select a source folder in Step 1 to begin.",
        # Bad reasons
        "reason_blur": "Out of Focus",
        "reason_under": "Underexposed",
        "reason_over": "Overexposed",
        "reason_closed_eyes": "Closed Eyes",
        "reason_sidelong_gaze": "Sidelong Gaze",
        "reason_wide_eyes": "Wide Eyes",
        "reason_awkward": "Awkward Expr",
        # Good tags
        "tag_sharp": "Sharp",
        "tag_exposure": "Great Exposure",
        "tag_composition": "Composition",
        "tag_emotion": "Great Emotion",
        "tag_artistic": "Artistic",
        # Ingestion
        "ingest_title": "Step 1: Photo Ingestion & Staging",
        "ingest_sub": "Select your source folder containing JPEG (.jpg / .jpeg) files, copy or move them to a working folder before running local AI analysis.",
        "ingest_src_header": "1. Source Folder",
        "ingest_no_folder": "No folder selected",
        "ingest_src_placeholder": "Select source folder on your computer...",
        "ingest_btn_src": "Browse Source...",
        "ingest_chk_sub": "Include subfolders (recursive scan)",
        "ingest_found_jpegs": "Found: {count:,} JPEG photos",
        "ingest_no_jpegs": "No .jpg / .jpeg files found",
        "ingest_dst_header": "2. File Operation & Working Folder",
        "ingest_radio_copy": "Copy — Keep original files untouched in source",
        "ingest_radio_cut": "Cut (Move) — Move files to working folder",
        "ingest_dst_placeholder": "Select working folder (you can create a New Folder inside the dialog)...",
        "ingest_btn_dst": "Browse Destination...",
        "ingest_btn_new_folder": "+ New Folder",
        "ingest_btn_execute": "Execute Staging (Copy / Cut)",
        "ingest_btn_open_existing": "Open Existing Working Folder...",
        "ingest_ready_header": "3. Start Offline AI Analysis",
        "ingest_ready_wait": "Complete Step 1 to unlock local AI culling & best-photo picking.",
        "ingest_ready_done": "✓ Ready: {count:,} JPEG photos in working folder: {path}",
        "btn_cull_bad": "🔍  Cull Bad Photos (≤ 10%)",
        "btn_pick_best": "★  Pick Best Photos (Top 3%–6%)",
        # Review Bad
        "bad_title": "Step 3: Review & Handle Bad Photos",
        "bad_stats": "{count:,} bad photos ({pct:.1f}%) • Checked: {checked:,}",
        "bad_limit_lbl": "Max cap:",
        "bad_prioritize_eyes": "Prioritize catching all clear eye/expression defects (even if slightly above 10%)",
        "card_size_lbl": "Card size:",
        "btn_select_all": "Select All",
        "btn_deselect_all": "Deselect All",
        "btn_keep_checked": "✓ Keep Checked",
        "btn_delete_checked": "🗑 Trash Checked",
        "btn_delete_all": "🗑 Trash All Bad Photos",
        "btn_open_log": "📄 Open Deletion Log",
        "btn_keep": "Keep",
        "btn_delete": "Trash",
        "badge_bad": "Bad {pct}%",
        # Review Best
        "best_title": "Step 4: Review & Export Best Photos (Hard Veto Gate Active)",
        "best_ratio_lbl": "Best Photos Ratio:",
        "best_hint": "Tip: Press Space to tick quickly • Click photo for 100% Lightbox",
        "chk_include_ext": "Keep file extension (.jpg/.jpeg)",
        "btn_export_txt": "💾  Export Filenames to TXT",
        # Lightbox
        "lb_title": "Photo Detail Viewer (Lightbox)",
        "lb_fit": "Fit to Window",
        "lb_100": "Zoom 100% (Z)",
        "lb_close": "Close (Esc)",
        "lb_ai_header": "Detailed AI / CV Diagnostics",
        "lb_prev": "← Previous",
        "lb_next": "Next →",
        "lb_tick_on": "☑ Checked (Space)",
        "lb_tick_off": "☐ Check (Space)",
        "lb_keep": "✓ Keep This Photo",
        "lb_delete": "🗑 Move to Trash",
        "lb_shortcuts": (
            "Shortcuts:\n"
            "• ← / → : Prev / Next photo\n"
            "• Space : Toggle check\n"
            "• Z / Double-click : 100% Zoom\n"
            "• Mouse Wheel : Zoom in/out\n"
            "• Esc : Close"
        ),
        # Settings Dialog
        "settings_title": "AI Sensitivity Settings",
        "settings_desc": "Tune eye/expression & sharpness thresholds. Saved automatically to config.json and applied immediately without re-running AI.",
        "settings_blink": "Closed / Drowsy Eyes Threshold (Blink):",
        "settings_gaze": "Sidelong Gaze / Eye Roll Threshold (Gaze):",
        "settings_wide": "Wide / Staring Eyes Threshold (Wide):",
        "settings_blur": "Face Sharpness Blur Threshold (FaceSharpness):",
        "settings_reset": "Reset Defaults",
        "settings_apply": "Save & Apply Now",
        "settings_cancel": "Cancel",
        # Progress
        "btn_cancel": "Cancel",
        "loading": "Loading...",
    },
}

_current_lang: str = "vi"


def set_language(lang: str) -> None:
    global _current_lang
    _current_lang = lang if lang in SUPPORTED_LANGUAGES else "vi"


def get_language() -> str:
    return _current_lang


def tr(key: str, **kwargs) -> str:
    """Translate a key using the active language, formatting placeholders if provided."""
    table = _TRANSLATIONS.get(_current_lang, _TRANSLATIONS["vi"])
    text = table.get(key) or _TRANSLATIONS["vi"].get(key) or key
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:  # noqa: BLE001
            return text
    return text
