"""PickLab v1.0 — Cross-Platform Offline AI Photo Culling Desktop Application (Windows & macOS)."""

from __future__ import annotations

import datetime
import os
import sys
import traceback
from pathlib import Path

# Cross-platform stability for Windows & macOS (OpenMP, Apple Silicon MPS fallback, headless matplotlib for MediaPipe)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLBACKEND", "Agg")

from core.paths import (
    APP_NAME,
    APP_VERSION,
    configure_offline_model_env,
    get_user_logs_dir,
    resource_path,
)


def _write_crash_log(exc_type, exc_value, exc_tb) -> Path:
    """Write full exception traceback into OS-writable user logs directory."""
    logs_dir = get_user_logs_dir()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"crash_{stamp}.log"
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    try:
        log_path.write_text(
            f"{APP_NAME} v{APP_VERSION} Crash Report ({stamp})\n"
            f"Platform: {sys.platform} | Python: {sys.version}\n"
            f"{'=' * 72}\n{tb_text}\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    return log_path


def _show_fatal_dialog(exc_type, exc_value, exc_tb) -> None:
    """Display a friendly Qt error dialog instead of silently exiting (console=False)."""
    log_path = _write_crash_log(exc_type, exc_value, exc_tb)
    err_summary = f"{exc_type.__name__}: {exc_value}"
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(
            None,
            f"{APP_NAME} — Lỗi khởi động / Startup Error",
            f"Ứng dụng gặp lỗi không mong muốn:\n\n{err_summary}\n\n"
            f"Chi tiết kỹ thuật đã được lưu tại:\n{log_path}",
        )
    except Exception:  # noqa: BLE001
        sys.stderr.write(f"[FATAL] {err_summary}\nCrash log: {log_path}\n")


def _run_self_test() -> int:
    """
    Headless diagnostic self-test (--self-test) used by CI & build verification to guarantee
    that the frozen PickLab.exe / PickLab.app loads MediaPipe FaceDetector, FaceLandmarker,
    OpenCV, rawpy, and detects bad photos without missing DLLs or broken paths.
    """
    import tempfile
    import numpy as np
    from PIL import Image
    from core.analyzer import PhotoAnalyzer, select_bad_photos
    from core.models import CullSettings

    lines = []

    def _log(msg: str) -> None:
        lines.append(msg)
        print(msg, flush=True)

    def _flush_log() -> None:
        try:
            (Path.cwd() / "self_test.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass

    try:
        from core.analyzer import HAS_MEDIAPIPE, MEDIAPIPE_IMPORT_ERROR

        _log(f"[SELF-TEST] {APP_NAME} v{APP_VERSION} (frozen={getattr(sys, 'frozen', False)})")
        _log(f"[SELF-TEST] HAS_MEDIAPIPE={HAS_MEDIAPIPE}")
        if MEDIAPIPE_IMPORT_ERROR:
            _log(f"[SELF-TEST] MEDIAPIPE_IMPORT_ERROR:\n{MEDIAPIPE_IMPORT_ERROR}")

        for rel in ("assets/models/blaze_face_short_range.tflite", "assets/models/face_landmarker.task"):
            mp_p = resource_path(rel)
            exists = mp_p.exists()
            size = mp_p.stat().st_size if exists else 0
            _log(f"[SELF-TEST] model_path={mp_p} exists={exists} size={size}")

        analyzer = PhotoAnalyzer(CullSettings())
        det = analyzer._get_face_detector()
        lm = analyzer._get_face_landmarker(1)
        _log(f"[SELF-TEST] has_face_ai={analyzer.has_face_ai} det_ok={det is not None} lm_ok={lm is not None}")
        if analyzer.last_mp_error:
            _log(f"[SELF-TEST] last_mp_error:\n{analyzer.last_mp_error}")
        if not (analyzer.has_face_ai and det is not None and lm is not None):
            _log("[SELF-TEST] FAILED: MediaPipe FaceDetector or FaceLandmarker failed to initialize!")
            _flush_log()
            return 2

        # Run real C++ MediaPipe inference on a dummy RGB image to prove all native DLLs/dylibs work
        import mediapipe as mp
        dummy_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_rgb)
        det.detect(mp_img)
        lm.detect(mp_img)
        _log("[SELF-TEST] MediaPipe C++ inference (FaceDetector + FaceLandmarker) OK")

        with tempfile.TemporaryDirectory() as td:
            dark_path = Path(td) / "dark_blur.jpg"
            Image.fromarray(np.full((480, 640, 3), 6, dtype=np.uint8)).save(dark_path, quality=90)
            res = analyzer.analyze_photo(dark_path)
            bads = select_bad_photos([res], settings=analyzer.settings)
            _log(f"[SELF-TEST] dark_blur -> reasons={[r.value for r in res.bad_reasons]} bad_count={len(bads)}")
            if len(bads) != 1:
                _log("[SELF-TEST] FAILED: Expected dark_blur.jpg to be flagged as bad!")
                _flush_log()
                return 3

        _log("[SELF-TEST] PASSED 100%")
        _flush_log()
        return 0
    except Exception as exc:  # noqa: BLE001
        _log(f"[SELF-TEST] EXCEPTION: {type(exc).__name__}: {exc}")
        _log(traceback.format_exc())
        _flush_log()
        return 1


def main() -> int:
    # Configure bundled offline AI cache paths BEFORE importing torch / open_clip / pyiqa
    configure_offline_model_env()

    if "--self-test" in sys.argv:
        return _run_self_test()

    # Install global crash hook for unhandled exceptions in Qt slots
    sys.excepthook = _show_fatal_dialog

    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication

        from ui.main_window import MainWindow
        from ui.theme import DARK_STYLESHEET

        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

        app = QApplication(sys.argv)
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        app.setOrganizationName(APP_NAME)
        app.setStyleSheet(DARK_STYLESHEET)

        icon_png = resource_path("assets/icon.png")
        if icon_png.exists():
            app.setWindowIcon(QIcon(str(icon_png)))

        window = MainWindow()
        window.show()
        return app.exec()
    except Exception:  # noqa: BLE001
        _show_fatal_dialog(*sys.exc_info())
        return 1


if __name__ == "__main__":
    sys.exit(main())
