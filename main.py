"""PickLab v1.0 — Cross-Platform Offline AI Photo Culling Desktop Application (Windows & macOS)."""

from __future__ import annotations

import datetime
import os
import sys
import traceback
from pathlib import Path

# Cross-platform stability for Windows & macOS (OpenMP, Apple Silicon MPS fallback, tokenizers)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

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


def main() -> int:
    # Configure bundled offline AI cache paths BEFORE importing torch / open_clip / pyiqa
    configure_offline_model_env()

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
