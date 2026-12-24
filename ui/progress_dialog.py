"""Reusable background worker thread & modal ProgressDialog with processed/total, ETA, and Cancel."""

from __future__ import annotations

import threading
import time
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


def format_eta(seconds: float) -> str:
    if seconds <= 0 or seconds > 86400:
        return "--:--"
    secs = int(round(seconds))
    mins, rem = divmod(secs, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{rem:02d}"
    return f"{mins:02d}:{rem:02d}"


class BackgroundTaskThread(QThread):
    """Runs an arbitrary callable(progress_cb, cancel_check) off the GUI thread."""

    progress = Signal(int, int, str)  # current, total, status_text
    finished_ok = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(
        self,
        task_fn: Callable[[Callable[[int, int, str], None], Callable[[], bool]], Any],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._task_fn = task_fn
        self._cancel_event = threading.Event()
        self.result: Any = None

    def request_cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    def run(self) -> None:
        try:
            res = self._task_fn(self._emit_progress, self.is_cancelled)
            self.result = res
            if self._cancel_event.is_set():
                self.cancelled.emit()
            else:
                self.finished_ok.emit(res)
        except InterruptedError:
            self.cancelled.emit()
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))

    def _emit_progress(self, current: int, total: int, message: str) -> None:
        self.progress.emit(current, total, message)


class TaskProgressDialog(QDialog):
    """Modal progress dialog displaying progress bar, processed/total count, ETA, and Cancel button."""

    def __init__(
        self,
        title: str,
        subtitle: str,
        task_fn: Callable[[Callable[[int, int, str], None], Callable[[], bool]], Any],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        self.setMinimumWidth(460)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        self._start_time = time.monotonic()
        self.task_result: Any = None
        self.error_message: Optional[str] = None
        self.was_cancelled: bool = False

        layout = QVBoxLayout(self)
        layout.setSpacing(12)
        layout.setContentsMargins(20, 20, 20, 20)

        self.lbl_title = QLabel(subtitle)
        self.lbl_title.setObjectName("SectionHeader")
        layout.addWidget(self.lbl_title)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 0)  # indeterminate initially
        layout.addWidget(self.progress_bar)

        info_row = QHBoxLayout()
        self.lbl_count = QLabel("Đang khởi tạo...")
        self.lbl_count.setObjectName("Subtitle")
        self.lbl_eta = QLabel("ETA: --:--")
        self.lbl_eta.setObjectName("Subtitle")
        info_row.addWidget(self.lbl_count)
        info_row.addStretch()
        info_row.addWidget(self.lbl_eta)
        layout.addLayout(info_row)

        self.lbl_file = QLabel("")
        self.lbl_file.setObjectName("Subtitle")
        self.lbl_file.setWordWrap(False)
        layout.addWidget(self.lbl_file)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Hủy (Cancel)")
        self.btn_cancel.clicked.connect(self._on_cancel)
        btn_row.addWidget(self.btn_cancel)
        layout.addLayout(btn_row)

        self._worker = BackgroundTaskThread(task_fn, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)

    def run_and_wait(self) -> bool:
        """Start the background task, open the modal dialog, and return True if completed without cancel/error."""
        self._start_time = time.monotonic()
        self._worker.start()
        self.exec()
        self._worker.wait(5000)
        return (not self.was_cancelled) and (self.error_message is None)

    def _on_progress(self, current: int, total: int, message: str) -> None:
        if total > 0:
            if self.progress_bar.maximum() != total:
                self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(current)
            pct = (current / total) * 100.0
            self.lbl_count.setText(f"Đã xử lý: {current:,} / {total:,} ({pct:.1f}%)")

            elapsed = time.monotonic() - self._start_time
            if current > 0 and elapsed > 0.2:
                rate = current / elapsed
                remaining = (total - current) / max(rate, 1e-6)
                self.lbl_eta.setText(f"Còn lại (ETA): {format_eta(remaining)}")
        else:
            self.lbl_count.setText(f"Đã xử lý: {current:,}")

        if message:
            elided = message if len(message) <= 58 else "..." + message[-55:]
            self.lbl_file.setText(f"Đang xử lý: {elided}")

    def _on_cancel(self) -> None:
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.setText("Đang hủy...")
        self.lbl_title.setText("Đang dừng tác vụ an toàn...")
        self._worker.request_cancel()

    def _on_finished(self, result: Any) -> None:
        self.task_result = result
        self.accept()

    def _on_failed(self, err: str) -> None:
        self.error_message = err
        self.reject()

    def _on_cancelled(self) -> None:
        self.was_cancelled = True
        self.reject()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._worker.isRunning():
            self._on_cancel()
            event.ignore()
        else:
            super().closeEvent(event)
