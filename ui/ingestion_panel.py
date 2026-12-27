"""Step 1: Ingestion & Staging Panel (Select source, scan JPEG, Copy/Cut, pick destination with New Folder)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from core.file_manager import scan_jpeg_files, stage_jpeg_files
from core.i18n import tr
from core.models import FileOperation
from ui.progress_dialog import TaskProgressDialog


class IngestionPanel(QWidget):
    """
    Step 1 UI:
    1. Pick source directory (with subfolder toggle)
    2. Auto-detect JPEG count
    3. Choose Copy or Cut
    4. Pick destination working directory (supports creating a New Folder)
    5. Execute Copy/Cut safely with progress & ETA
    6. Unlock "Lựa ảnh hỏng" and "Lựa ảnh đẹp"
    """

    staging_completed = Signal(Path, list)  # working_dir, list[Path]
    request_analyze_all = Signal()
    request_reanalyze = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._source_dir: Optional[Path] = None
        self._dest_dir: Optional[Path] = None
        self._found_jpegs: List[Path] = []
        self._staged_jpegs: List[Path] = []

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(28, 24, 28, 24)
        root.setSpacing(18)

        # Header
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("Title")
        self.lbl_sub = QLabel()
        self.lbl_sub.setObjectName("Subtitle")
        self.lbl_sub.setWordWrap(True)
        root.addWidget(self.lbl_title)
        root.addWidget(self.lbl_sub)

        # Card 1: Source Folder
        card_src = QFrame()
        card_src.setObjectName("Card")
        src_layout = QVBoxLayout(card_src)
        src_layout.setContentsMargins(18, 16, 18, 16)
        src_layout.setSpacing(10)

        src_header = QHBoxLayout()
        self.lbl_s1 = QLabel()
        self.lbl_s1.setObjectName("SectionHeader")
        self.lbl_jpeg_count = QLabel()
        self.lbl_jpeg_count.setObjectName("Badge")
        src_header.addWidget(self.lbl_s1)
        src_header.addStretch()
        src_header.addWidget(self.lbl_jpeg_count)
        src_layout.addLayout(src_header)

        src_row = QHBoxLayout()
        self.edit_source = QLineEdit()
        self.edit_source.setReadOnly(True)
        self.btn_browse_source = QPushButton()
        self.btn_browse_source.clicked.connect(self._browse_source)
        src_row.addWidget(self.edit_source, stretch=1)
        src_row.addWidget(self.btn_browse_source)
        src_layout.addLayout(src_row)

        self.chk_subfolders = QCheckBox()
        self.chk_subfolders.toggled.connect(self._rescan_source)
        src_layout.addWidget(self.chk_subfolders)

        root.addWidget(card_src)

        # Card 2: Operation & Destination Folder
        card_dst = QFrame()
        card_dst.setObjectName("Card")
        dst_layout = QVBoxLayout(card_dst)
        dst_layout.setContentsMargins(18, 16, 18, 16)
        dst_layout.setSpacing(12)

        self.lbl_s2 = QLabel()
        self.lbl_s2.setObjectName("SectionHeader")
        dst_layout.addWidget(self.lbl_s2)

        op_row = QHBoxLayout()
        self.radio_copy = QRadioButton()
        self.radio_cut = QRadioButton()
        self.radio_copy.setChecked(True)
        self.op_group = QButtonGroup(self)
        self.op_group.addButton(self.radio_copy)
        self.op_group.addButton(self.radio_cut)
        op_row.addWidget(self.radio_copy)
        op_row.addSpacing(24)
        op_row.addWidget(self.radio_cut)
        op_row.addStretch()
        dst_layout.addLayout(op_row)

        dst_row = QHBoxLayout()
        self.edit_dest = QLineEdit()
        self.edit_dest.setReadOnly(True)
        self.btn_browse_dest = QPushButton()
        self.btn_browse_dest.clicked.connect(self._browse_dest)
        self.btn_new_subfolder = QPushButton()
        self.btn_new_subfolder.clicked.connect(self._create_new_folder)
        dst_row.addWidget(self.edit_dest, stretch=1)
        dst_row.addWidget(self.btn_browse_dest)
        dst_row.addWidget(self.btn_new_subfolder)
        dst_layout.addLayout(dst_row)

        exec_row = QHBoxLayout()
        self.btn_execute = QPushButton()
        self.btn_execute.setObjectName("PrimaryButton")
        self.btn_execute.setMinimumHeight(40)
        self.btn_execute.setEnabled(False)
        self.btn_execute.clicked.connect(self._execute_staging)

        self.btn_open_existing = QPushButton()
        self.btn_open_existing.setMinimumHeight(40)
        self.btn_open_existing.clicked.connect(self._open_existing_working_dir)

        exec_row.addWidget(self.btn_execute, stretch=2)
        exec_row.addWidget(self.btn_open_existing, stretch=1)
        dst_layout.addLayout(exec_row)

        root.addWidget(card_dst)

        # Card 3: Ready & Unlock AI Actions
        card_ready = QFrame()
        card_ready.setObjectName("Card")
        ready_layout = QVBoxLayout(card_ready)
        ready_layout.setContentsMargins(18, 16, 18, 16)
        ready_layout.setSpacing(12)

        self.lbl_s3 = QLabel()
        self.lbl_s3.setObjectName("SectionHeader")
        ready_layout.addWidget(self.lbl_s3)

        self.lbl_ready_status = QLabel()
        self.lbl_ready_status.setObjectName("Subtitle")
        ready_layout.addWidget(self.lbl_ready_status)

        action_row = QHBoxLayout()
        action_row.setSpacing(14)

        self.btn_analyze_all = QPushButton()
        self.btn_analyze_all.setObjectName("PrimaryButton")
        self.btn_analyze_all.setMinimumHeight(50)
        self.btn_analyze_all.setStyleSheet("font-size: 15px; font-weight: 700;")
        self.btn_analyze_all.setEnabled(False)
        self.btn_analyze_all.clicked.connect(self.request_analyze_all.emit)

        self.btn_reanalyze = QPushButton()
        self.btn_reanalyze.setMinimumHeight(50)
        self.btn_reanalyze.setVisible(False)
        self.btn_reanalyze.clicked.connect(self.request_reanalyze.emit)

        action_row.addWidget(self.btn_analyze_all, stretch=2)
        action_row.addWidget(self.btn_reanalyze, stretch=1)
        ready_layout.addLayout(action_row)

        for w in (
            self.btn_browse_source, self.chk_subfolders, self.radio_copy, self.radio_cut,
            self.btn_browse_dest, self.btn_new_subfolder, self.btn_execute,
            self.btn_open_existing, self.btn_analyze_all, self.btn_reanalyze,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        root.addWidget(card_ready)
        root.addStretch()
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.lbl_title.setText(tr("ingest_title"))
        self.lbl_sub.setText(tr("ingest_sub"))
        self.lbl_s1.setText(tr("ingest_src_header"))
        self.edit_source.setPlaceholderText(tr("ingest_src_placeholder"))
        self.btn_browse_source.setText(tr("ingest_btn_src"))
        self.chk_subfolders.setText(tr("ingest_chk_sub"))
        if not self._source_dir:
            self.lbl_jpeg_count.setText(tr("ingest_no_folder"))
        elif self._found_jpegs:
            self.lbl_jpeg_count.setText(tr("ingest_found_jpegs", count=len(self._found_jpegs)))
        else:
            self.lbl_jpeg_count.setText(tr("ingest_no_jpegs"))
        self.lbl_s2.setText(tr("ingest_dst_header"))
        self.radio_copy.setText(tr("ingest_radio_copy"))
        self.radio_cut.setText(tr("ingest_radio_cut"))
        self.edit_dest.setPlaceholderText(tr("ingest_dst_placeholder"))
        self.btn_browse_dest.setText(tr("ingest_btn_dst"))
        self.btn_new_subfolder.setText(tr("ingest_btn_new_folder"))
        self.btn_execute.setText(tr("ingest_btn_execute"))
        self.btn_open_existing.setText(tr("ingest_btn_open_existing"))
        self.lbl_s3.setText(tr("ingest_ready_header"))
        if self._staged_jpegs and self._dest_dir:
            self.lbl_ready_status.setText(
                tr("ingest_ready_done", count=len(self._staged_jpegs), path=self._dest_dir)
            )
        else:
            self.lbl_ready_status.setText(tr("ingest_ready_wait"))
        self.btn_analyze_all.setText(tr("btn_analyze_all"))
        self.btn_reanalyze.setText(tr("btn_reanalyze"))

    def set_session_status(self, restored: bool, restored_count: int = 0, total_count: int = 0) -> None:
        """Show auto-restored session banner and reveal the 'Re-analyze From Scratch' button."""
        self.btn_reanalyze.setVisible(restored or restored_count > 0)
        if restored and total_count > 0:
            self.lbl_ready_status.setText(
                tr("session_restored", count=restored_count, total=total_count)
            )
            self.lbl_ready_status.setStyleSheet("color: #60A5FA; font-weight: 600;")

    # ------------------------------------------------------------------
    # Handlers
    # ------------------------------------------------------------------
    def _browse_source(self) -> None:
        start_dir = str(self._source_dir) if self._source_dir else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục nguồn chứa ảnh JPEG",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if not chosen:
            return
        self._source_dir = Path(chosen)
        self.edit_source.setText(str(self._source_dir))
        self._rescan_source()

    def _rescan_source(self) -> None:
        if not self._source_dir:
            return
        include_sub = self.chk_subfolders.isChecked()
        self._found_jpegs = scan_jpeg_files(self._source_dir, include_subfolders=include_sub)
        count = len(self._found_jpegs)
        if count > 0:
            self.lbl_jpeg_count.setText(f"Tìm thấy: {count:,} ảnh JPEG")
            self.lbl_jpeg_count.setStyleSheet("color: #86EFAC; border-color: #22C55E;")
        else:
            self.lbl_jpeg_count.setText("Không tìm thấy file .jpg / .jpeg")
            self.lbl_jpeg_count.setStyleSheet("color: #FCA5A5; border-color: #EF4444;")
        self._update_execute_state()

    def _browse_dest(self) -> None:
        start_dir = str(self._dest_dir or self._source_dir or Path.home())
        # Native OS dialog on Windows & macOS always provides a "New Folder" button
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Chọn hoặc tạo mới thư mục lưu (Thư mục làm việc)",
            start_dir,
            QFileDialog.Option.ShowDirsOnly,
        )
        if not chosen:
            return
        self._dest_dir = Path(chosen)
        self.edit_dest.setText(str(self._dest_dir))
        self._update_execute_state()

    def _create_new_folder(self) -> None:
        base = self._dest_dir or self._source_dir or Path.home()
        folder_name, ok = QInputDialog.getText(
            self,
            "Tạo thư mục mới",
            f"Nhập tên thư mục mới tạo bên trong:\n{base}",
        )
        if not ok or not folder_name.strip():
            return
        new_path = base / folder_name.strip()
        try:
            new_path.mkdir(parents=True, exist_ok=True)
            self._dest_dir = new_path
            self.edit_dest.setText(str(self._dest_dir))
            self._update_execute_state()
        except OSError as exc:
            QMessageBox.critical(self, "Lỗi tạo thư mục", f"Không thể tạo thư mục:\n{exc}")

    def _update_execute_state(self) -> None:
        ready = bool(self._found_jpegs) and self._dest_dir is not None
        self.btn_execute.setEnabled(ready)

    def _execute_staging(self) -> None:
        if not self._found_jpegs or self._dest_dir is None:
            return

        operation = FileOperation.COPY if self.radio_copy.isChecked() else FileOperation.CUT
        op_label = "Sao chép (Copy)" if operation == FileOperation.COPY else "Di chuyển (Cut)"

        if operation == FileOperation.CUT:
            ans = QMessageBox.question(
                self,
                "Xác nhận Di chuyển (Cut)",
                f"Bạn sắp DI CHUYỂN {len(self._found_jpegs):,} ảnh JPEG sang:\n{self._dest_dir}\n\n"
                "File gốc ở thư mục nguồn sẽ được chuyển đi. Tiếp tục?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        dest_dir = self._dest_dir
        files = list(self._found_jpegs)

        dlg = TaskProgressDialog(
            title=f"Đang {op_label} ảnh JPEG",
            subtitle=f"{op_label} {len(files):,} ảnh sang thư mục làm việc...",
            task_fn=lambda prog, cancel: stage_jpeg_files(
                files, dest_dir, operation, progress_cb=prog, cancel_check=cancel
            ),
            parent=self,
        )
        ok = dlg.run_and_wait()
        if dlg.error_message:
            QMessageBox.critical(self, "Lỗi xử lý file", dlg.error_message)
            return

        staged, errors = dlg.task_result or ([], [])
        if dlg.was_cancelled:
            QMessageBox.information(
                self,
                "Đã hủy",
                f"Đã dừng giữa chừng. Đã chuyển được {len(staged):,} ảnh.",
            )
            if not staged:
                return

        if errors:
            QMessageBox.warning(
                self,
                "Cảnh báo một số file lỗi",
                f"Thành công {len(staged):,} ảnh, có {len(errors):,} file gặp lỗi khi xử lý.",
            )

        self._unlock_workspace(dest_dir, scan_jpeg_files(dest_dir, include_subfolders=False))

    def _open_existing_working_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(
            self,
            "Chọn thư mục làm việc đã chứa sẵn ảnh JPEG",
            str(self._dest_dir or Path.home()),
            QFileDialog.Option.ShowDirsOnly,
        )
        if not chosen:
            return
        work_dir = Path(chosen)
        jpegs = scan_jpeg_files(work_dir, include_subfolders=False)
        if not jpegs:
            QMessageBox.warning(
                self,
                "Thư mục trống",
                "Không tìm thấy file .jpg / .jpeg nào trong thư mục vừa chọn.",
            )
            return
        self._dest_dir = work_dir
        self.edit_dest.setText(str(work_dir))
        self._unlock_workspace(work_dir, jpegs)

    def _unlock_workspace(self, working_dir: Path, staged_files: List[Path]) -> None:
        self._staged_jpegs = staged_files
        self.btn_analyze_all.setEnabled(len(staged_files) > 0)
        self.lbl_ready_status.setText(
            f"✓ Sẵn sàng {len(staged_files):,} ảnh JPEG trong thư mục làm việc: {working_dir}"
        )
        self.lbl_ready_status.setStyleSheet("color: #86EFAC; font-weight: 600;")
        self.staging_completed.emit(working_dir, staged_files)
