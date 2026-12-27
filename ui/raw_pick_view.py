"""Raw Pick View: Match & Extract Camera RAW files from pasted text or TXT list with fast Preview."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from core.i18n import tr
from core.models import FileOperation, PhotoItem
from core.raw_picker import (
    RawFileEntry,
    match_raw_files,
    parse_query_tokens,
    scan_raw_files,
    transfer_raw_files,
)
from core.thumbnail_cache import ThumbnailCache
from ui.lightbox_viewer import LightboxViewer
from ui.photo_grid import PhotoCardDelegate, PhotoGridView, PhotoListModel
from ui.progress_dialog import TaskProgressDialog


class RawPickView(QWidget):
    """
    Tab "Raw Pick":
    1. Select RAW source directory (with subfolder toggle), strictly excludes JPEG.
    2. Paste filename list or load .TXT (supports newline or comma separated).
    3. Exact & Partial stem matching with deduplication & unmatched report.
    4. High-speed embedded JPEG preview via rawpy + Lightbox.
    5. Copy or Cut selected RAW files to destination folder (with New Folder support).
    """

    def __init__(self, thumb_cache: ThumbnailCache, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.thumb_cache = thumb_cache
        self._source_dir: Optional[Path] = None
        self._raw_pool: List[RawFileEntry] = []
        self._unmatched_tokens: List[str] = []

        self._build_ui()
        self.retranslate_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header Toolbar
        header = QFrame()
        header.setObjectName("Toolbar")
        h_layout = QVBoxLayout(header)
        h_layout.setContentsMargins(18, 14, 18, 12)
        h_layout.setSpacing(10)

        title_row = QHBoxLayout()
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("SectionHeader")
        self.lbl_pool_badge = QLabel()
        self.lbl_pool_badge.setObjectName("Badge")
        title_row.addWidget(self.lbl_title)
        title_row.addStretch()
        title_row.addWidget(self.lbl_pool_badge)
        h_layout.addLayout(title_row)

        self.lbl_sub = QLabel()
        self.lbl_sub.setObjectName("Subtitle")
        h_layout.addWidget(self.lbl_sub)

        src_row = QHBoxLayout()
        self.edit_source = QLineEdit()
        self.edit_source.setReadOnly(True)
        self.btn_browse_src = QPushButton()
        self.btn_browse_src.clicked.connect(self._browse_source)
        self.chk_subfolders = QCheckBox()
        self.chk_subfolders.toggled.connect(self._rescan_raw_pool)
        src_row.addWidget(self.edit_source, stretch=1)
        src_row.addWidget(self.btn_browse_src)
        src_row.addSpacing(8)
        src_row.addWidget(self.chk_subfolders)
        h_layout.addLayout(src_row)

        root.addWidget(header)

        # Splitter: Left input panel (Textarea + Unmatched) | Right Preview Grid + Copy/Cut
        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left Panel
        left_panel = QFrame()
        left_panel.setObjectName("Sidebar")
        left_panel.setMinimumWidth(310)
        left_panel.setMaximumWidth(440)
        l_layout = QVBoxLayout(left_panel)
        l_layout.setContentsMargins(14, 14, 14, 14)
        l_layout.setSpacing(10)

        self.lbl_input = QLabel()
        self.lbl_input.setWordWrap(True)
        l_layout.addWidget(self.lbl_input)

        self.txt_queries = QPlainTextEdit()
        self.txt_queries.setStyleSheet(
            "QPlainTextEdit { background-color: #1A1C21; border: 1px solid #323642; "
            "border-radius: 6px; padding: 8px; color: #ECEFF4; font-family: Consolas, Menlo, monospace; }"
        )
        l_layout.addWidget(self.txt_queries, stretch=2)

        input_btns = QHBoxLayout()
        self.btn_load_txt = QPushButton()
        self.btn_load_txt.clicked.connect(self._load_txt_file)
        self.btn_clear = QPushButton()
        self.btn_clear.clicked.connect(self.txt_queries.clear)
        input_btns.addWidget(self.btn_load_txt)
        input_btns.addWidget(self.btn_clear)
        l_layout.addLayout(input_btns)

        self.btn_match = QPushButton()
        self.btn_match.setObjectName("PrimaryButton")
        self.btn_match.setMinimumHeight(38)
        self.btn_match.clicked.connect(self._run_match)
        l_layout.addWidget(self.btn_match)

        # Unmatched tokens box
        self.lbl_unmatched = QLabel()
        self.lbl_unmatched.setStyleSheet("color: #FCD34D; font-weight: 600;")
        self.lbl_unmatched.setVisible(False)
        l_layout.addWidget(self.lbl_unmatched)

        self.txt_unmatched = QPlainTextEdit()
        self.txt_unmatched.setReadOnly(True)
        self.txt_unmatched.setMaximumHeight(140)
        self.txt_unmatched.setVisible(False)
        self.txt_unmatched.setStyleSheet(
            "QPlainTextEdit { background-color: #241F1A; border: 1px solid #854D0E; "
            "border-radius: 6px; padding: 6px; color: #FDE68A; font-family: Consolas, Menlo, monospace; }"
        )
        l_layout.addWidget(self.txt_unmatched)

        splitter.addWidget(left_panel)

        # Right Panel: Actions Toolbar + Virtualized RAW Preview Grid
        right_panel = QWidget()
        r_layout = QVBoxLayout(right_panel)
        r_layout.setContentsMargins(0, 0, 0, 0)
        r_layout.setSpacing(0)

        act_bar = QFrame()
        act_bar.setObjectName("Toolbar")
        ab_layout = QVBoxLayout(act_bar)
        ab_layout.setContentsMargins(14, 10, 14, 10)
        ab_layout.setSpacing(8)

        row1 = QHBoxLayout()
        self.lbl_match_stats = QLabel()
        self.lbl_match_stats.setObjectName("Badge")
        self.lbl_zoom = QLabel()
        self.lbl_zoom.setObjectName("Subtitle")
        self.slider_card = QSlider(Qt.Orientation.Horizontal)
        self.slider_card.setRange(160, 840)
        self.slider_card.setValue(240)
        self.slider_card.setFixedWidth(130)
        self.slider_card.valueChanged.connect(self._on_card_size_changed)

        row1.addWidget(self.lbl_match_stats)
        row1.addStretch()
        row1.addWidget(self.lbl_zoom)
        row1.addWidget(self.slider_card)
        ab_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self.btn_select_all = QPushButton()
        self.btn_select_all.clicked.connect(lambda: self._set_all_checked(True))
        self.btn_deselect_all = QPushButton()
        self.btn_deselect_all.clicked.connect(lambda: self._set_all_checked(False))

        self.btn_copy_raw = QPushButton()
        self.btn_copy_raw.setObjectName("SuccessButton")
        self.btn_copy_raw.setEnabled(False)
        self.btn_copy_raw.clicked.connect(lambda: self._transfer_selected(FileOperation.COPY))

        self.btn_cut_raw = QPushButton()
        self.btn_cut_raw.setObjectName("PrimaryButton")
        self.btn_cut_raw.setEnabled(False)
        self.btn_cut_raw.clicked.connect(lambda: self._transfer_selected(FileOperation.CUT))

        row2.addWidget(self.btn_select_all)
        row2.addWidget(self.btn_deselect_all)
        row2.addStretch()
        row2.addWidget(self.btn_copy_raw)
        row2.addWidget(self.btn_cut_raw)
        ab_layout.addLayout(row2)

        r_layout.addWidget(act_bar)

        self.model = PhotoListModel(self.thumb_cache, self)
        self.delegate = PhotoCardDelegate(self.thumb_cache, mode="raw", card_width=236, parent=self)
        self.grid = PhotoGridView(self)
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(self.delegate)

        self.delegate.check_toggled.connect(self._on_toggle_check)
        self.delegate.preview_clicked.connect(self._open_lightbox)
        self.grid.space_pressed.connect(self._on_toggle_check)

        for w in (
            self.btn_browse_src, self.chk_subfolders, self.btn_load_txt, self.btn_clear,
            self.btn_match, self.slider_card, self.btn_select_all, self.btn_deselect_all,
            self.btn_copy_raw, self.btn_cut_raw,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        r_layout.addWidget(self.grid, stretch=1)
        splitter.addWidget(right_panel)
        splitter.setStretchFactor(1, 1)

        root.addWidget(splitter, stretch=1)

    def retranslate_ui(self) -> None:
        self.lbl_title.setText(tr("raw_title"))
        self.lbl_sub.setText(tr("raw_sub"))
        self.edit_source.setPlaceholderText(tr("raw_src_placeholder"))
        self.btn_browse_src.setText(tr("raw_btn_src"))
        self.chk_subfolders.setText(tr("raw_chk_sub"))
        self.lbl_pool_badge.setText(tr("raw_found_total", count=len(self._raw_pool)))
        self.lbl_input.setText(tr("raw_input_label"))
        self.txt_queries.setPlaceholderText(tr("raw_input_placeholder"))
        self.btn_load_txt.setText(tr("raw_btn_load_txt"))
        self.btn_clear.setText(tr("raw_btn_clear"))
        self.btn_match.setText(tr("raw_btn_match"))
        self.lbl_zoom.setText(tr("card_size_lbl"))
        self.btn_select_all.setText(tr("btn_select_all"))
        self.btn_deselect_all.setText(tr("btn_deselect_all"))
        self.btn_copy_raw.setText(tr("raw_btn_copy"))
        self.btn_cut_raw.setText(tr("raw_btn_cut"))
        self._refresh_stats()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _browse_source(self) -> None:
        start = str(self._source_dir) if self._source_dir else str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self,
            tr("raw_btn_src"),
            start,
            QFileDialog.Option.ShowDirsOnly,
        )
        if not chosen:
            return
        self._source_dir = Path(chosen)
        self.edit_source.setText(str(self._source_dir))
        self._rescan_raw_pool()

    def _rescan_raw_pool(self) -> None:
        if not self._source_dir:
            return
        self._raw_pool = scan_raw_files(
            self._source_dir, include_subfolders=self.chk_subfolders.isChecked()
        )
        self.lbl_pool_badge.setText(tr("raw_found_total", count=len(self._raw_pool)))
        if self._raw_pool:
            self.lbl_pool_badge.setStyleSheet("color: #86EFAC; border-color: #22C55E;")
        else:
            self.lbl_pool_badge.setStyleSheet("color: #FCA5A5; border-color: #EF4444;")

    def load_filenames_and_match(self, filenames: List[str]) -> None:
        """Receive filenames from Best Photos / All Photos (1-click Send to Raw Pick)."""
        cleaned = [name.strip() for name in filenames if name and name.strip()]
        self.txt_queries.setPlainText("\n".join(cleaned))
        if self._source_dir and cleaned:
            self._run_match()

    def _load_txt_file(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("raw_btn_load_txt"),
            str(self._source_dir or Path.home()),
            "Text Files (*.txt);;All Files (*)",
        )
        if not path:
            return
        try:
            content = Path(path).read_text(encoding="utf-8", errors="ignore")
            self.txt_queries.setPlainText(content)
        except OSError as exc:
            QMessageBox.critical(self, "Error", str(exc))

    def _run_match(self) -> None:
        if not self._source_dir:
            QMessageBox.information(self, "Raw Pick", tr("raw_src_placeholder"))
            return
        if not self._raw_pool:
            self._rescan_raw_pool()

        tokens = parse_query_tokens(self.txt_queries.toPlainText())
        if not tokens:
            QMessageBox.information(self, "Raw Pick", tr("raw_input_label"))
            return

        report = match_raw_files(self._raw_pool, tokens)
        self._unmatched_tokens = report.unmatched_tokens

        items = [
            PhotoItem(path=e.path, checked=True, file_size_bytes=e.size_bytes)
            for e in report.matched_files
        ]
        self.model.set_items(items)

        has_missing = len(self._unmatched_tokens) > 0
        self.lbl_unmatched.setVisible(has_missing)
        self.txt_unmatched.setVisible(has_missing)
        if has_missing:
            self.lbl_unmatched.setText(tr("raw_unmatched_title", count=len(self._unmatched_tokens)))
            self.txt_unmatched.setPlainText("\n".join(self._unmatched_tokens))

        self._refresh_stats()

    def _refresh_stats(self) -> None:
        matched = self.model.rowCount()
        checked = len(self.model.checked_items())
        missing = len(self._unmatched_tokens)
        self.lbl_match_stats.setText(
            tr("raw_match_stats", matched=matched, checked=checked, missing=missing)
        )
        self.btn_copy_raw.setEnabled(checked > 0)
        self.btn_cut_raw.setEnabled(checked > 0)

    def _on_card_size_changed(self, value: int) -> None:
        self.delegate.set_card_width(value)
        self.grid.doItemsLayout()

    def _on_toggle_check(self, row: int) -> None:
        self.model.toggle_check(row)
        self._refresh_stats()

    def _set_all_checked(self, checked: bool) -> None:
        self.model.set_all_checked(checked)
        self._refresh_stats()

    def _transfer_selected(self, operation: FileOperation) -> None:
        checked = self.model.checked_items()
        if not checked:
            return

        dest = QFileDialog.getExistingDirectory(
            self,
            "Chọn hoặc tạo mới thư mục đích cho file RAW",
            str(self._source_dir or Path.home()),
            QFileDialog.Option.ShowDirsOnly,
        )
        if not dest:
            return

        dest_dir = Path(dest)
        paths = [it.path for it in checked]
        op_name = "Copy" if operation == FileOperation.COPY else "Cut (Di chuyển)"

        if operation == FileOperation.CUT:
            ans = QMessageBox.question(
                self,
                "Xác nhận Cut (Di chuyển) file RAW",
                f"Di chuyển {len(paths):,} file RAW sang:\n{dest_dir}?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                return

        dlg = TaskProgressDialog(
            title=f"Raw Pick — {op_name}",
            subtitle=f"Đang {op_name} {len(paths):,} file RAW...",
            task_fn=lambda prog, cancel: transfer_raw_files(
                paths, dest_dir, operation, progress_cb=prog, cancel_check=cancel
            ),
            parent=self,
        )
        dlg.run_and_wait()
        if dlg.error_message:
            QMessageBox.critical(self, "Lỗi", dlg.error_message)
            return

        transferred, errors = dlg.task_result or ([], [])
        if operation == FileOperation.CUT and transferred:
            # Remove moved files from current grid & pool
            moved_set = set(paths[:len(transferred)])
            self.model.remove_paths(moved_set)
            self._rescan_raw_pool()
            self._refresh_stats()

        msg = f"Đã {op_name} thành công {len(transferred):,} file RAW vào:\n{dest_dir}"
        if errors:
            msg += f"\n(Có {len(errors):,} file gặp lỗi)"
        QMessageBox.information(self, "Raw Pick", msg)

    def _open_lightbox(self, row: int) -> None:
        items = self.model.items()
        if not items or not (0 <= row < len(items)):
            return
        viewer = LightboxViewer(
            items=items,
            start_index=row,
            mode="best",
            on_toggle_check=self._on_toggle_check,
            parent=self,
        )
        viewer.exec()
        self._refresh_stats()
