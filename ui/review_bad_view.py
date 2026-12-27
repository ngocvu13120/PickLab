"""Step 3: Review & Handle Bad Photos View (Grid, Lightbox, Keep/Delete, Batch Tick, Safe Trash + TXT Log)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.file_manager import DeletionLogger, trash_photos
from core.i18n import tr
from core.models import AnalysisResult, PhotoItem
from core.thumbnail_cache import ThumbnailCache
from ui.lightbox_viewer import LightboxViewer
from ui.photo_grid import PhotoCardDelegate, PhotoGridView, PhotoListModel


def _open_file_in_os(path: Path) -> None:
    """Open a file with the OS default application (Windows / macOS / Linux)."""
    if sys.platform == "win32":
        os.startfile(str(path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


class ReviewBadView(QWidget):
    """
    Step 3 UI:
    - Displays grid of flagged Bad Photos with reason tags
    - Adjustable max % slider (default <= 10%)
    - Inline Keep / Delete per card
    - Checkbox batch selection + Select All / Deselect All + Delete Checked / Keep Checked
    - "Xóa tất cả" with confirmation
    - Safe Trash deletion + automatic append to log_xoa_anh_YYYYMMDD.txt + quick Open Log button
    """

    max_ratio_changed = Signal(float)
    prioritize_eyes_changed = Signal(bool)
    severity_filter_changed = Signal(str)  # "all" | "severe" | "minor" | category
    request_vlm_verify = Signal()
    check_changed = Signal(Path, bool)
    checks_batch_changed = Signal(list, bool)
    photos_deleted = Signal(list)  # list[Path]
    photos_kept = Signal(list)     # list[Path]

    def __init__(self, thumb_cache: ThumbnailCache, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.thumb_cache = thumb_cache
        self._working_dir: Optional[Path] = None
        self._last_log_path: Optional[Path] = None
        self._total_analyzed: int = 0

        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top Toolbar
        toolbar = QFrame()
        toolbar.setObjectName("Toolbar")
        tb_outer = QVBoxLayout(toolbar)
        tb_outer.setContentsMargins(16, 12, 16, 12)
        tb_outer.setSpacing(10)

        # Row 1: Title, Stats, Max % Slider, Thumbnail size
        row1 = QHBoxLayout()
        row1.setSpacing(12)

        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("SectionHeader")
        self.lbl_stats = QLabel()
        self.lbl_stats.setObjectName("Badge")

        self.lbl_ratio = QLabel()
        self.lbl_ratio.setObjectName("Subtitle")
        self.slider_ratio = QSlider(Qt.Orientation.Horizontal)
        self.slider_ratio.setRange(0, 95)   # 0% to 95%, default 10% (linked: Max Best = 100% - Bad%)
        self.slider_ratio.setValue(10)
        self.slider_ratio.setFixedWidth(130)
        self.lbl_ratio_val = QLabel("10%")
        self.lbl_ratio_val.setFixedWidth(40)
        self.slider_ratio.valueChanged.connect(self._on_ratio_slider)

        self.lbl_zoom = QLabel()
        self.lbl_zoom.setObjectName("Subtitle")
        self.slider_card = QSlider(Qt.Orientation.Horizontal)
        self.slider_card.setRange(160, 840)
        self.slider_card.setValue(240)
        self.slider_card.setFixedWidth(130)
        self.slider_card.valueChanged.connect(self._on_card_size_changed)

        # 7-Item Structured Defect Filter Dropdown (never steals keyboard focus)
        self.combo_severity = QComboBox()
        self.combo_severity.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.combo_severity.addItem("Tất cả", "all")
        self.combo_severity.addItem("Chỉ Lỗi nặng", "severe")
        self.combo_severity.addItem("Lỗi nhẹ", "minor")
        self.combo_severity.addItem("Chỉ lỗi nhắm mắt", "closed_eye")
        self.combo_severity.addItem("Chỉ lỗi liếc mắt", "gaze")
        self.combo_severity.addItem("Chỉ lỗi phơi sáng", "exposure")
        self.combo_severity.addItem("Chỉ lỗi out nét", "blur")
        self.combo_severity.currentIndexChanged.connect(self._on_filter_changed)

        row1.addWidget(self.lbl_title)
        row1.addWidget(self.lbl_stats)
        row1.addWidget(self.combo_severity)
        row1.addStretch()
        row1.addWidget(self.lbl_ratio)
        row1.addWidget(self.slider_ratio)
        row1.addWidget(self.lbl_ratio_val)
        row1.addSpacing(12)
        row1.addWidget(self.lbl_zoom)
        row1.addWidget(self.slider_card)
        tb_outer.addLayout(row1)

        # Row 1b: Eye-defect priority checkbox (default ON)
        self.chk_prioritize_eyes = QCheckBox()
        self.chk_prioritize_eyes.setChecked(True)
        self.chk_prioritize_eyes.toggled.connect(self.prioritize_eyes_changed.emit)
        tb_outer.addWidget(self.chk_prioritize_eyes)

        # Row 2: Batch Actions + Delete All + Open Log
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self.btn_select_all = QPushButton()
        self.btn_select_all.clicked.connect(lambda: self._set_all_checked(True))
        self.btn_deselect_all = QPushButton()
        self.btn_deselect_all.clicked.connect(lambda: self._set_all_checked(False))

        self.btn_keep_checked = QPushButton()
        self.btn_keep_checked.clicked.connect(self._keep_checked)

        self.btn_delete_checked = QPushButton()
        self.btn_delete_checked.setObjectName("DangerButton")
        self.btn_delete_checked.clicked.connect(self._delete_checked)

        self.btn_delete_all = QPushButton()
        self.btn_delete_all.setObjectName("DangerButton")
        self.btn_delete_all.clicked.connect(self._delete_all)

        self.btn_open_log = QPushButton()
        self.btn_open_log.clicked.connect(self._open_log_file)

        self.btn_vlm_verify = QPushButton()
        self.btn_vlm_verify.setEnabled(False)
        self.btn_vlm_verify.setToolTip(tr("vlm_locked_note"))

        row2.addWidget(self.btn_select_all)
        row2.addWidget(self.btn_deselect_all)
        row2.addSpacing(8)
        row2.addWidget(self.btn_keep_checked)
        row2.addWidget(self.btn_delete_checked)
        row2.addStretch()
        row2.addWidget(self.btn_vlm_verify)
        row2.addWidget(self.btn_open_log)
        row2.addWidget(self.btn_delete_all)
        tb_outer.addLayout(row2)

        root.addWidget(toolbar)

        # Virtualized Photo Grid
        self.model = PhotoListModel(self.thumb_cache, self)
        self.delegate = PhotoCardDelegate(self.thumb_cache, mode="bad", card_width=236, parent=self)
        self.grid = PhotoGridView(self)
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(self.delegate)

        self.delegate.check_toggled.connect(self._on_toggle_check)
        self.delegate.keep_clicked.connect(self._keep_single)
        self.delegate.delete_clicked.connect(self._delete_single)
        self.delegate.preview_clicked.connect(self._open_lightbox)
        self.grid.space_pressed.connect(self._on_toggle_check)
        self.grid.delete_pressed.connect(self.handle_delete_shortcut)

        # Prevent toolbar buttons/sliders/checkboxes from stealing Space/Arrow/Del focus!
        for w in (
            self.slider_ratio, self.slider_card, self.chk_prioritize_eyes,
            self.btn_select_all, self.btn_deselect_all, self.btn_keep_checked,
            self.btn_delete_checked, self.btn_delete_all, self.btn_open_log,
            self.btn_vlm_verify, self.combo_severity,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        root.addWidget(self.grid, stretch=1)
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.lbl_title.setText(tr("bad_title"))
        self.lbl_ratio.setText(tr("bad_limit_lbl"))
        self.lbl_zoom.setText(tr("card_size_lbl"))
        self.chk_prioritize_eyes.setText(tr("bad_prioritize_eyes"))
        self.combo_severity.setItemText(0, tr("filter_all"))
        self.combo_severity.setItemText(1, tr("filter_severe"))
        self.combo_severity.setItemText(2, tr("filter_minor"))
        self.combo_severity.setItemText(3, tr("filter_closed_eye"))
        self.combo_severity.setItemText(4, tr("filter_gaze"))
        self.combo_severity.setItemText(5, tr("filter_exposure"))
        self.combo_severity.setItemText(6, tr("filter_blur"))
        self.btn_select_all.setText(tr("btn_select_all"))
        self.btn_deselect_all.setText(tr("btn_deselect_all"))
        self.btn_keep_checked.setText(tr("btn_keep_checked"))
        self.btn_delete_checked.setText(tr("btn_delete_checked"))
        self.btn_delete_all.setText(tr("btn_delete_all"))
        self.btn_open_log.setText(tr("btn_open_log"))
        self.btn_vlm_verify.setText(tr("btn_vlm_verify"))
        self._refresh_stats()
        self.grid.viewport().update()

    def handle_space_shortcut(self) -> None:
        idx = self.grid.currentIndex()
        row = idx.row() if idx.isValid() else (0 if self.model.rowCount() > 0 else -1)
        if row >= 0:
            self._on_toggle_check(row)

    def handle_delete_shortcut(self, row: int = -1) -> None:
        """Delete key / Backspace: trash checked items, or currently selected photo if none checked."""
        checked = self.model.checked_items()
        if checked:
            self._delete_checked()
            return
        if row < 0:
            idx = self.grid.currentIndex()
            row = idx.row() if idx.isValid() else -1
        if 0 <= row < self.model.rowCount():
            if self._delete_single(row):
                next_row = min(row, self.model.rowCount() - 1)
                if next_row >= 0:
                    self.grid.setCurrentIndex(self.model.index(next_row, 0))

    # ------------------------------------------------------------------
    # Data binding
    # ------------------------------------------------------------------
    def set_bad_ratio_value(self, pct: int) -> None:
        pct_clamped = max(0, min(95, int(pct)))
        self.slider_ratio.blockSignals(True)
        self.slider_ratio.setValue(pct_clamped)
        self.slider_ratio.blockSignals(False)
        self.lbl_ratio_val.setText(f"{pct_clamped}%")

    def set_prioritize_eyes_value(self, enabled: bool) -> None:
        self.chk_prioritize_eyes.blockSignals(True)
        self.chk_prioritize_eyes.setChecked(bool(enabled))
        self.chk_prioritize_eyes.blockSignals(False)

    def set_data(self, working_dir: Path, bad_items: List[PhotoItem], total_analyzed: int) -> None:
        self._working_dir = working_dir
        self._total_analyzed = total_analyzed
        self.model.set_items(bad_items)
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        count = self.model.rowCount()
        checked = len(self.model.checked_items())
        pct = (count / self._total_analyzed * 100.0) if self._total_analyzed > 0 else 0.0
        self.lbl_stats.setText(tr("bad_stats", count=count, pct=pct, checked=checked))
        has_items = count > 0
        self.btn_delete_all.setEnabled(has_items)
        self.btn_delete_checked.setEnabled(checked > 0)
        self.btn_keep_checked.setEnabled(checked > 0)

    def _on_ratio_slider(self, value: int) -> None:
        self.lbl_ratio_val.setText(f"{value}%")
        self.max_ratio_changed.emit(value / 100.0)

    def _on_card_size_changed(self, value: int) -> None:
        self.delegate.set_card_width(value)
        self.grid.doItemsLayout()

    def _on_toggle_check(self, row: int) -> None:
        item = self.model.item_at(row)
        if item is None:
            return
        self.model.toggle_check(row)
        self.check_changed.emit(item.path, item.checked)
        self._refresh_stats()

    def _set_all_checked(self, checked: bool) -> None:
        items = self.model.items()
        self.model.set_all_checked(checked)
        if items:
            self.checks_batch_changed.emit([it.path for it in items], checked)
        self._refresh_stats()

    # ------------------------------------------------------------------
    # Keep & Safe Trash Delete
    # ------------------------------------------------------------------
    def _keep_single(self, row: int) -> bool:
        item = self.model.item_at(row)
        if item is None:
            return False
        self.model.remove_paths({item.path})
        self.photos_kept.emit([item.path])
        self._refresh_stats()
        return True

    def _keep_checked(self) -> None:
        checked = self.model.checked_items()
        if not checked:
            return
        paths = [it.path for it in checked]
        self.model.remove_paths(set(paths))
        self.photos_kept.emit(paths)
        self._refresh_stats()

    def _delete_items(self, items: List[PhotoItem], confirm_title: str, confirm_msg: str) -> bool:
        if not items or self._working_dir is None:
            return False

        ans = QMessageBox.question(
            self,
            confirm_title,
            confirm_msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return False

        reasons_map = {
            it.filename: (", ".join(r.value for r in it.analysis.bad_reasons) if it.analysis else "")
            for it in items
        }
        paths = [it.path for it in items]

        deleted, errors, log_path = trash_photos(paths, self._working_dir, reasons_map=reasons_map)
        if log_path:
            self._last_log_path = log_path

        if deleted:
            self.model.remove_paths(set(deleted))
            self.photos_deleted.emit(deleted)
            self._refresh_stats()

        if errors:
            err_lines = "\n".join(f"• {p.name}: {msg}" for p, msg in errors[:8])
            QMessageBox.warning(
                self,
                "Một số file không thể chuyển vào Thùng rác",
                f"Đã chuyển vào Thùng rác: {len(deleted):,} ảnh.\nLỗi ({len(errors):,}):\n{err_lines}",
            )
        return len(deleted) > 0

    def _delete_single(self, row: int) -> bool:
        item = self.model.item_at(row)
        if item is None:
            return False
        return self._delete_items(
            [item],
            "Xác nhận chuyển vào Thùng rác",
            f"Chuyển ảnh '{item.filename}' vào Thùng rác (Recycle Bin / Trash)?\n"
            "Tên file sẽ được ghi vào file log_xoa_anh_YYYYMMDD.txt.",
        )

    def _delete_checked(self) -> None:
        checked = self.model.checked_items()
        if not checked:
            return
        self._delete_items(
            checked,
            "Xóa các ảnh đã tick",
            f"Chuyển {len(checked):,} ảnh đã tick vào Thùng rác (Recycle Bin / Trash)?\n"
            "Toàn bộ tên file đã xóa sẽ được tự động ghi vào file log TXT.",
        )

    def _on_filter_changed(self, _idx: int) -> None:
        self.severity_filter_changed.emit(self.combo_severity.currentData() or "all")
        self.grid.setFocus()

    def _delete_all(self) -> None:
        all_items = list(self.model.items())
        if not all_items:
            return
        filter_label = self.combo_severity.currentText()
        self._delete_items(
            all_items,
            f"Xác nhận Xóa TẤT CẢ ({filter_label})",
            f"Bạn có chắc chắn muốn chuyển toàn bộ {len(all_items):,} ảnh đang hiển thị "
            f"trong bộ lọc [{filter_label}] vào Thùng rác (Recycle Bin / Trash)?\n\n"
            "Các ảnh thuộc nhóm lỗi khác đang bị ẩn sẽ KHÔNG bị ảnh hưởng.\n"
            "Toàn bộ tên file đã xóa sẽ được ghi vào file log TXT.",
        )

    def _open_log_file(self) -> None:
        if self._working_dir is None:
            return
        log_path = self._last_log_path or DeletionLogger(self._working_dir).log_file_path
        if not log_path.exists():
            QMessageBox.information(
                self,
                "Chưa có file Log xóa",
                f"Chưa có ảnh nào bị xóa trong hôm nay.\nFile log sẽ được tạo tự động tại:\n{log_path}",
            )
            return
        try:
            _open_file_in_os(log_path)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.information(self, "Đường dẫn file Log", f"File log tại:\n{log_path}\n({exc})")

    def _open_lightbox(self, row: int) -> None:
        viewer_items = list(self.model.items())
        if not viewer_items or not (0 <= row < len(viewer_items)):
            return

        def _lb_toggle_check(idx: int) -> None:
            if 0 <= idx < len(viewer_items):
                it = viewer_items[idx]
                it.checked = not it.checked
                self.check_changed.emit(it.path, it.checked)

        def _lb_keep(idx: int) -> bool:
            if 0 <= idx < len(viewer_items):
                it = viewer_items[idx]
                self.model.remove_paths({it.path})
                self.photos_kept.emit([it.path])
                self._refresh_stats()
                return True
            return False

        def _lb_delete(idx: int) -> bool:
            if 0 <= idx < len(viewer_items):
                it = viewer_items[idx]
                return self._delete_items(
                    [it],
                    "Xác nhận chuyển vào Thùng rác",
                    f"Chuyển ảnh '{it.filename}' vào Thùng rác (Recycle Bin / Trash)?\n"
                    "Tên file sẽ được ghi vào file log_xoa_anh_YYYYMMDD.txt.",
                )
            return False

        viewer = LightboxViewer(
            items=viewer_items,
            start_index=row,
            mode="bad",
            on_toggle_check=_lb_toggle_check,
            on_keep_item=_lb_keep,
            on_delete_item=_lb_delete,
            parent=self,
        )
        viewer.exec()
        self.grid.viewport().update()
        self._refresh_stats()
