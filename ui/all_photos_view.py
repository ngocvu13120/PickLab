"""
All Photos View ("Tất Cả Ảnh"):
Displays every JPEG in the working folder (before & after AI analysis) with real-time
2-way status synchronization across All Photos, Bad Photos, and Best Photos.

Shortcuts (Grid & Lightbox):
- Space       : Tick / Untick
- 1 / P       : Toggle Best Photo (Ảnh Đẹp)
- 2 / X       : Toggle Bad Photo (Ảnh Hỏng)
- 0           : Reset to Normal (Bình thường)
- Del / Bksp  : Safe Trash (send2trash) + TXT log
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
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

from core.file_manager import trash_photos
from core.i18n import tr
from core.models import PhotoItem
from core.state_manager import STATUS_BAD, STATUS_GOOD, STATUS_NORMAL
from core.thumbnail_cache import ThumbnailCache
from ui.lightbox_viewer import LightboxViewer
from ui.photo_grid import PhotoCardDelegate, PhotoGridView, PhotoListModel


class AllPhotosView(QWidget):
    """Full working-folder browser with instant filter/sort, manual curation, and Raw Pick send."""

    filter_sort_changed = Signal(str, str)  # (filter_mode, sort_mode)
    set_status_requested = Signal(list, str)  # (list[Path], 'good' | 'bad' | 'normal')
    toggle_status_requested = Signal(Path, str)  # (Path, 'good' | 'bad')
    check_changed = Signal(Path, bool)
    checks_batch_changed = Signal(list, bool)  # (list[Path], bool)
    photos_deleted = Signal(list)  # list[Path]
    send_to_raw_pick_requested = Signal(list)  # list[str] filenames (empty -> fallback to all Best)
    reanalyze_requested = Signal()

    def __init__(self, thumb_cache: ThumbnailCache, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.thumb_cache = thumb_cache
        self._working_dir: Optional[Path] = None
        self._total_pool: int = 0
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        toolbar = QFrame()
        toolbar.setObjectName("Toolbar")
        tb_outer = QVBoxLayout(toolbar)
        tb_outer.setContentsMargins(16, 12, 16, 12)
        tb_outer.setSpacing(10)

        # Row 1: Title, Stats, Quick Filter, Sort, Card Size, Re-analyze
        row1 = QHBoxLayout()
        row1.setSpacing(10)

        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("SectionHeader")
        self.lbl_stats = QLabel()
        self.lbl_stats.setObjectName("Badge")

        self.combo_filter = QComboBox()
        self.combo_filter.addItem("", "all")
        self.combo_filter.addItem("", "normal")
        self.combo_filter.addItem("", "good")
        self.combo_filter.addItem("", "bad")
        self.combo_filter.addItem("", "checked")
        self.combo_filter.currentIndexChanged.connect(self._on_filter_sort_changed)

        self.combo_sort = QComboBox()
        self.combo_sort.addItem("", "name_time")
        self.combo_sort.addItem("", "aesthetic_desc")
        self.combo_sort.addItem("", "badness_desc")
        self.combo_sort.currentIndexChanged.connect(self._on_filter_sort_changed)

        self.lbl_zoom = QLabel()
        self.lbl_zoom.setObjectName("Subtitle")
        self.slider_card = QSlider(Qt.Orientation.Horizontal)
        self.slider_card.setRange(160, 840)
        self.slider_card.setValue(240)
        self.slider_card.setFixedWidth(130)
        self.slider_card.valueChanged.connect(self._on_card_size_changed)

        self.btn_reanalyze = QPushButton()
        self.btn_reanalyze.clicked.connect(self.reanalyze_requested.emit)

        row1.addWidget(self.lbl_title)
        row1.addWidget(self.lbl_stats)
        row1.addWidget(self.combo_filter)
        row1.addWidget(self.combo_sort)
        row1.addStretch()
        row1.addWidget(self.lbl_zoom)
        row1.addWidget(self.slider_card)
        row1.addSpacing(8)
        row1.addWidget(self.btn_reanalyze)
        tb_outer.addLayout(row1)

        # Row 2: Batch Curation & Safe Delete & Send to Raw Pick
        row2 = QHBoxLayout()
        row2.setSpacing(8)

        self.btn_select_all = QPushButton()
        self.btn_select_all.clicked.connect(lambda: self._set_all_checked(True))
        self.btn_deselect_all = QPushButton()
        self.btn_deselect_all.clicked.connect(lambda: self._set_all_checked(False))

        self.btn_mark_good = QPushButton()
        self.btn_mark_good.setObjectName("SuccessButton")
        self.btn_mark_good.clicked.connect(lambda: self._apply_status_to_selection(STATUS_GOOD))

        self.btn_mark_bad = QPushButton()
        self.btn_mark_bad.setObjectName("DangerButton")
        self.btn_mark_bad.clicked.connect(lambda: self._apply_status_to_selection(STATUS_BAD))

        self.btn_mark_normal = QPushButton()
        self.btn_mark_normal.clicked.connect(lambda: self._apply_status_to_selection(STATUS_NORMAL))

        self.btn_delete_checked = QPushButton()
        self.btn_delete_checked.setObjectName("DangerButton")
        self.btn_delete_checked.clicked.connect(self._delete_checked)

        self.btn_send_raw = QPushButton()
        self.btn_send_raw.setObjectName("PrimaryButton")
        self.btn_send_raw.clicked.connect(self._send_to_raw_pick)

        row2.addWidget(self.btn_select_all)
        row2.addWidget(self.btn_deselect_all)
        row2.addSpacing(6)
        row2.addWidget(self.btn_mark_good)
        row2.addWidget(self.btn_mark_bad)
        row2.addWidget(self.btn_mark_normal)
        row2.addStretch()
        row2.addWidget(self.btn_delete_checked)
        row2.addWidget(self.btn_send_raw)
        tb_outer.addLayout(row2)

        root.addWidget(toolbar)

        # Virtualized Photo Grid (mode="all")
        self.model = PhotoListModel(self.thumb_cache, self)
        self.delegate = PhotoCardDelegate(self.thumb_cache, mode="all", card_width=240, parent=self)
        self.grid = PhotoGridView(self)
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(self.delegate)

        self.delegate.check_toggled.connect(self._on_toggle_check)
        self.delegate.mark_good_clicked.connect(lambda row: self._toggle_row_status(row, STATUS_GOOD))
        self.delegate.mark_bad_clicked.connect(lambda row: self._toggle_row_status(row, STATUS_BAD))
        self.delegate.preview_clicked.connect(self._open_lightbox)
        self.grid.space_pressed.connect(self._on_toggle_check)
        self.grid.delete_pressed.connect(self.handle_delete_shortcut)

        # Zero focus-stealing on every toolbar control
        for w in (
            self.combo_filter, self.combo_sort, self.slider_card, self.btn_reanalyze,
            self.btn_select_all, self.btn_deselect_all, self.btn_mark_good, self.btn_mark_bad,
            self.btn_mark_normal, self.btn_delete_checked, self.btn_send_raw,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        root.addWidget(self.grid, stretch=1)
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.lbl_title.setText(tr("all_title"))
        self.combo_filter.setItemText(0, tr("all_filter_all"))
        self.combo_filter.setItemText(1, tr("all_filter_normal"))
        self.combo_filter.setItemText(2, tr("all_filter_good"))
        self.combo_filter.setItemText(3, tr("all_filter_bad"))
        self.combo_filter.setItemText(4, tr("all_filter_checked"))

        self.combo_sort.setItemText(0, tr("all_sort_name_time"))
        self.combo_sort.setItemText(1, tr("all_sort_aesthetic"))
        self.combo_sort.setItemText(2, tr("all_sort_badness"))

        self.lbl_zoom.setText(tr("card_size_lbl"))
        self.btn_reanalyze.setText(tr("btn_reanalyze"))
        self.btn_select_all.setText(tr("btn_select_all"))
        self.btn_deselect_all.setText(tr("btn_deselect_all"))
        self.btn_mark_good.setText(tr("btn_mark_good"))
        self.btn_mark_bad.setText(tr("btn_mark_bad"))
        self.btn_mark_normal.setText(tr("btn_mark_normal"))
        self.btn_delete_checked.setText(tr("btn_delete_checked"))
        self.btn_send_raw.setText(tr("btn_send_raw_pick"))
        self._refresh_stats()
        self.grid.viewport().update()

    # ------------------------------------------------------------------
    # Data & Filter / Sort Accessors
    # ------------------------------------------------------------------
    def current_filter(self) -> str:
        return str(self.combo_filter.currentData() or "all")

    def current_sort(self) -> str:
        return str(self.combo_sort.currentData() or "name_time")

    def set_data(self, working_dir: Path, items: List[PhotoItem], total_pool: int) -> None:
        self._working_dir = working_dir
        self._total_pool = total_pool

        # Preserve scroll position & currently highlighted photo when syncing
        cur_idx = self.grid.currentIndex()
        prev_path = None
        if cur_idx.isValid():
            prev_item = self.model.item_at(cur_idx.row())
            if prev_item is not None:
                prev_path = prev_item.path
        vscroll = self.grid.verticalScrollBar().value()

        self.model.set_items(items)

        if prev_path is not None:
            for r, it in enumerate(items):
                if it.path == prev_path:
                    self.grid.setCurrentIndex(self.model.index(r, 0))
                    break
        elif items:
            self.grid.setCurrentIndex(self.model.index(0, 0))
        self.grid.verticalScrollBar().setValue(vscroll)

        self._refresh_stats()

    def _refresh_stats(self) -> None:
        shown = self.model.rowCount()
        checked = len(self.model.checked_items())
        self.lbl_stats.setText(
            tr("all_stats", shown=shown, total=self._total_pool, checked=checked)
        )
        has_any = shown > 0
        self.btn_mark_good.setEnabled(has_any)
        self.btn_mark_bad.setEnabled(has_any)
        self.btn_mark_normal.setEnabled(has_any)
        self.btn_delete_checked.setEnabled(checked > 0)
        self.btn_send_raw.setEnabled(self._total_pool > 0)

    def _on_filter_sort_changed(self, _idx: int) -> None:
        self.filter_sort_changed.emit(self.current_filter(), self.current_sort())
        self.grid.setFocus()

    def _on_card_size_changed(self, value: int) -> None:
        self.delegate.set_card_width(value)
        self.grid.doItemsLayout()

    # ------------------------------------------------------------------
    # Selection, Status Shortcuts & Actions
    # ------------------------------------------------------------------
    def _target_paths(self) -> List[Path]:
        checked = self.model.checked_items()
        if checked:
            return [it.path for it in checked]
        idx = self.grid.currentIndex()
        if idx.isValid():
            it = self.model.item_at(idx.row())
            if it is not None:
                return [it.path]
        return []

    def _on_toggle_check(self, row: int) -> None:
        item = self.model.item_at(row)
        if item is None:
            return
        self.model.toggle_check(row)
        self.check_changed.emit(item.path, item.checked)
        self._refresh_stats()

    def _set_all_checked(self, checked: bool) -> None:
        items = self.model.items()
        if not items:
            return
        self.model.set_all_checked(checked)
        self.checks_batch_changed.emit([it.path for it in items], checked)
        self._refresh_stats()

    def _apply_status_to_selection(self, target_status: str) -> None:
        paths = self._target_paths()
        if not paths:
            return
        self.set_status_requested.emit(paths, target_status)

    def _toggle_row_status(self, row: int, target_status: str) -> Optional[str]:
        item = self.model.item_at(row)
        if item is None:
            return None
        new_status = STATUS_NORMAL if item.status == target_status else target_status
        item.status = new_status
        item.manual_override = True
        self.model.notify_row_changed(row)
        self.toggle_status_requested.emit(item.path, target_status)
        return new_status

    def _reset_row_normal(self, row: int) -> None:
        item = self.model.item_at(row)
        if item is None:
            return
        item.status = STATUS_NORMAL
        item.manual_override = True
        self.model.notify_row_changed(row)
        self.set_status_requested.emit([item.path], STATUS_NORMAL)

    def handle_space_shortcut(self) -> None:
        idx = self.grid.currentIndex()
        row = idx.row() if idx.isValid() else (0 if self.model.rowCount() > 0 else -1)
        if row >= 0:
            self._on_toggle_check(row)

    def handle_status_shortcut(self, action: str) -> None:
        """Handle 1/P (toggle_good), 2/X (toggle_bad), 0 (reset_normal)."""
        checked = self.model.checked_items()
        if checked:
            paths = [it.path for it in checked]
            if action == "toggle_good":
                all_good = all(it.status == STATUS_GOOD for it in checked)
                self.set_status_requested.emit(paths, STATUS_NORMAL if all_good else STATUS_GOOD)
            elif action == "toggle_bad":
                all_bad = all(it.status == STATUS_BAD for it in checked)
                self.set_status_requested.emit(paths, STATUS_NORMAL if all_bad else STATUS_BAD)
            elif action == "reset_normal":
                self.set_status_requested.emit(paths, STATUS_NORMAL)
            return

        idx = self.grid.currentIndex()
        row = idx.row() if idx.isValid() else (0 if self.model.rowCount() > 0 else -1)
        if row < 0:
            return
        if action == "toggle_good":
            self._toggle_row_status(row, STATUS_GOOD)
        elif action == "toggle_bad":
            self._toggle_row_status(row, STATUS_BAD)
        elif action == "reset_normal":
            self._reset_row_normal(row)

    def _delete_items(self, items: List[PhotoItem], title: str, message: str) -> bool:
        if not items or self._working_dir is None:
            return False
        ans = QMessageBox.question(
            self,
            title,
            message,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return False

        reasons_map = {
            it.filename: (", ".join(r.value for r in it.analysis.bad_reasons) if it.analysis else "")
            for it in items
        }
        paths = [it.path for it in items]
        deleted, errors, _log_path = trash_photos(paths, self._working_dir, reasons_map=reasons_map)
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

    def handle_delete_shortcut(self, row: int = -1) -> None:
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

    def _send_to_raw_pick(self) -> None:
        checked = self.model.checked_items()
        filenames = [it.filename for it in checked]
        # Empty list tells MainWindow to fall back to all Best Photos
        self.send_to_raw_pick_requested.emit(filenames)

    def _open_lightbox(self, row: int) -> None:
        viewer_items = list(self.model.items())
        if not viewer_items or not (0 <= row < len(viewer_items)):
            return

        def _lb_toggle_check(idx: int) -> None:
            if 0 <= idx < len(viewer_items):
                it = viewer_items[idx]
                it.checked = not it.checked
                self.check_changed.emit(it.path, it.checked)

        def _lb_toggle_status(idx: int, target_status: str) -> Optional[str]:
            if 0 <= idx < len(viewer_items):
                it = viewer_items[idx]
                new_status = STATUS_NORMAL if it.status == target_status else target_status
                it.status = new_status
                it.manual_override = True
                self.toggle_status_requested.emit(it.path, target_status)
                return new_status
            return None

        def _lb_reset_normal(idx: int) -> None:
            if 0 <= idx < len(viewer_items):
                it = viewer_items[idx]
                it.status = STATUS_NORMAL
                it.manual_override = True
                self.set_status_requested.emit([it.path], STATUS_NORMAL)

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
            mode="all",
            on_toggle_check=_lb_toggle_check,
            on_delete_item=_lb_delete,
            on_toggle_status=_lb_toggle_status,
            on_reset_normal=_lb_reset_normal,
            parent=self,
        )
        viewer.exec()
        self.grid.viewport().update()
        self._refresh_stats()
