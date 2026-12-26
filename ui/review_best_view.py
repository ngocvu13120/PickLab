"""Step 4: Review & Export Best Photos View (Top 3% - 6%, Lightbox, Spacebar Tick, Export TXT)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.file_manager import export_filenames_txt, trash_photos
from core.i18n import tr
from core.models import AnalysisResult, PhotoItem
from core.thumbnail_cache import ThumbnailCache
from ui.lightbox_viewer import LightboxViewer
from ui.photo_grid import PhotoCardDelegate, PhotoGridView, PhotoListModel


class ReviewBestView(QWidget):
    """
    Step 4 UI:
    - Displays grid of top 3% - 6% aesthetic photos with scores & highlight tags
    - Slider to tune percentage between 3.0% and 6.0% (default 4.5%)
    - Checkbox on every photo + Select All / Deselect All + Spacebar quick tick
    - Lightbox viewer at 100% zoom
    - "Xuất tên ảnh ra TXT" with option to include or strip file extension (.jpg/.jpeg)
    """

    best_ratio_changed = Signal(float)
    request_vlm_verify = Signal()
    photos_deleted = Signal(list)  # list[Path]

    def __init__(self, thumb_cache: ThumbnailCache, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.thumb_cache = thumb_cache
        self._working_dir: Optional[Path] = None
        self._total_analyzed: int = 0
        self._vetoed_count: int = 0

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

        # Row 1: Title, Stats, Ratio 3% - 6% slider, Card size
        row1 = QHBoxLayout()
        row1.setSpacing(12)

        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("SectionHeader")
        self.lbl_stats = QLabel()
        self.lbl_stats.setObjectName("Badge")

        self.lbl_ratio = QLabel()
        self.lbl_ratio.setObjectName("Subtitle")
        self.slider_ratio = QSlider(Qt.Orientation.Horizontal)
        self.slider_ratio.setRange(5, 100)  # 5% to 100% of eligible photos
        self.slider_ratio.setValue(15)      # default 15%
        self.slider_ratio.setFixedWidth(150)
        self.lbl_ratio_val = QLabel("15%")
        self.lbl_ratio_val.setFixedWidth(44)
        self.slider_ratio.valueChanged.connect(self._on_ratio_slider)

        self.lbl_zoom = QLabel()
        self.lbl_zoom.setObjectName("Subtitle")
        self.slider_card = QSlider(Qt.Orientation.Horizontal)
        self.slider_card.setRange(160, 840)
        self.slider_card.setValue(240)
        self.slider_card.setFixedWidth(130)
        self.slider_card.valueChanged.connect(self._on_card_size_changed)

        row1.addWidget(self.lbl_title)
        row1.addWidget(self.lbl_stats)
        row1.addStretch()
        row1.addWidget(self.lbl_ratio)
        row1.addWidget(self.slider_ratio)
        row1.addWidget(self.lbl_ratio_val)
        row1.addSpacing(12)
        row1.addWidget(self.lbl_zoom)
        row1.addWidget(self.slider_card)
        tb_outer.addLayout(row1)

        # Row 2: Select All / None, Extension option, Export TXT
        row2 = QHBoxLayout()
        row2.setSpacing(10)

        self.btn_select_all = QPushButton()
        self.btn_select_all.clicked.connect(lambda: self._set_all_checked(True))
        self.btn_deselect_all = QPushButton()
        self.btn_deselect_all.clicked.connect(lambda: self._set_all_checked(False))

        self.lbl_hint = QLabel()
        self.lbl_hint.setObjectName("Subtitle")

        self.chk_include_ext = QCheckBox()
        self.chk_include_ext.setChecked(True)

        self.btn_vlm_verify = QPushButton()
        self.btn_vlm_verify.setEnabled(False)
        self.btn_vlm_verify.setToolTip(tr("vlm_locked_note"))

        self.btn_export_txt = QPushButton()
        self.btn_export_txt.setObjectName("SuccessButton")
        self.btn_export_txt.setMinimumHeight(34)
        self.btn_export_txt.clicked.connect(self._export_txt)

        row2.addWidget(self.btn_select_all)
        row2.addWidget(self.btn_deselect_all)
        row2.addSpacing(8)
        row2.addWidget(self.lbl_hint)
        row2.addStretch()
        row2.addWidget(self.btn_vlm_verify)
        row2.addWidget(self.chk_include_ext)
        row2.addWidget(self.btn_export_txt)
        tb_outer.addLayout(row2)

        root.addWidget(toolbar)

        # Virtualized Photo Grid
        self.model = PhotoListModel(self.thumb_cache, self)
        self.delegate = PhotoCardDelegate(self.thumb_cache, mode="best", card_width=236, parent=self)
        self.grid = PhotoGridView(self)
        self.grid.setModel(self.model)
        self.grid.setItemDelegate(self.delegate)

        self.delegate.check_toggled.connect(self._on_toggle_check)
        self.delegate.preview_clicked.connect(self._open_lightbox)
        self.grid.space_pressed.connect(self._on_toggle_check)
        self.grid.delete_pressed.connect(self.handle_delete_shortcut)

        # Prevent toolbar buttons/sliders/checkboxes from stealing Space/Arrow/Del focus!
        for w in (
            self.slider_ratio, self.slider_card, self.btn_select_all, self.btn_deselect_all,
            self.chk_include_ext, self.btn_vlm_verify, self.btn_export_txt,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        root.addWidget(self.grid, stretch=1)
        self.retranslate_ui()

    def retranslate_ui(self) -> None:
        self.lbl_title.setText(tr("best_title"))
        self.lbl_ratio.setText(tr("best_ratio_lbl"))
        self.lbl_zoom.setText(tr("card_size_lbl"))
        self.btn_select_all.setText(tr("btn_select_all"))
        self.btn_deselect_all.setText(tr("btn_deselect_all"))
        self.lbl_hint.setText(tr("best_hint"))
        self.chk_include_ext.setText(tr("chk_include_ext"))
        self.btn_vlm_verify.setText(tr("btn_vlm_verify"))
        self.btn_export_txt.setText(tr("btn_export_txt"))
        self._refresh_stats()
        self.grid.viewport().update()

    # ------------------------------------------------------------------
    # Data binding
    # ------------------------------------------------------------------
    def set_data(
        self,
        working_dir: Path,
        best_results: List[AnalysisResult],
        total_analyzed: int,
        vetoed_count: int = 0,
    ) -> None:
        self._working_dir = working_dir
        self._total_analyzed = total_analyzed
        self._vetoed_count = vetoed_count
        # Preserve checked status if user adjusts slider
        prev_checked = {it.path for it in self.model.checked_items()}
        items = [
            PhotoItem(path=r.file_path, analysis=r, checked=(r.file_path in prev_checked))
            for r in best_results
        ]
        self.model.set_items(items)
        self._refresh_stats()

    def _refresh_stats(self) -> None:
        count = self.model.rowCount()
        checked = len(self.model.checked_items())
        eligible = max(0, self._total_analyzed - self._vetoed_count)
        pct = (count / eligible * 100.0) if eligible > 0 else 0.0
        self.lbl_stats.setText(
            tr(
                "best_stats",
                count=count,
                eligible=eligible,
                pct=pct,
                checked=checked,
                vetoed=self._vetoed_count,
            )
        )
        self.btn_export_txt.setEnabled(checked > 0)

    def _on_ratio_slider(self, value: int) -> None:
        ratio = value / 100.0  # 5..85 -> 0.05..0.85
        self.lbl_ratio_val.setText(f"{value}%")
        self.best_ratio_changed.emit(ratio)

    def handle_space_shortcut(self) -> None:
        idx = self.grid.currentIndex()
        row = idx.row() if idx.isValid() else (0 if self.model.rowCount() > 0 else -1)
        if row >= 0:
            self._on_toggle_check(row)

    def _delete_single(self, row: int) -> bool:
        item = self.model.item_at(row)
        if item is None or self._working_dir is None:
            return False
        ans = QMessageBox.question(
            self,
            "Xác nhận chuyển vào Thùng rác",
            f"Chuyển ảnh '{item.filename}' vào Thùng rác (Recycle Bin / Trash)?\n"
            "Tên file sẽ được ghi vào file log_xoa_anh_YYYYMMDD.txt.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return False
        deleted, _errors, _log = trash_photos([item.path], self._working_dir)
        if deleted:
            self.model.remove_paths(set(deleted))
            self.photos_deleted.emit(deleted)
            self._refresh_stats()
            return True
        return False

    def handle_delete_shortcut(self, row: int = -1) -> None:
        if row < 0:
            idx = self.grid.currentIndex()
            row = idx.row() if idx.isValid() else -1
        if 0 <= row < self.model.rowCount():
            if self._delete_single(row):
                next_row = min(row, self.model.rowCount() - 1)
                if next_row >= 0:
                    self.grid.setCurrentIndex(self.model.index(next_row, 0))

    def _on_card_size_changed(self, value: int) -> None:
        self.delegate.set_card_width(value)
        self.grid.doItemsLayout()

    def _on_toggle_check(self, row: int) -> None:
        self.model.toggle_check(row)
        self._refresh_stats()

    def _set_all_checked(self, checked: bool) -> None:
        self.model.set_all_checked(checked)
        self._refresh_stats()

    def _export_txt(self) -> None:
        checked = self.model.checked_items()
        if not checked:
            QMessageBox.information(self, "Chưa chọn ảnh", "Vui lòng tick ít nhất 1 ảnh trước khi xuất TXT.")
            return

        default_dir = str(self._working_dir) if self._working_dir else str(Path.home())
        default_file = str(Path(default_dir) / "danh_sach_anh_dep.txt")
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu danh sách tên ảnh đẹp (.txt)",
            default_file,
            "Text Files (*.txt);;All Files (*)",
        )
        if not out_path:
            return

        include_ext = self.chk_include_ext.isChecked()
        try:
            saved = export_filenames_txt(
                [it.path for it in checked],
                Path(out_path),
                include_extension=include_ext,
            )
            QMessageBox.information(
                self,
                "Xuất TXT thành công",
                f"Đã xuất {len(checked):,} tên ảnh vào:\n{saved}",
            )
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Lỗi xuất file TXT", f"Không thể lưu file:\n{exc}")

    def _open_lightbox(self, row: int) -> None:
        items = self.model.items()
        if not items or not (0 <= row < len(items)):
            return
        viewer = LightboxViewer(
            items=items,
            start_index=row,
            mode="best",
            on_toggle_check=self._on_toggle_check,
            on_delete_item=self._delete_single,
            parent=self,
        )
        viewer.exec()
        self._refresh_stats()
