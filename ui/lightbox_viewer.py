"""Full-resolution Lightbox Viewer with 100% Zoom, Pan, Arrow navigation, Spacebar tick, and Keep/Delete."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, List, Optional

from PIL import Image, ImageOps
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor, QImage, QKeyEvent, QKeySequence, QPainter, QPixmap, QShortcut, QWheelEvent
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.i18n import tr
from core.models import PhotoItem
from core.raw_picker import extract_raw_preview_pil, is_raw_file


def _load_full_pixmap(path: Path) -> QPixmap:
    """Load full-resolution JPEG or embedded RAW preview respecting EXIF orientation."""
    try:
        if is_raw_file(path):
            img = extract_raw_preview_pil(path, max_dim=2400)
            if img is None:
                return QPixmap()
            data = img.tobytes("raw", "RGB")
            w, h = img.size
            qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            return QPixmap.fromImage(qimg)
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode != "RGB":
                img = img.convert("RGB")
            data = img.tobytes("raw", "RGB")
            w, h = img.size
            qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
            return QPixmap.fromImage(qimg)
    except Exception:  # noqa: BLE001
        return QPixmap(str(path))


class ZoomableGraphicsView(QGraphicsView):
    """QGraphicsView supporting Fit-to-Window, 100% (1:1) pixel zoom, wheel zoom, and drag pan."""

    zoom_changed = Signal(float)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self._pix_item = QGraphicsPixmapItem()
        self._pix_item.setTransformationMode(Qt.TransformationMode.SmoothTransformation)
        self._scene.addItem(self._pix_item)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setBackgroundBrush(QColor("#0F1013"))
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

        self._zoom_factor = 1.0
        self._is_fit = True

    def set_pixmap(self, pixmap: QPixmap) -> None:
        self._pix_item.setPixmap(pixmap)
        self._scene.setSceneRect(pixmap.rect())
        self.fit_in_view()

    def fit_in_view(self) -> None:
        if self._pix_item.pixmap().isNull():
            return
        self.resetTransform()
        self.fitInView(self._pix_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom_factor = self.transform().m11()
        self._is_fit = True
        self.zoom_changed.emit(self._zoom_factor)

    def zoom_100(self) -> None:
        if self._pix_item.pixmap().isNull():
            return
        self.resetTransform()
        self._zoom_factor = 1.0
        self._is_fit = False
        self.zoom_changed.emit(1.0)

    def toggle_zoom_100(self) -> None:
        if self._is_fit or abs(self._zoom_factor - 1.0) > 0.05:
            self.zoom_100()
        else:
            self.fit_in_view()

    def wheelEvent(self, event: QWheelEvent) -> None:  # noqa: N802
        if self._pix_item.pixmap().isNull():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else 1.0 / 1.18
        new_zoom = self._zoom_factor * factor
        if 0.05 <= new_zoom <= 8.0:
            self.scale(factor, factor)
            self._zoom_factor = self.transform().m11()
            self._is_fit = False
            self.zoom_changed.emit(self._zoom_factor)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        self.toggle_zoom_100()
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self._is_fit and not self._pix_item.pixmap().isNull():
            self.fit_in_view()


class LightboxViewer(QDialog):
    """
    Full-screen / large modal Lightbox for inspecting photos at 100% zoom.
    Keyboard shortcuts:
      - Left / Right: Previous / Next photo
      - Space: Toggle Checkbox (tick)
      - Z: Toggle Fit / 100% zoom
      - Esc: Close
    """

    def __init__(
        self,
        items: List[PhotoItem],
        start_index: int,
        mode: str = "bad",
        on_toggle_check: Optional[Callable[[int], None]] = None,
        on_keep_item: Optional[Callable[[int], bool]] = None,
        on_delete_item: Optional[Callable[[int], bool]] = None,
        on_toggle_status: Optional[Callable[[int, str], Optional[str]]] = None,
        on_reset_normal: Optional[Callable[[int], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._items = items
        self._index = max(0, min(start_index, len(items) - 1))
        self._mode = mode
        self._on_toggle_check = on_toggle_check
        self._on_keep_item = on_keep_item
        self._on_delete_item = on_delete_item
        self._on_toggle_status = on_toggle_status
        self._on_reset_normal = on_reset_normal

        self.setWindowTitle(tr("lb_title"))
        self.resize(1240, 820)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Top toolbar
        top_bar = QFrame()
        top_bar.setObjectName("Toolbar")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(14, 10, 14, 10)
        top_layout.setSpacing(10)

        self.lbl_pos = QLabel("")
        self.lbl_pos.setObjectName("Badge")
        self.lbl_filename = QLabel("")
        self.lbl_filename.setObjectName("SectionHeader")
        self.lbl_status_badge = QLabel("")
        self.lbl_status_badge.setObjectName("Badge")
        self.lbl_status_badge.setVisible(self._mode == "all")
        self.lbl_zoom = QLabel("Fit")
        self.lbl_zoom.setObjectName("Badge")

        self.btn_fit = QPushButton(tr("lb_fit"))
        self.btn_fit.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_fit.clicked.connect(lambda: self.view.fit_in_view())
        self.btn_100 = QPushButton(tr("lb_100"))
        self.btn_100.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_100.clicked.connect(lambda: self.view.toggle_zoom_100())

        self.btn_close = QPushButton(tr("lb_close"))
        self.btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_close.clicked.connect(self.accept)

        top_layout.addWidget(self.lbl_pos)
        top_layout.addWidget(self.lbl_filename)
        top_layout.addWidget(self.lbl_status_badge)
        top_layout.addStretch()
        top_layout.addWidget(self.lbl_zoom)
        top_layout.addWidget(self.btn_fit)
        top_layout.addWidget(self.btn_100)
        top_layout.addWidget(self.btn_close)
        root.addWidget(top_bar)

        # Center: Graphics view + Info sidebar
        center = QHBoxLayout()
        center.setContentsMargins(0, 0, 0, 0)
        center.setSpacing(0)

        self.view = ZoomableGraphicsView()
        self.view.zoom_changed.connect(lambda z: self.lbl_zoom.setText(f"{int(round(z * 100))}%"))
        center.addWidget(self.view, stretch=1)

        info_panel = QFrame()
        info_panel.setObjectName("Sidebar")
        info_panel.setFixedWidth(310)
        info_layout = QVBoxLayout(info_panel)
        info_layout.setContentsMargins(16, 16, 16, 16)
        info_layout.setSpacing(10)

        lbl_info_title = QLabel(tr("lb_ai_header"))
        lbl_info_title.setObjectName("SectionHeader")
        info_layout.addWidget(lbl_info_title)

        self.lbl_debug_bar = QLabel("")
        self.lbl_debug_bar.setWordWrap(True)
        self.lbl_debug_bar.setStyleSheet(
            "background-color: #16181D; border: 1px solid #323642; border-radius: 6px; "
            "padding: 8px; font-family: Consolas, Menlo, monospace; font-size: 11px; color: #93C5FD;"
        )
        info_layout.addWidget(self.lbl_debug_bar)

        self.lbl_metrics = QLabel("")
        self.lbl_metrics.setWordWrap(True)
        self.lbl_metrics.setStyleSheet("line-height: 1.5; color: #D1D5DB;")
        info_layout.addWidget(self.lbl_metrics)
        info_layout.addStretch()

        hint = QLabel(tr("lb_shortcuts_all") if self._mode == "all" else tr("lb_shortcuts"))
        hint.setObjectName("Subtitle")
        info_layout.addWidget(hint)
        center.addWidget(info_panel)
        root.addLayout(center, stretch=1)

        # Bottom action bar
        bottom_bar = QFrame()
        bottom_bar.setObjectName("Toolbar")
        bottom_layout = QHBoxLayout(bottom_bar)
        bottom_layout.setContentsMargins(14, 10, 14, 10)
        bottom_layout.setSpacing(10)

        self.btn_prev = QPushButton(tr("lb_prev"))
        self.btn_prev.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_prev.clicked.connect(self.prev_photo)
        self.btn_next = QPushButton(tr("lb_next"))
        self.btn_next.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_next.clicked.connect(self.next_photo)

        self.btn_tick = QPushButton(tr("lb_tick_off"))
        self.btn_tick.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_tick.clicked.connect(self._toggle_current_check)

        bottom_layout.addWidget(self.btn_prev)
        bottom_layout.addWidget(self.btn_next)
        bottom_layout.addStretch()
        bottom_layout.addWidget(self.btn_tick)

        self.btn_mark_good: Optional[QPushButton] = None
        self.btn_mark_bad: Optional[QPushButton] = None
        self.btn_mark_normal: Optional[QPushButton] = None
        if self._mode == "all" and self._on_toggle_status is not None:
            self.btn_mark_good = QPushButton(tr("lb_btn_good"))
            self.btn_mark_good.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_mark_good.clicked.connect(lambda: self._toggle_status("good"))
            bottom_layout.addWidget(self.btn_mark_good)

            self.btn_mark_bad = QPushButton(tr("lb_btn_bad"))
            self.btn_mark_bad.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_mark_bad.clicked.connect(lambda: self._toggle_status("bad"))
            bottom_layout.addWidget(self.btn_mark_bad)

            self.btn_mark_normal = QPushButton(tr("lb_btn_normal"))
            self.btn_mark_normal.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_mark_normal.clicked.connect(self._reset_current_normal)
            bottom_layout.addWidget(self.btn_mark_normal)

        if self._mode == "bad":
            self.btn_keep = QPushButton(tr("lb_keep"))
            self.btn_keep.setObjectName("SuccessButton")
            self.btn_keep.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_keep.clicked.connect(self._keep_current)
            bottom_layout.addWidget(self.btn_keep)

        if self._on_delete_item is not None:
            self.btn_delete = QPushButton(tr("lb_delete") + " (Del)")
            self.btn_delete.setObjectName("DangerButton")
            self.btn_delete.setFocusPolicy(Qt.FocusPolicy.NoFocus)
            self.btn_delete.clicked.connect(self._delete_current)
            bottom_layout.addWidget(self.btn_delete)

        root.addWidget(bottom_bar)
        self._install_shortcuts()
        self._load_current()

    def _install_shortcuts(self) -> None:
        """Centralized WindowShortcut bindings — immune to button focus stealing."""
        bindings = [
            (QKeySequence(Qt.Key.Key_Space), self._toggle_current_check),
            (QKeySequence(Qt.Key.Key_Left), self.prev_photo),
            (QKeySequence(Qt.Key.Key_Right), self.next_photo),
            (QKeySequence(Qt.Key.Key_Delete), self._delete_current),
            (QKeySequence(Qt.Key.Key_Backspace), self._delete_current),
            (QKeySequence(Qt.Key.Key_Z), self.view.toggle_zoom_100),
            (QKeySequence(Qt.Key.Key_Escape), self.accept),
        ]
        if self._on_toggle_status is not None:
            bindings.extend([
                (QKeySequence(Qt.Key.Key_1), lambda: self._toggle_status("good")),
                (QKeySequence(Qt.Key.Key_P), lambda: self._toggle_status("good")),
                (QKeySequence(Qt.Key.Key_2), lambda: self._toggle_status("bad")),
                (QKeySequence(Qt.Key.Key_X), lambda: self._toggle_status("bad")),
                (QKeySequence(Qt.Key.Key_0), self._reset_current_normal),
            ])
        for seq, slot in bindings:
            sc = QShortcut(seq, self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

    def _load_current(self) -> None:
        if not self._items:
            self.accept()
            return
        self._index = max(0, min(self._index, len(self._items) - 1))
        item = self._items[self._index]

        self.lbl_pos.setText(f"{self._index + 1} / {len(self._items)}")
        self.lbl_filename.setText(item.filename)
        self.btn_prev.setEnabled(self._index > 0)
        self.btn_next.setEnabled(self._index < len(self._items) - 1)
        self._refresh_tick_button()
        self._refresh_status_controls()

        pix = _load_full_pixmap(item.path)
        self.view.set_pixmap(pix)
        self._update_metrics_panel(item)

    def _refresh_status_controls(self) -> None:
        if not self._items or self._mode != "all":
            return
        item = self._items[self._index]
        if item.status == "good":
            self.lbl_status_badge.setText(tr("badge_status_good"))
            self.lbl_status_badge.setStyleSheet(
                "background-color: #14532D; color: #86EFAC; border: 1px solid #22C55E; "
                "border-radius: 5px; padding: 3px 9px; font-weight: 700;"
            )
        elif item.status == "bad":
            self.lbl_status_badge.setText(tr("badge_status_bad"))
            self.lbl_status_badge.setStyleSheet(
                "background-color: #450A0A; color: #FCA5A5; border: 1px solid #EF4444; "
                "border-radius: 5px; padding: 3px 9px; font-weight: 700;"
            )
        else:
            self.lbl_status_badge.setText(tr("badge_status_normal"))
            self.lbl_status_badge.setStyleSheet(
                "background-color: #252831; color: #9BA3B4; border: 1px solid #3B404E; "
                "border-radius: 5px; padding: 3px 9px; font-weight: 600;"
            )
        if self.btn_mark_good is not None:
            self.btn_mark_good.setStyleSheet(
                "background-color: #16A34A; color: #FFFFFF; font-weight: 700;"
                if item.status == "good" else ""
            )
        if self.btn_mark_bad is not None:
            self.btn_mark_bad.setStyleSheet(
                "background-color: #DC2626; color: #FFFFFF; font-weight: 700;"
                if item.status == "bad" else ""
            )

    def _toggle_status(self, target: str) -> None:
        if not self._items or self._on_toggle_status is None:
            return
        self._on_toggle_status(self._index, target)
        if not self._items:
            self.accept()
            return
        self._index = max(0, min(self._index, len(self._items) - 1))
        self._refresh_status_controls()
        self._update_metrics_panel(self._items[self._index])

    def _reset_current_normal(self) -> None:
        if not self._items or self._on_reset_normal is None:
            return
        self._on_reset_normal(self._index)
        if not self._items:
            self.accept()
            return
        self._index = max(0, min(self._index, len(self._items) - 1))
        self._refresh_status_controls()
        self._update_metrics_panel(self._items[self._index])

    def _refresh_tick_button(self) -> None:
        if not self._items:
            return
        checked = self._items[self._index].checked
        self.btn_tick.setText(tr("lb_tick_on") if checked else tr("lb_tick_off"))

    def _update_metrics_panel(self, item: PhotoItem) -> None:
        a = item.analysis
        if a is None:
            self.lbl_debug_bar.setText("—")
            self.lbl_metrics.setText("No analysis data.")
            return

        self.lbl_debug_bar.setText(
            f"{a.debug_summary()}\n"
            f"Wide: {a.raw_wide:.2f} | Awkward: {a.raw_awkward:.2f} | "
            f"PupilVis: {a.raw_pupil_visibility:.2f} | Yaw: {a.head_yaw_deg:+.0f}°"
        )

        reasons_txt = ", ".join(r.label() for r in a.bad_reasons) if a.bad_reasons else "—"
        good_txt = ", ".join(t.label() for t in a.good_tags) if a.good_tags else "—"
        veto_txt = (
            "<span style='color:#FCA5A5;font-weight:bold;'>REJECTED (Veto)</span>"
            if a.veto_rejected
            else "<span style='color:#86EFAC;font-weight:bold;'>PASSED</span>"
        )

        text = (
            f"<b>Size:</b> {a.width} × {a.height} px • <b>Faces:</b> {a.face_count}<br>"
            f"<b>Best-Photo Veto Gate:</b> {veto_txt}<br><br>"
            f"<b>Badness:</b> {int(min(100, a.badness_score * 100))}% • <b>Tags:</b> {reasons_txt}<br>"
            f"• Blink / Closed: {a.raw_blink:.2f} (score {int(a.closed_eyes_score * 100)}%)<br>"
            f"• Gaze / Sidelong: {a.raw_gaze:.2f} (score {int(a.sidelong_gaze_score * 100)}%)<br>"
            f"• Wide / Staring: {a.raw_wide:.2f} (score {int(a.wide_eyes_score * 100)}%)<br>"
            f"• Awkward Expr: {a.raw_awkward:.2f} (score {int(a.awkward_expr_score * 100)}%)<br>"
            f"• Blur: {int(a.blur_score * 100)}% (FaceSharp: {a.face_sharpness_raw:.0f})<br>"
            f"• Under / Over Exp: {int(a.underexposed_score * 100)}% / {int(a.overexposed_score * 100)}%<br><br>"
            f"<b>Aesthetic:</b> {a.aesthetic_score:.2f} / 10<br>"
            f"<b>Highlights:</b> {good_txt}<br>"
            f"• Tech: {int(a.technical_score * 100)}% • Comp: {int(a.composition_score * 100)}%<br>"
            f"• Emotion: {int(a.emotion_score * 100)}% • Art: {int(a.artistic_score * 100)}%"
        )
        self.lbl_metrics.setText(text)

    def prev_photo(self) -> None:
        if self._index > 0:
            self._index -= 1
            self._load_current()

    def next_photo(self) -> None:
        if self._index < len(self._items) - 1:
            self._index += 1
            self._load_current()

    def _toggle_current_check(self) -> None:
        if not self._items:
            return
        if self._on_toggle_check:
            self._on_toggle_check(self._index)
        else:
            self._items[self._index].checked = not self._items[self._index].checked
        self._refresh_tick_button()

    def _keep_current(self) -> None:
        if self._on_keep_item and self._on_keep_item(self._index):
            if 0 <= self._index < len(self._items):
                self._items.pop(self._index)
            self._load_current()

    def _delete_current(self) -> None:
        if self._on_delete_item and self._on_delete_item(self._index):
            if 0 <= self._index < len(self._items):
                self._items.pop(self._index)
            self._load_current()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        super().keyPressEvent(event)
