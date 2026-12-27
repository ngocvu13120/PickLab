"""
Virtualized 60fps Photo Grid (QListView + QAbstractListModel + QStyledItemDelegate).

Supports:
- Thousands of photos without RAM spikes (renders only visible viewport cards)
- Asynchronous EXIF-aware thumbnail loading via ThumbnailCache
- Interactive Checkbox hit-testing + Spacebar toggle
- Inline "Giữ lại" and "Xóa" buttons painted directly in the delegate (Bad Photos mode)
- Colored reason tags (Bad mode) or aesthetic score + good tags (Best mode)
- Double-click / click to open Lightbox viewer
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from PySide6.QtCore import (
    QAbstractListModel,
    QEvent,
    QModelIndex,
    QPoint,
    QRect,
    QSize,
    Qt,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
)
from PySide6.QtWidgets import (
    QListView,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QWidget,
)

from core.i18n import tr
from core.models import BadReason, PhotoItem
from core.thumbnail_cache import ThumbnailCache

ROLE_PHOTO_ITEM = Qt.ItemDataRole.UserRole + 1


class PhotoListModel(QAbstractListModel):
    """Virtualized list model storing PhotoItem entries."""

    def __init__(self, thumb_cache: ThumbnailCache, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._items: List[PhotoItem] = []
        self._path_to_row: Dict[str, int] = {}
        self.thumb_cache = thumb_cache
        self.thumb_cache.thumbnail_ready.connect(self._on_thumbnail_ready)

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        if parent.isValid():
            return 0
        return len(self._items)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._items)):
            return None
        item = self._items[index.row()]
        if role == ROLE_PHOTO_ITEM:
            return item
        if role == Qt.ItemDataRole.DisplayRole:
            return item.filename
        if role == Qt.ItemDataRole.ToolTipRole:
            return self._build_tooltip(item)
        return None

    def _build_tooltip(self, item: PhotoItem) -> str:
        lines = [item.filename]
        status_label = {
            "good": tr("badge_status_good"),
            "bad": tr("badge_status_bad"),
            "normal": tr("badge_status_normal"),
        }.get(item.status, item.status)
        if item.manual_override:
            status_label += f" ({tr('badge_manual')})"
        lines.append(f"Status: {status_label}")
        if item.analysis:
            a = item.analysis
            lines.append(f"{a.width} × {a.height} px | Faces: {a.face_count}")
            lines.append(a.debug_summary())
            if a.face_count > 0:
                lines.append(
                    f"EAR: {a.raw_ear:.2f} | Awkward: {a.raw_awkward:.2f} | "
                    f"Yaw: {a.head_yaw_deg:+.0f}° | Pitch: {a.head_pitch_deg:+.0f}°"
                )
            if a.bad_reasons:
                lines.append("⚠ " + ", ".join(r.label() for r in a.bad_reasons))
            if a.veto_rejected:
                lines.append("Veto (Best Gate): REJECTED")
            lines.append(f"Aesthetic: {a.aesthetic_score:.2f} / 10")
        return "\n".join(lines)

    def set_items(self, items: List[PhotoItem]) -> None:
        self.beginResetModel()
        self._items = list(items)
        self._rebuild_index()
        self.endResetModel()

    def _rebuild_index(self) -> None:
        self._path_to_row = {str(it.path): idx for idx, it in enumerate(self._items)}

    def items(self) -> List[PhotoItem]:
        return self._items

    def item_at(self, row: int) -> Optional[PhotoItem]:
        if 0 <= row < len(self._items):
            return self._items[row]
        return None

    def toggle_check(self, row: int) -> None:
        if 0 <= row < len(self._items):
            self._items[row].checked = not self._items[row].checked
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx, [ROLE_PHOTO_ITEM])

    def set_all_checked(self, checked: bool) -> None:
        if not self._items:
            return
        for it in self._items:
            it.checked = checked
        self.dataChanged.emit(self.index(0, 0), self.index(len(self._items) - 1, 0), [ROLE_PHOTO_ITEM])

    def checked_items(self) -> List[PhotoItem]:
        return [it for it in self._items if it.checked]

    def remove_paths(self, paths: set[Path]) -> None:
        if not paths:
            return
        self.beginResetModel()
        self._items = [it for it in self._items if it.path not in paths]
        self._rebuild_index()
        self.endResetModel()

    def notify_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._items):
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx, [ROLE_PHOTO_ITEM])

    def _on_thumbnail_ready(self, path_str: str) -> None:
        row = self._path_to_row.get(path_str)
        if row is not None and 0 <= row < len(self._items):
            idx = self.index(row, 0)
            self.dataChanged.emit(idx, idx, [Qt.ItemDataRole.DecorationRole])


class PhotoCardDelegate(QStyledItemDelegate):
    """
    Custom painter & hit-tester for photo cards in virtualized QListView.

    Modes:
    - mode="bad": Displays bad reason tags + inline "Giữ lại" and "Xóa" buttons + checkbox
    - mode="best": Displays aesthetic score badge + good tags + checkbox
    - mode="all": Displays colored status border & badge (★ Đẹp / ✖ Hỏng) + compact corner ★ / ✖ buttons + checkbox
    - mode="raw": Displays RAW extension badge + file size + checkbox
    """

    keep_clicked = Signal(int)       # row
    delete_clicked = Signal(int)     # row
    check_toggled = Signal(int)      # row
    preview_clicked = Signal(int)    # row
    mark_good_clicked = Signal(int)  # row (mode="all")
    mark_bad_clicked = Signal(int)   # row (mode="all")

    BAD_TAG_COLORS = {
        # Severe Defects (Red / Crimson)
        BadReason.SEVERE_BLUR: QColor("#DC2626"),
        BadReason.SUBJECT_OUT_OF_FOCUS: QColor("#B91C1C"),
        BadReason.MOTION_BLUR: QColor("#DC2626"),
        BadReason.CLOSED_EYES: QColor("#DC2626"),
        BadReason.LOOKING_DOWN: QColor("#DC2626"),
        BadReason.SIDELONG_GAZE: QColor("#E11D48"),
        BadReason.WIDE_EYES: QColor("#BE123C"),
        BadReason.UNDEREXPOSED: QColor("#4B5563"),
        BadReason.OVEREXPOSED: QColor("#B45309"),
        BadReason.AWKWARD_EXPRESSION: QColor("#9333EA"),
        # Minor Eye Defects (Amber / Yellow)
        BadReason.SMILING_CLOSED_EYES: QColor("#D97706"),
        BadReason.ONE_EYE_CLOSED: QColor("#CA8A04"),
    }

    def __init__(
        self,
        thumb_cache: ThumbnailCache,
        mode: str = "bad",
        card_width: int = 236,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.thumb_cache = thumb_cache
        self.mode = mode
        self._card_width = card_width

    def set_card_width(self, width: int) -> None:
        self._card_width = max(160, min(900, width))

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:  # noqa: N802
        extra_h = 96 if self.mode == "bad" else 68
        thumb_h = int(self._card_width * 0.72)
        return QSize(self._card_width, thumb_h + extra_h)

    # ------------------------------------------------------------------
    # Geometry helpers for hit-testing
    # ------------------------------------------------------------------
    def _layout_rects(self, rect: QRect) -> dict[str, QRect]:
        card = rect.adjusted(6, 6, -6, -6)
        thumb_h = int(self._card_width * 0.72) - 12
        thumb = QRect(card.left() + 8, card.top() + 8, card.width() - 16, thumb_h)
        checkbox = QRect(thumb.left() + 8, thumb.top() + 8, 22, 22)

        y_cursor = thumb.bottom() + 6
        filename_rect = QRect(card.left() + 8, y_cursor, card.width() - 16, 18)
        tags_rect = QRect(card.left() + 8, filename_rect.bottom() + 4, card.width() - 16, 22)

        rects = {
            "card": card,
            "thumb": thumb,
            "checkbox": checkbox,
            "filename": filename_rect,
            "tags": tags_rect,
        }

        if self.mode == "bad":
            btn_y = card.bottom() - 32
            btn_w = (card.width() - 24) // 2
            rects["btn_keep"] = QRect(card.left() + 8, btn_y, btn_w, 25)
            rects["btn_delete"] = QRect(card.left() + 16 + btn_w, btn_y, btn_w, 25)
        elif self.mode == "all":
            # Two compact corner icon buttons (★ and ✖) at bottom-right of thumbnail
            btn_w, btn_h = 26, 24
            by = thumb.bottom() - btn_h - 6
            rects["btn_mark_bad"] = QRect(thumb.right() - btn_w - 6, by, btn_w, btn_h)
            rects["btn_mark_good"] = QRect(thumb.right() - btn_w * 2 - 11, by, btn_w, btn_h)

        return rects

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        item: Optional[PhotoItem] = index.data(ROLE_PHOTO_ITEM)
        if item is None:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rects = self._layout_rects(option.rect)
        card_rect = rects["card"]
        thumb_rect = rects["thumb"]
        cb_rect = rects["checkbox"]

        is_selected = bool(option.state & QStyle.StateFlag.State_Selected)
        is_hover = bool(option.state & QStyle.StateFlag.State_MouseOver)

        # Card background & border
        bg_color = QColor("#2B303C") if is_hover else QColor("#22252D")
        if self.mode == "all":
            if item.status == "good":
                border_color = QColor("#22C55E")
                border_width = 2.2
            elif item.status == "bad":
                is_minor = bool(item.analysis and item.analysis.is_minor_only)
                border_color = QColor("#F59E0B") if is_minor else QColor("#EF4444")
                border_width = 2.2
            elif item.checked:
                border_color = QColor("#3B82F6")
                border_width = 2.0
            elif is_selected:
                border_color = QColor("#60A5FA")
                border_width = 1.5
            else:
                border_color = QColor("#323642")
                border_width = 1.0
        elif item.checked:
            border_color = QColor("#3B82F6")
            border_width = 2
        elif is_selected:
            border_color = QColor("#60A5FA")
            border_width = 1.5
        else:
            border_color = QColor("#323642")
            border_width = 1

        painter.setBrush(bg_color)
        painter.setPen(QPen(border_color, border_width))
        painter.drawRoundedRect(card_rect, 8, 8)

        # Subtle inner selection highlight when checked in "all" mode with status border
        if self.mode == "all" and item.checked and item.status in ("good", "bad"):
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#60A5FA"), 1.5, Qt.PenStyle.DashLine))
            painter.drawRoundedRect(card_rect.adjusted(2, 2, -2, -2), 7, 7)

        # Thumbnail area background
        painter.setBrush(QColor("#141518"))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(thumb_rect, 6, 6)

        pix = self.thumb_cache.get(item.path, requested_size=self._card_width)
        if pix is not None and not pix.isNull():
            scaled = pix.scaled(
                thumb_rect.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            px = thumb_rect.x() + (thumb_rect.width() - scaled.width()) // 2
            py = thumb_rect.y() + (thumb_rect.height() - scaled.height()) // 2
            painter.drawPixmap(px, py, scaled)
        else:
            painter.setPen(QColor("#6B7280"))
            painter.drawText(thumb_rect, Qt.AlignmentFlag.AlignCenter, tr("loading"))

        # Checkbox overlay (top-left of thumbnail)
        painter.setBrush(QColor("#3B82F6") if item.checked else QColor(20, 22, 26, 200))
        painter.setPen(QPen(QColor("#FFFFFF") if item.checked else QColor("#9BA3B4"), 1.5))
        painter.drawRoundedRect(cb_rect, 4, 4)
        if item.checked:
            pen = QPen(QColor("#FFFFFF"), 2.2)
            painter.setPen(pen)
            painter.drawLine(cb_rect.left() + 5, cb_rect.top() + 11, cb_rect.left() + 9, cb_rect.top() + 16)
            painter.drawLine(cb_rect.left() + 9, cb_rect.top() + 16, cb_rect.left() + 17, cb_rect.top() + 6)

        # Score / Status / RAW Format badge (top-right of thumbnail)
        if self.mode == "all":
            if item.status in ("good", "bad"):
                if item.status == "good":
                    score_txt = tr("badge_status_good")
                    if item.analysis is not None:
                        score_txt = f"{score_txt} {item.analysis.aesthetic_score:.1f}"
                    badge_bg = QColor(22, 163, 74, 232)
                    badge_fg = QColor("#FFFFFF")
                else:
                    is_minor = bool(item.analysis and item.analysis.is_minor_only)
                    score_txt = tr("badge_status_bad")
                    badge_bg = QColor(217, 119, 6, 232) if is_minor else QColor(220, 38, 38, 232)
                    badge_fg = QColor("#FFFFFF")

                font_small = QFont(option.font)
                font_small.setPointSize(8)
                font_small.setBold(True)
                painter.setFont(font_small)
                fm = QFontMetrics(font_small)
                bw = fm.horizontalAdvance(score_txt) + 12
                badge_rect = QRect(thumb_rect.right() - bw - 6, thumb_rect.top() + 6, bw, 20)
                painter.setBrush(badge_bg)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(badge_rect, 4, 4)
                painter.setPen(badge_fg)
                painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, score_txt)

            # Compact corner icon buttons (★ Good, ✖ Bad)
            font_ico = QFont(option.font)
            font_ico.setPointSize(10)
            font_ico.setBold(True)
            painter.setFont(font_ico)

            rg = rects["btn_mark_good"]
            if item.status == "good":
                painter.setBrush(QColor(22, 163, 74, 240))
                painter.setPen(QPen(QColor("#86EFAC"), 1.2))
                painter.drawRoundedRect(rg, 5, 5)
                painter.setPen(QColor("#FFFFFF"))
            else:
                painter.setBrush(QColor(18, 20, 25, 205))
                painter.setPen(QPen(QColor("#4B5563"), 1.0))
                painter.drawRoundedRect(rg, 5, 5)
                painter.setPen(QColor("#86EFAC"))
            painter.drawText(rg, Qt.AlignmentFlag.AlignCenter, "★")

            rb = rects["btn_mark_bad"]
            if item.status == "bad":
                painter.setBrush(QColor(220, 38, 38, 240))
                painter.setPen(QPen(QColor("#FCA5A5"), 1.2))
                painter.drawRoundedRect(rb, 5, 5)
                painter.setPen(QColor("#FFFFFF"))
            else:
                painter.setBrush(QColor(18, 20, 25, 205))
                painter.setPen(QPen(QColor("#4B5563"), 1.0))
                painter.drawRoundedRect(rb, 5, 5)
                painter.setPen(QColor("#FCA5A5"))
            painter.drawText(rb, Qt.AlignmentFlag.AlignCenter, "✖")
        elif self.mode == "raw":
            score_txt = item.path.suffix.upper().lstrip(".")
            badge_bg = QColor(59, 130, 246, 225)
            badge_fg = QColor("#FFFFFF")
            font_small = QFont(option.font)
            font_small.setPointSize(8)
            font_small.setBold(True)
            painter.setFont(font_small)
            fm = QFontMetrics(font_small)
            bw = fm.horizontalAdvance(score_txt) + 12
            badge_rect = QRect(thumb_rect.right() - bw - 6, thumb_rect.top() + 6, bw, 20)
            painter.setBrush(badge_bg)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setPen(badge_fg)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, score_txt)
        elif item.analysis is not None:
            if self.mode == "best":
                score_txt = f"★ {item.analysis.aesthetic_score:.1f}"
                badge_bg = QColor(234, 179, 8, 225)
                badge_fg = QColor("#111317")
            else:
                score_txt = tr("badge_bad", pct=int(min(100, item.analysis.badness_score * 100)))
                badge_bg = QColor(220, 38, 38, 215)
                badge_fg = QColor("#FFFFFF")

            font_small = QFont(option.font)
            font_small.setPointSize(8)
            font_small.setBold(True)
            painter.setFont(font_small)
            fm = QFontMetrics(font_small)
            bw = fm.horizontalAdvance(score_txt) + 12
            bh = 20
            badge_rect = QRect(thumb_rect.right() - bw - 6, thumb_rect.top() + 6, bw, bh)
            painter.setBrush(badge_bg)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(badge_rect, 4, 4)
            painter.setPen(badge_fg)
            painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, score_txt)

        # Filename
        font_name = QFont(option.font)
        font_name.setPointSize(9)
        font_name.setBold(True)
        painter.setFont(font_name)
        painter.setPen(QColor("#ECEFF4"))
        fm_name = QFontMetrics(font_name)
        elided_name = fm_name.elidedText(item.filename, Qt.TextElideMode.ElideMiddle, rects["filename"].width())
        painter.drawText(rects["filename"], Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided_name)

        # Reason / Good Tags row
        tags_rect = rects["tags"]
        font_tag = QFont(option.font)
        font_tag.setPointSize(8)
        painter.setFont(font_tag)
        fm_tag = QFontMetrics(font_tag)

        x_tag = tags_rect.left()
        if self.mode == "all":
            if item.status == "bad":
                if item.analysis is not None and item.analysis.bad_reasons:
                    for reason in item.analysis.bad_reasons[:3]:
                        txt = reason.label()
                        tw = fm_tag.horizontalAdvance(txt) + 10
                        if x_tag + tw > tags_rect.right():
                            break
                        pill = QRect(x_tag, tags_rect.top() + 1, tw, 19)
                        painter.setBrush(self.BAD_TAG_COLORS.get(reason, QColor("#DC2626")))
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.drawRoundedRect(pill, 4, 4)
                        painter.setPen(QColor("#FFFFFF"))
                        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)
                        x_tag += tw + 4
                else:
                    txt = tr("badge_manual")
                    tw = fm_tag.horizontalAdvance(txt) + 10
                    pill = QRect(x_tag, tags_rect.top() + 1, tw, 19)
                    painter.setBrush(QColor("#7F1D1D"))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawRoundedRect(pill, 4, 4)
                    painter.setPen(QColor("#FCA5A5"))
                    painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)
            elif item.status == "good":
                if item.analysis is not None and item.analysis.good_tags:
                    for tag in item.analysis.good_tags[:3]:
                        txt = tag.label()
                        tw = fm_tag.horizontalAdvance(txt) + 10
                        if x_tag + tw > tags_rect.right():
                            break
                        pill = QRect(x_tag, tags_rect.top() + 1, tw, 19)
                        painter.setBrush(QColor("#14532D"))
                        painter.setPen(Qt.PenStyle.NoPen)
                        painter.drawRoundedRect(pill, 4, 4)
                        painter.setPen(QColor("#86EFAC"))
                        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)
                        x_tag += tw + 4
                elif item.manual_override:
                    txt = f"★ {tr('badge_manual')}"
                    tw = fm_tag.horizontalAdvance(txt) + 10
                    pill = QRect(x_tag, tags_rect.top() + 1, tw, 19)
                    painter.setBrush(QColor("#14532D"))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawRoundedRect(pill, 4, 4)
                    painter.setPen(QColor("#86EFAC"))
                    painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)
            else:
                # Normal / unclassified photo — keep clean and minimal
                if item.analysis is not None:
                    info_txt = f"★ {item.analysis.aesthetic_score:.1f}"
                elif item.file_size_bytes > 0:
                    info_txt = f"{item.size_mb:.1f} MB"
                else:
                    info_txt = ""
                if info_txt:
                    painter.setPen(QColor("#6B7280"))
                    painter.drawText(tags_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, info_txt)
        elif self.mode == "raw":
            size_txt = f"{item.size_mb:.1f} MB" if item.file_size_bytes > 0 else "RAW"
            painter.setPen(QColor("#9BA3B4"))
            painter.drawText(tags_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, size_txt)
        elif item.analysis is not None:
            if self.mode == "bad":
                for reason in item.analysis.bad_reasons[:3]:
                    txt = reason.label()
                    tw = fm_tag.horizontalAdvance(txt) + 10
                    if x_tag + tw > tags_rect.right():
                        break
                    pill = QRect(x_tag, tags_rect.top() + 1, tw, 19)
                    painter.setBrush(self.BAD_TAG_COLORS.get(reason, QColor("#DC2626")))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawRoundedRect(pill, 4, 4)
                    painter.setPen(QColor("#FFFFFF"))
                    painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)
                    x_tag += tw + 4
            else:
                for tag in item.analysis.good_tags[:3]:
                    txt = tag.label()
                    tw = fm_tag.horizontalAdvance(txt) + 10
                    if x_tag + tw > tags_rect.right():
                        break
                    pill = QRect(x_tag, tags_rect.top() + 1, tw, 19)
                    painter.setBrush(QColor("#1E3A5F"))
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawRoundedRect(pill, 4, 4)
                    painter.setPen(QColor("#93C5FD"))
                    painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, txt)
                    x_tag += tw + 4

        # Inline Keep / Delete buttons (Bad mode)
        if self.mode == "bad":
            font_btn = QFont(option.font)
            font_btn.setPointSize(8)
            font_btn.setBold(True)
            painter.setFont(font_btn)

            keep_r = rects["btn_keep"]
            painter.setBrush(QColor("#1F3A2C"))
            painter.setPen(QPen(QColor("#22C55E"), 1))
            painter.drawRoundedRect(keep_r, 5, 5)
            painter.setPen(QColor("#86EFAC"))
            painter.drawText(keep_r, Qt.AlignmentFlag.AlignCenter, tr("btn_keep"))

            del_r = rects["btn_delete"]
            painter.setBrush(QColor("#451E22"))
            painter.setPen(QPen(QColor("#EF4444"), 1))
            painter.drawRoundedRect(del_r, 5, 5)
            painter.setPen(QColor("#FCA5A5"))
            painter.drawText(del_r, Qt.AlignmentFlag.AlignCenter, tr("btn_delete"))

        painter.restore()

    # ------------------------------------------------------------------
    # Mouse interaction inside delegate (zero extra QWidgets!)
    # ------------------------------------------------------------------
    def editorEvent(
        self,
        event: QEvent,
        model: QAbstractListModel,
        option: QStyleOptionViewItem,
        index: QModelIndex,
    ) -> bool:
        if event.type() == QEvent.Type.MouseButtonRelease and isinstance(event, QMouseEvent):
            if event.button() == Qt.MouseButton.LeftButton:
                pos: QPoint = event.position().toPoint()
                rects = self._layout_rects(option.rect)
                row = index.row()

                if rects["checkbox"].adjusted(-4, -4, 4, 4).contains(pos):
                    self.check_toggled.emit(row)
                    return True

                if self.mode == "bad":
                    if rects["btn_keep"].contains(pos):
                        self.keep_clicked.emit(row)
                        return True
                    if rects["btn_delete"].contains(pos):
                        self.delete_clicked.emit(row)
                        return True
                elif self.mode == "all":
                    if rects["btn_mark_good"].adjusted(-2, -2, 2, 2).contains(pos):
                        self.mark_good_clicked.emit(row)
                        return True
                    if rects["btn_mark_bad"].adjusted(-2, -2, 2, 2).contains(pos):
                        self.mark_bad_clicked.emit(row)
                        return True

                if rects["thumb"].contains(pos):
                    self.preview_clicked.emit(row)
                    return True

        return super().editorEvent(event, model, option, index)


class PhotoGridView(QListView):
    """Virtualized QListView configured for smooth 60fps photography culling."""

    space_pressed = Signal(int)
    delete_pressed = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setViewMode(QListView.ViewMode.IconMode)
        self.setResizeMode(QListView.ResizeMode.Adjust)
        self.setMovement(QListView.Movement.Static)
        self.setWrapping(True)
        self.setUniformItemSizes(True)
        self.setLayoutMode(QListView.LayoutMode.Batched)
        self.setBatchSize(60)
        self.setSpacing(6)
        self.setSelectionMode(QListView.SelectionMode.SingleSelection)
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        self.verticalScrollBar().setSingleStep(28)
        self.setMouseTracking(True)

    def keyPressEvent(self, event: QKeyEvent) -> None:  # noqa: N802
        key = event.key()
        if key == Qt.Key.Key_Space:
            idx = self.currentIndex()
            if idx.isValid():
                self.space_pressed.emit(idx.row())
                event.accept()
                return
        if key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            idx = self.currentIndex()
            self.delete_pressed.emit(idx.row() if idx.isValid() else -1)
            event.accept()
            return
        super().keyPressEvent(event)
