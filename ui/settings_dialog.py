"""Unified 1 -> 10 AI Sensitivity Settings Dialog (Blur, Closed Eyes, Gaze/Expr, Exposure)."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from core.i18n import tr
from core.models import CullSettings


class SensitivitySettingsDialog(QDialog):
    """
    Unified 1 -> 10 Sensitivity Settings dialog:
      1  = Very lenient (flags only severe defects)
      10 = Very strict  (catches more defects)
    Emits debounced `live_settings_changed` (~220ms) for instant <0.3s re-filtering
    without re-running AI; reverts cleanly if cancelled.
    """

    live_settings_changed = Signal()

    def __init__(self, settings: CullSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self._orig_snapshot = (
            settings.blur_sensitivity,
            settings.blink_sensitivity,
            settings.gaze_expr_sensitivity,
            settings.exposure_sensitivity,
        )
        self._live_timer = QTimer(self)
        self._live_timer.setSingleShot(True)
        self._live_timer.setInterval(220)
        self._live_timer.timeout.connect(self._emit_live_preview)

        self.setWindowTitle(tr("settings_title"))
        self.setModal(True)
        self.setMinimumWidth(510)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        root = QVBoxLayout(self)
        root.setContentsMargins(20, 20, 20, 20)
        root.setSpacing(14)

        lbl_title = QLabel(tr("settings_title"))
        lbl_title.setObjectName("SectionHeader")
        lbl_desc = QLabel(tr("settings_desc"))
        lbl_desc.setObjectName("Subtitle")
        lbl_desc.setWordWrap(True)
        root.addWidget(lbl_title)
        root.addWidget(lbl_desc)

        lbl_scale = QLabel(tr("settings_scale_hint"))
        lbl_scale.setStyleSheet(
            "background-color: #1B2538; border: 1px solid #2E4369; border-radius: 6px; "
            "padding: 7px 10px; color: #93C5FD; font-size: 12px; font-weight: 600;"
        )
        root.addWidget(lbl_scale)

        card = QFrame()
        card.setObjectName("Card")
        form = QVBoxLayout(card)
        form.setContentsMargins(16, 14, 16, 14)
        form.setSpacing(14)

        self.slider_blur, _ = self._add_1_10_row(form, tr("settings_sens_blur"), settings.blur_sensitivity)
        self.slider_blink, _ = self._add_1_10_row(form, tr("settings_sens_blink"), settings.blink_sensitivity)
        self.slider_gaze, _ = self._add_1_10_row(form, tr("settings_sens_gaze"), settings.gaze_expr_sensitivity)
        self.slider_exposure, _ = self._add_1_10_row(form, tr("settings_sens_exposure"), settings.exposure_sensitivity)

        root.addWidget(card)

        # Vision AI Verifier — Locked
        vlm_card = QFrame()
        vlm_card.setObjectName("Card")
        vlm_card.setEnabled(False)
        vlm_layout = QVBoxLayout(vlm_card)
        vlm_layout.setContentsMargins(16, 12, 16, 12)
        vlm_layout.setSpacing(4)

        lbl_vlm_title = QLabel("🔒  Vision AI Verifier (Tạm khóa - Sắp ra mắt ở bản cập nhật sau)")
        lbl_vlm_title.setStyleSheet("font-weight: 600; color: #9BA3B4;")
        lbl_vlm_note = QLabel(tr("vlm_locked_note"))
        lbl_vlm_note.setObjectName("Subtitle")
        lbl_vlm_note.setWordWrap(True)
        vlm_layout.addWidget(lbl_vlm_title)
        vlm_layout.addWidget(lbl_vlm_note)
        root.addWidget(vlm_card)

        btn_row = QHBoxLayout()
        btn_reset = QPushButton(tr("settings_reset"))
        btn_reset.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_reset.clicked.connect(self._reset_defaults)
        btn_cancel = QPushButton(tr("settings_cancel"))
        btn_cancel.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_cancel.clicked.connect(self.reject)
        btn_apply = QPushButton(tr("settings_apply"))
        btn_apply.setObjectName("PrimaryButton")
        btn_apply.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_apply.clicked.connect(self._apply_and_accept)

        btn_row.addWidget(btn_reset)
        btn_row.addStretch()
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_apply)
        root.addLayout(btn_row)

    def _add_1_10_row(self, parent_layout: QVBoxLayout, label_text: str, current_val: int):
        row_box = QVBoxLayout()
        row_box.setSpacing(4)

        cur = max(1, min(10, int(current_val)))
        top = QHBoxLayout()
        lbl = QLabel(label_text)
        val_lbl = QLabel(f"{cur} / 10")
        val_lbl.setObjectName("Badge")
        val_lbl.setFixedWidth(64)
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        top.addWidget(lbl)
        top.addStretch()
        top.addWidget(val_lbl)
        row_box.addLayout(top)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        slider.setRange(1, 10)
        slider.setSingleStep(1)
        slider.setPageStep(1)
        slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        slider.setTickInterval(1)
        slider.setValue(cur)
        slider.valueChanged.connect(lambda v: self._on_slider_moved(val_lbl, v))
        row_box.addWidget(slider)

        parent_layout.addLayout(row_box)
        return slider, val_lbl

    def _on_slider_moved(self, val_lbl: QLabel, value: int) -> None:
        val_lbl.setText(f"{value} / 10")
        self._live_timer.start()

    def _emit_live_preview(self) -> None:
        self.settings.blur_sensitivity = int(self.slider_blur.value())
        self.settings.blink_sensitivity = int(self.slider_blink.value())
        self.settings.gaze_expr_sensitivity = int(self.slider_gaze.value())
        self.settings.exposure_sensitivity = int(self.slider_exposure.value())
        self.live_settings_changed.emit()

    def reject(self) -> None:
        self._live_timer.stop()
        (
            self.settings.blur_sensitivity,
            self.settings.blink_sensitivity,
            self.settings.gaze_expr_sensitivity,
            self.settings.exposure_sensitivity,
        ) = self._orig_snapshot
        self.live_settings_changed.emit()
        super().reject()

    def _reset_defaults(self) -> None:
        d = CullSettings()
        self.slider_blur.setValue(d.blur_sensitivity)
        self.slider_blink.setValue(d.blink_sensitivity)
        self.slider_gaze.setValue(d.gaze_expr_sensitivity)
        self.slider_exposure.setValue(d.exposure_sensitivity)

    def _apply_and_accept(self) -> None:
        self._live_timer.stop()
        self.settings.blur_sensitivity = int(self.slider_blur.value())
        self.settings.blink_sensitivity = int(self.slider_blink.value())
        self.settings.gaze_expr_sensitivity = int(self.slider_gaze.value())
        self.settings.exposure_sensitivity = int(self.slider_exposure.value())
        self.settings.save()
        self.accept()
