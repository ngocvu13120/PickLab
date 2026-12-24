"""Sensitivity Settings dialog for tuning Blink, Gaze, Wide, Motion Blur, and FaceSharpness thresholds."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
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
    """Modal dialog to tune Local AI sensitivity thresholds and persist them into user config.json."""

    def __init__(self, settings: CullSettings, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.settings = settings
        self.setWindowTitle(tr("settings_title"))
        self.setModal(True)
        self.setMinimumWidth(480)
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

        card = QFrame()
        card.setObjectName("Card")
        form = QVBoxLayout(card)
        form.setContentsMargins(16, 14, 16, 14)
        form.setSpacing(12)

        # Blink (0.20 - 0.80)
        self.slider_blink, self.lbl_blink_val = self._add_slider_row(
            form, tr("settings_blink"), 20, 80, int(round(settings.blink_threshold * 100)), scale=100.0
        )
        # Gaze (0.25 - 0.85)
        self.slider_gaze, self.lbl_gaze_val = self._add_slider_row(
            form, tr("settings_gaze"), 25, 85, int(round(settings.gaze_threshold * 100)), scale=100.0
        )
        # Wide (0.20 - 0.85)
        self.slider_wide, self.lbl_wide_val = self._add_slider_row(
            form, tr("settings_wide"), 20, 85, int(round(settings.wide_threshold * 100)), scale=100.0
        )
        # Face Sharpness Blur (20 - 160)
        self.slider_blur, self.lbl_blur_val = self._add_slider_row(
            form, tr("settings_blur"), 20, 160, int(round(settings.face_blur_threshold)), scale=1.0
        )
        # Motion Blur FFT (0.30 - 0.85)
        self.slider_motion, self.lbl_motion_val = self._add_slider_row(
            form, "Motion Blur FFT Threshold:", 30, 85, int(round(settings.motion_blur_threshold * 100)), scale=100.0
        )

        root.addWidget(card)

        # Vision AI Verifier — Locked for PickLab v1.0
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
        btn_reset.clicked.connect(self._reset_defaults)
        btn_cancel = QPushButton(tr("settings_cancel"))
        btn_cancel.clicked.connect(self.reject)
        btn_apply = QPushButton(tr("settings_apply"))
        btn_apply.setObjectName("PrimaryButton")
        btn_apply.clicked.connect(self._apply_and_accept)

        btn_row.addWidget(btn_reset)
        btn_row.addStretch()
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_apply)
        root.addLayout(btn_row)

    def _add_slider_row(
        self,
        parent_layout: QVBoxLayout,
        label_text: str,
        min_v: int,
        max_v: int,
        cur_v: int,
        scale: float,
    ):
        row_box = QVBoxLayout()
        row_box.setSpacing(4)

        top = QHBoxLayout()
        lbl = QLabel(label_text)
        val_lbl = QLabel(f"{cur_v / scale:.2f}" if scale > 1 else f"{cur_v}")
        val_lbl.setObjectName("Badge")
        top.addWidget(lbl)
        top.addStretch()
        top.addWidget(val_lbl)
        row_box.addLayout(top)

        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(min_v, max_v)
        slider.setValue(max(min_v, min(max_v, cur_v)))
        slider.valueChanged.connect(
            lambda v: val_lbl.setText(f"{v / scale:.2f}" if scale > 1 else f"{v}")
        )
        row_box.addWidget(slider)
        parent_layout.addLayout(row_box)
        return slider, val_lbl

    def _reset_defaults(self) -> None:
        defaults = CullSettings()
        self.slider_blink.setValue(int(round(defaults.blink_threshold * 100)))
        self.slider_gaze.setValue(int(round(defaults.gaze_threshold * 100)))
        self.slider_wide.setValue(int(round(defaults.wide_threshold * 100)))
        self.slider_blur.setValue(int(round(defaults.face_blur_threshold)))
        self.slider_motion.setValue(int(round(defaults.motion_blur_threshold * 100)))

    def _apply_and_accept(self) -> None:
        self.settings.blink_threshold = self.slider_blink.value() / 100.0
        self.settings.gaze_threshold = self.slider_gaze.value() / 100.0
        self.settings.wide_threshold = self.slider_wide.value() / 100.0
        self.settings.face_blur_threshold = float(self.slider_blur.value())
        self.settings.motion_blur_threshold = self.slider_motion.value() / 100.0
        self.settings.save()
        self.accept()
