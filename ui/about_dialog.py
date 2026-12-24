"""Modern Dark Mode AboutDialog with PickLab info, clickable email + Copy, GitHub, and VietQR Donate."""

from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QDesktopServices, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from core.i18n import get_language
from core.paths import resource_path
from core.version import (
    APP_NAME,
    APP_TAGLINE_EN,
    APP_TAGLINE_VI,
    APP_VERSION,
    AUTHOR_EMAIL,
    DONATE_QR_REL_PATH,
    GITHUB_URL,
)


class _QRPopupDialog(QDialog):
    """Clean enlarged popup displaying the author's VietQR / Buy Me a Coffee image."""

    def __init__(self, qr_pixmap: QPixmap, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("☕ Buy me a coffee — PickLab")
        self.setModal(True)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        lbl_msg = QLabel("Cảm ơn bạn đã ủng hộ tác giả PickLab một ly cà phê ☕")
        lbl_msg.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_msg.setStyleSheet("font-size: 14px; font-weight: 600; color: #FDE047;")
        layout.addWidget(lbl_msg)

        lbl_img = QLabel()
        lbl_img.setAlignment(Qt.AlignmentFlag.AlignCenter)
        scaled = qr_pixmap.scaled(
            380, 420, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
        lbl_img.setPixmap(scaled)
        layout.addWidget(lbl_img)

        btn_close = QPushButton("Đóng")
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close, alignment=Qt.AlignmentFlag.AlignCenter)


class AboutDialog(QDialog):
    """Standard About PickLab dialog for Windows & macOS."""

    def __init__(
        self,
        on_check_update: Optional[Callable[[], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._on_check_update = on_check_update
        self.setWindowTitle(f"About {APP_NAME}")
        self.setModal(True)
        self.setFixedWidth(480)
        self.setWindowFlags(self.windowFlags() & ~Qt.WindowType.WindowContextHelpButtonHint)

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 20, 22, 18)
        root.setSpacing(14)

        # 1. Logo & App Info
        header = QHBoxLayout()
        header.setSpacing(14)

        lbl_icon = QLabel()
        icon_p = resource_path("assets/icon.png")
        if icon_p.exists():
            pix = QPixmap(str(icon_p)).scaled(
                64, 64, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
            )
            lbl_icon.setPixmap(pix)
        lbl_icon.setFixedSize(64, 64)
        header.addWidget(lbl_icon)

        title_col = QVBoxLayout()
        title_col.setSpacing(3)
        lbl_name = QLabel(f"{APP_NAME}  <span style='font-size:13px; color:#60A5FA;'>v{APP_VERSION}</span>")
        lbl_name.setStyleSheet("font-size: 22px; font-weight: 800; color: #FFFFFF;")
        tagline = APP_TAGLINE_VI if get_language() == "vi" else APP_TAGLINE_EN
        lbl_tag = QLabel(tagline)
        lbl_tag.setObjectName("Subtitle")
        lbl_tag.setWordWrap(True)
        title_col.addWidget(lbl_name)
        title_col.addWidget(lbl_tag)
        header.addLayout(title_col, stretch=1)
        root.addLayout(header)

        # 2. Author & Contact Card
        info_card = QFrame()
        info_card.setObjectName("Card")
        info_layout = QVBoxLayout(info_card)
        info_layout.setContentsMargins(14, 12, 14, 12)
        info_layout.setSpacing(8)

        email_row = QHBoxLayout()
        lbl_email_title = QLabel("Tác giả / Liên hệ:")
        lbl_email_title.setObjectName("Subtitle")
        lbl_email = QLabel(f"<a href='mailto:{AUTHOR_EMAIL}' style='color:#93C5FD; text-decoration:none;'>{AUTHOR_EMAIL}</a>")
        lbl_email.setOpenExternalLinks(True)

        self.btn_copy_email = QPushButton("Copy")
        self.btn_copy_email.setFixedHeight(26)
        self.btn_copy_email.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_copy_email.clicked.connect(self._copy_email)

        email_row.addWidget(lbl_email_title)
        email_row.addWidget(lbl_email)
        email_row.addStretch()
        email_row.addWidget(self.btn_copy_email)
        info_layout.addLayout(email_row)

        gh_row = QHBoxLayout()
        lbl_gh_title = QLabel("GitHub:")
        lbl_gh_title.setObjectName("Subtitle")
        lbl_gh = QLabel(f"<a href='{GITHUB_URL}' style='color:#93C5FD; text-decoration:none;'>{GITHUB_URL}</a>")
        lbl_gh.setOpenExternalLinks(True)
        gh_row.addWidget(lbl_gh_title)
        gh_row.addWidget(lbl_gh)
        gh_row.addStretch()
        info_layout.addLayout(gh_row)

        root.addWidget(info_card)

        # 3. Donate (Buy me a coffee + VietQR)
        donate_card = QFrame()
        donate_card.setObjectName("Card")
        donate_card.setStyleSheet(
            "QFrame#Card { background-color: #21242D; border: 1px solid #4A3E1D; border-radius: 10px; }"
        )
        d_layout = QVBoxLayout(donate_card)
        d_layout.setContentsMargins(16, 14, 16, 14)
        d_layout.setSpacing(10)

        lbl_donate = QLabel(
            "Nếu PickLab giúp bạn tiết kiệm thời gian lọc ảnh, hãy ủng hộ tác giả một ly cà phê nhé ☕"
        )
        lbl_donate.setWordWrap(True)
        lbl_donate.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl_donate.setStyleSheet("color: #ECEFF4; font-size: 13px;")
        d_layout.addWidget(lbl_donate)

        qr_path = resource_path(DONATE_QR_REL_PATH)
        self._qr_pixmap = QPixmap(str(qr_path)) if qr_path.exists() else QPixmap()

        self.btn_coffee = QPushButton("☕  Buy me a coffee")
        self.btn_coffee.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_coffee.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_coffee.setMinimumHeight(38)
        self.btn_coffee.setStyleSheet(
            "QPushButton { background-color: #FFDD00; color: #111317; font-size: 14px; font-weight: 800; "
            "border: none; border-radius: 8px; padding: 6px 20px; }"
            "QPushButton:hover { background-color: #FACC15; }"
        )
        self.btn_coffee.clicked.connect(self._open_coffee)
        d_layout.addWidget(self.btn_coffee, alignment=Qt.AlignmentFlag.AlignCenter)

        if not self._qr_pixmap.isNull():
            lbl_qr = QLabel()
            lbl_qr.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl_qr.setPixmap(
                self._qr_pixmap.scaled(
                    168, 184, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
                )
            )
            d_layout.addWidget(lbl_qr)

        root.addWidget(donate_card)

        # 4. Footer buttons
        footer = QHBoxLayout()
        btn_update = QPushButton("⬆  Kiểm tra cập nhật")
        btn_update.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_update.clicked.connect(self._trigger_update)

        btn_close = QPushButton("Đóng")
        btn_close.setObjectName("PrimaryButton")
        btn_close.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_close.clicked.connect(self.accept)

        footer.addWidget(btn_update)
        footer.addStretch()
        footer.addWidget(btn_close)
        root.addLayout(footer)

    def _copy_email(self) -> None:
        QApplication.clipboard().setText(AUTHOR_EMAIL)
        self.btn_copy_email.setText("Đã copy!")
        QTimer.singleShot(1800, lambda: self.btn_copy_email.setText("Copy"))

    def _open_coffee(self) -> None:
        if not self._qr_pixmap.isNull():
            dlg = _QRPopupDialog(self._qr_pixmap, parent=self)
            dlg.exec()
        else:
            QDesktopServices.openUrl(QUrl(GITHUB_URL))

    def _trigger_update(self) -> None:
        self.accept()
        if self._on_check_update:
            self._on_check_update()
