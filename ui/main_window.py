"""Main Application Window orchestrating Single-Pass 'LỌC ẢNH', All/Bad/Best sync, Raw Pick, Auto-Save Session & Shortcuts."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from PySide6.QtCore import Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QCloseEvent, QDesktopServices, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.analyzer import PhotoAnalyzer
from core.i18n import set_language, tr
from core.model_manager import download_model, get_model_path
from core.models import AnalysisResult, CullSettings
from core.state_manager import PhotoStateManager, STATUS_GOOD
from core.thumbnail_cache import ThumbnailCache
from core.updater import ReleaseInfo, check_for_updates, download_update_asset, launch_installer
from core.version import APP_NAME, APP_VERSION, GITHUB_RELEASES_URL
from ui.about_dialog import AboutDialog
from ui.all_photos_view import AllPhotosView
from ui.ingestion_panel import IngestionPanel
from ui.progress_dialog import TaskProgressDialog
from ui.raw_pick_view import RawPickView
from ui.review_bad_view import ReviewBadView
from ui.review_best_view import ReviewBestView
from ui.settings_dialog import SensitivitySettingsDialog


class MainWindow(QMainWindow):
    """PickLab Desktop Main Window with centralized PhotoStateManager."""

    PAGE_INGEST = 0
    PAGE_ALL = 1
    PAGE_BAD = 2
    PAGE_BEST = 3
    PAGE_RAW = 4

    def __init__(self) -> None:
        super().__init__()
        self.settings = CullSettings.load()
        set_language(self.settings.language)

        self.resize(1440, 890)
        self.setMinimumSize(1080, 680)

        self.thumb_cache = ThumbnailCache(thumb_size=self.settings.thumbnail_size, parent=self)
        self.state = PhotoStateManager()

        self._bad_severity_filter: str = "all"

        # Debounced instant re-filter (<0.3s, zero AI re-scan) & session auto-save
        self._refilter_timer = QTimer(self)
        self._refilter_timer.setSingleShot(True)
        self._refilter_timer.setInterval(250)
        self._refilter_timer.timeout.connect(self._apply_instant_refilter)

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(500)
        self._autosave_timer.timeout.connect(self._save_session_now)

        self._build_menu_bar()
        self._build_ui()
        self._install_global_shortcuts()
        self._sync_linked_sliders()
        self._retranslate_all()
        self._refresh_model_status()

    # ------------------------------------------------------------------
    # Native System Menu Bar (Windows Help -> About / macOS App -> About)
    # ------------------------------------------------------------------
    def _build_menu_bar(self) -> None:
        menubar = self.menuBar()
        help_menu = menubar.addMenu("&Help")

        self.act_about = QAction(f"About {APP_NAME}", self)
        self.act_about.setMenuRole(QAction.MenuRole.AboutRole)
        self.act_about.triggered.connect(self._open_about_dialog)
        help_menu.addAction(self.act_about)

        self.act_update = QAction("Check for Updates...", self)
        self.act_update.triggered.connect(self._check_for_updates)
        help_menu.addAction(self.act_update)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Left Sidebar
        sidebar = QFrame()
        sidebar.setObjectName("Sidebar")
        sidebar.setFixedWidth(258)
        sb_layout = QVBoxLayout(sidebar)
        sb_layout.setContentsMargins(14, 18, 14, 14)
        sb_layout.setSpacing(7)

        lbl_brand = QLabel(f"📷  {APP_NAME}")
        lbl_brand.setStyleSheet("font-size: 20px; font-weight: 800; color: #FFFFFF; padding: 4px 6px 0px 6px;")
        self.lbl_version = QLabel(f"PickLab_ver{APP_VERSION}")
        self.lbl_version.setStyleSheet(
            "font-size: 11px; font-weight: 700; color: #60A5FA; padding: 0px 6px 2px 6px;"
        )
        self.lbl_tagline = QLabel()
        self.lbl_tagline.setObjectName("Subtitle")
        self.lbl_tagline.setStyleSheet("padding: 0 6px 10px 6px;")
        sb_layout.addWidget(lbl_brand)
        sb_layout.addWidget(self.lbl_version)
        sb_layout.addWidget(self.lbl_tagline)

        # Navigation buttons (exact order: Ingest -> All Photos -> Bad -> Best -> Raw Pick)
        self.btn_nav_ingest = QPushButton()
        self.btn_nav_ingest.setObjectName("NavButton")
        self.btn_nav_ingest.clicked.connect(lambda: self._switch_page(self.PAGE_INGEST))

        self.btn_nav_all = QPushButton()
        self.btn_nav_all.setObjectName("NavButton")
        self.btn_nav_all.setEnabled(False)
        self.btn_nav_all.clicked.connect(lambda: self._switch_page(self.PAGE_ALL))

        self.btn_nav_bad = QPushButton()
        self.btn_nav_bad.setObjectName("NavButton")
        self.btn_nav_bad.setEnabled(False)
        self.btn_nav_bad.clicked.connect(lambda: self._open_review_page(self.PAGE_BAD))

        self.btn_nav_best = QPushButton()
        self.btn_nav_best.setObjectName("NavButton")
        self.btn_nav_best.setEnabled(False)
        self.btn_nav_best.clicked.connect(lambda: self._open_review_page(self.PAGE_BEST))

        self.btn_nav_raw = QPushButton()
        self.btn_nav_raw.setObjectName("NavButton")
        self.btn_nav_raw.clicked.connect(lambda: self._switch_page(self.PAGE_RAW))

        sb_layout.addWidget(self.btn_nav_ingest)
        sb_layout.addWidget(self.btn_nav_all)
        sb_layout.addWidget(self.btn_nav_bad)
        sb_layout.addWidget(self.btn_nav_best)
        sb_layout.addSpacing(4)
        sb_layout.addWidget(self.btn_nav_raw)

        sb_layout.addSpacing(10)

        # Sensitivity Settings button
        self.btn_settings = QPushButton()
        self.btn_settings.clicked.connect(self._open_sensitivity_settings)
        sb_layout.addWidget(self.btn_settings)

        # Language Switcher (Tiếng Việt / English)
        lang_row = QHBoxLayout()
        self.lbl_language = QLabel()
        self.lbl_language.setObjectName("Subtitle")
        self.combo_lang = QComboBox()
        self.combo_lang.addItem("Tiếng Việt", "vi")
        self.combo_lang.addItem("English", "en")
        self.combo_lang.setCurrentIndex(0 if self.settings.language == "vi" else 1)
        self.combo_lang.currentIndexChanged.connect(self._on_language_changed)
        lang_row.addWidget(self.lbl_language)
        lang_row.addWidget(self.combo_lang, stretch=1)
        sb_layout.addLayout(lang_row)

        sb_layout.addStretch()

        # AI Model Status Card
        model_card = QFrame()
        model_card.setObjectName("Card")
        mc_layout = QVBoxLayout(model_card)
        mc_layout.setContentsMargins(12, 10, 12, 10)
        mc_layout.setSpacing(5)

        self.lbl_ai_title = QLabel()
        self.lbl_ai_title.setStyleSheet("font-weight: 600; font-size: 12px;")
        self.lbl_face_ai_status = QLabel()
        self.lbl_face_ai_status.setObjectName("Subtitle")
        self.lbl_aes_ai_status = QLabel()
        self.lbl_aes_ai_status.setObjectName("Subtitle")

        self.btn_download_models = QPushButton()
        self.btn_download_models.clicked.connect(self._download_face_models)

        mc_layout.addWidget(self.lbl_ai_title)
        mc_layout.addWidget(self.lbl_face_ai_status)
        mc_layout.addWidget(self.lbl_aes_ai_status)
        mc_layout.addWidget(self.btn_download_models)
        sb_layout.addWidget(model_card)

        # Bottom utility row: Check Update & About
        self.btn_check_update = QPushButton()
        self.btn_check_update.clicked.connect(self._check_for_updates)
        self.btn_about = QPushButton()
        self.btn_about.clicked.connect(self._open_about_dialog)
        sb_layout.addWidget(self.btn_check_update)
        sb_layout.addWidget(self.btn_about)

        # Prevent sidebar controls from EVER stealing Space/Del/1/2/0/Arrow focus!
        for w in (
            self.btn_nav_ingest, self.btn_nav_all, self.btn_nav_bad, self.btn_nav_best,
            self.btn_nav_raw, self.btn_settings, self.combo_lang, self.btn_download_models,
            self.btn_check_update, self.btn_about,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        main_layout.addWidget(sidebar)

        # Main Stacked Content Area
        self.stack = QStackedWidget()
        self.page_ingest = IngestionPanel(self)
        self.page_all = AllPhotosView(self.thumb_cache, self)
        self.page_bad = ReviewBadView(self.thumb_cache, self)
        self.page_best = ReviewBestView(self.thumb_cache, self)
        self.page_raw = RawPickView(self.thumb_cache, self)

        self.stack.addWidget(self.page_ingest)
        self.stack.addWidget(self.page_all)
        self.stack.addWidget(self.page_bad)
        self.stack.addWidget(self.page_best)
        self.stack.addWidget(self.page_raw)
        main_layout.addWidget(self.stack, stretch=1)

        # Wire Ingestion signals
        self.page_ingest.staging_completed.connect(self._on_staging_completed)
        self.page_ingest.request_analyze_all.connect(self._run_unified_analysis)
        self.page_ingest.request_reanalyze.connect(self._reanalyze_from_scratch)

        # Wire All Photos signals
        self.page_all.filter_sort_changed.connect(lambda _f, _s: self._refresh_all_photos_view())
        self.page_all.set_status_requested.connect(self._on_manual_status_set)
        self.page_all.toggle_status_requested.connect(self._on_manual_status_toggle)
        self.page_all.check_changed.connect(self._on_check_changed)
        self.page_all.checks_batch_changed.connect(self._on_checks_batch_changed)
        self.page_all.photos_deleted.connect(self._on_photos_deleted)
        self.page_all.send_to_raw_pick_requested.connect(self._on_send_to_raw_pick)
        self.page_all.reanalyze_requested.connect(self._reanalyze_from_scratch)

        # Wire Bad Photos signals
        self.page_bad.max_ratio_changed.connect(self._on_bad_ratio_changed)
        self.page_bad.prioritize_eyes_changed.connect(self._on_prioritize_eyes_changed)
        self.page_bad.severity_filter_changed.connect(self._on_severity_filter_changed)
        self.page_bad.check_changed.connect(self._on_check_changed)
        self.page_bad.checks_batch_changed.connect(self._on_checks_batch_changed)
        self.page_bad.photos_deleted.connect(self._on_photos_deleted)
        self.page_bad.photos_kept.connect(self._on_photos_kept)

        # Wire Best Photos signals
        self.page_best.best_ratio_changed.connect(self._on_best_ratio_changed)
        self.page_best.check_changed.connect(self._on_check_changed)
        self.page_best.checks_batch_changed.connect(self._on_checks_batch_changed)
        self.page_best.photos_deleted.connect(self._on_photos_deleted)
        self.page_best.send_to_raw_pick_requested.connect(self._on_send_to_raw_pick)

        # Status bar with live permanent partition summary on the right
        self.status_bar = QStatusBar(self)
        self.lbl_status_summary = QLabel("")
        self.lbl_status_summary.setStyleSheet(
            "color: #93C5FD; font-weight: 600; padding: 0 10px;"
        )
        self.status_bar.addPermanentWidget(self.lbl_status_summary)
        self.setStatusBar(self.status_bar)

        self._switch_page(self.PAGE_INGEST)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if self._autosave_timer.isActive():
            self._autosave_timer.stop()
        self._save_session_now()
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Centralized Window Shortcuts (Zero Focus-Stealing!)
    # ------------------------------------------------------------------
    def _is_typing_in_text_input(self) -> bool:
        fw = QApplication.focusWidget()
        return isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit))

    def _install_global_shortcuts(self) -> None:
        bindings = [
            (Qt.Key.Key_Space, self._on_global_space),
            (Qt.Key.Key_Delete, self._on_global_delete),
            (Qt.Key.Key_Backspace, self._on_global_delete),
            (Qt.Key.Key_1, lambda: self._on_all_photos_status_key("toggle_good")),
            (Qt.Key.Key_P, lambda: self._on_all_photos_status_key("toggle_good")),
            (Qt.Key.Key_2, lambda: self._on_all_photos_status_key("toggle_bad")),
            (Qt.Key.Key_X, lambda: self._on_all_photos_status_key("toggle_bad")),
            (Qt.Key.Key_0, lambda: self._on_all_photos_status_key("reset_normal")),
        ]
        for key, slot in bindings:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

    def _on_global_space(self) -> None:
        if self._is_typing_in_text_input():
            return
        idx = self.stack.currentIndex()
        if idx == self.PAGE_ALL:
            self.page_all.handle_space_shortcut()
        elif idx == self.PAGE_BAD:
            self.page_bad.handle_space_shortcut()
        elif idx == self.PAGE_BEST:
            self.page_best.handle_space_shortcut()
        elif idx == self.PAGE_RAW:
            cur = self.page_raw.grid.currentIndex()
            if cur.isValid():
                self.page_raw._on_toggle_check(cur.row())

    def _on_global_delete(self) -> None:
        if self._is_typing_in_text_input():
            return
        idx = self.stack.currentIndex()
        if idx == self.PAGE_ALL:
            self.page_all.handle_delete_shortcut()
        elif idx == self.PAGE_BAD:
            self.page_bad.handle_delete_shortcut()
        elif idx == self.PAGE_BEST:
            self.page_best.handle_delete_shortcut()

    def _on_all_photos_status_key(self, action: str) -> None:
        if self._is_typing_in_text_input():
            return
        if self.stack.currentIndex() == self.PAGE_ALL:
            self.page_all.handle_status_shortcut(action)

    # ------------------------------------------------------------------
    # About Dialog & GitHub Releases Auto-Updater
    # ------------------------------------------------------------------
    def _open_about_dialog(self) -> None:
        dlg = AboutDialog(on_check_update=self._check_for_updates, parent=self)
        dlg.exec()

    def _check_for_updates(self) -> None:
        dlg = TaskProgressDialog(
            title="Kiểm tra cập nhật (Auto-Update)",
            subtitle=f"Đang kiểm tra phiên bản mới trên GitHub (hiện tại: v{APP_VERSION})...",
            task_fn=lambda prog, _cancel: check_for_updates(timeout=15),
            parent=self,
        )
        dlg.run_and_wait()
        if dlg.was_cancelled:
            return
        if dlg.error_message:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle("Không thể kiểm tra cập nhật")
            box.setText(dlg.error_message)
            btn_open = box.addButton("Mở trang GitHub Releases", QMessageBox.ButtonRole.ActionRole)
            box.addButton("Đóng", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            if box.clickedButton() == btn_open:
                QDesktopServices.openUrl(QUrl(GITHUB_RELEASES_URL))
            return

        rel: Optional[ReleaseInfo] = dlg.task_result
        if rel is None or not rel.is_newer:
            QMessageBox.information(
                self,
                "PickLab đã là bản mới nhất",
                f"Bạn đang sử dụng phiên bản mới nhất (v{APP_VERSION}).",
            )
            return

        notes = rel.release_notes[:900] if rel.release_notes else "Cải thiện độ chính xác AI và sửa lỗi."
        size_txt = f" ({rel.asset_size / (1024 * 1024):.1f} MB)" if rel.asset_size > 0 else ""
        msg = (
            f"Đã có phiên bản mới: v{rel.version} ({rel.title})\n"
            f"Phiên bản hiện tại: v{APP_VERSION}\n\n"
            f"Ghi chú thay đổi:\n{notes}\n\n"
            f"File cài đặt: {rel.asset_name or 'Xem trên GitHub'}{size_txt}\n\n"
            "Bạn có muốn tải về và cập nhật ngay không?"
        )
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle(f"Có bản cập nhật mới v{rel.version}")
        box.setText(msg)
        btn_now = box.addButton("Cập nhật ngay", QMessageBox.ButtonRole.AcceptRole)
        btn_web = box.addButton("Mở trang tải về", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Để sau", QMessageBox.ButtonRole.RejectRole)
        box.exec()

        clicked = box.clickedButton()
        if clicked == btn_web:
            QDesktopServices.openUrl(QUrl(rel.html_url))
            return
        if clicked != btn_now:
            return

        if not rel.asset_url:
            QDesktopServices.openUrl(QUrl(rel.html_url))
            return

        dl_dlg = TaskProgressDialog(
            title=f"Đang tải PickLab v{rel.version}",
            subtitle=f"Đang tải {rel.asset_name}...",
            task_fn=lambda prog, cancel: download_update_asset(rel, progress_cb=prog, cancel_check=cancel),
            parent=self,
        )
        dl_dlg.run_and_wait()
        if dl_dlg.was_cancelled:
            return
        if dl_dlg.error_message or not dl_dlg.task_result:
            QMessageBox.warning(
                self,
                "Lỗi tải bản cập nhật",
                f"Không tải được file cập nhật:\n{dl_dlg.error_message}\n\nĐang mở trang GitHub Releases...",
            )
            QDesktopServices.openUrl(QUrl(rel.html_url))
            return

        try:
            should_exit = launch_installer(dl_dlg.task_result)
            if should_exit:
                QApplication.quit()
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "Lỗi mở trình cài đặt", str(exc))

    # ------------------------------------------------------------------
    # i18n, Badges, Status Bar Summary & Settings
    # ------------------------------------------------------------------
    def _on_language_changed(self, _index: int) -> None:
        lang = self.combo_lang.currentData()
        if not lang:
            return
        self.settings.language = lang
        set_language(lang)
        self.settings.save()
        self._retranslate_all()

    def _update_sidebar_badges(self) -> None:
        total, good, bad, normal = self.state.counts()
        all_suffix = f"  ({total:,})" if total > 0 else ""
        show_split = self.state.has_analysis or good > 0 or bad > 0
        bad_suffix = f"  ({bad:,})" if show_split else ""
        best_suffix = f"  ({good:,})" if show_split else ""

        self.btn_nav_all.setText(f"{tr('nav_all')}{all_suffix}")
        self.btn_nav_bad.setText(f"{tr('nav_bad')}{bad_suffix}")
        self.btn_nav_best.setText(f"{tr('nav_best')}{best_suffix}")

        if total > 0:
            self.lbl_status_summary.setText(
                tr("status_summary", total=total, good=good, bad=bad, normal=normal)
            )
        else:
            self.lbl_status_summary.setText("")

    def _retranslate_all(self) -> None:
        self.setWindowTitle(tr("app_title"))
        self.lbl_tagline.setText(tr("tagline"))
        self.btn_nav_ingest.setText(tr("nav_ingest"))
        self._update_sidebar_badges()
        self.btn_nav_raw.setText(tr("nav_raw_pick"))
        self.btn_settings.setText(tr("btn_settings"))
        self.lbl_language.setText(tr("lbl_language"))
        self.lbl_ai_title.setText(tr("ai_engine_title"))
        self.btn_download_models.setText(tr("btn_download_models"))
        self.btn_check_update.setText(tr("btn_check_update"))
        self.btn_about.setText(tr("btn_about"))

        self.page_ingest.retranslate_ui()
        self.page_all.retranslate_ui()
        self.page_bad.retranslate_ui()
        self.page_best.retranslate_ui()
        self.page_raw.retranslate_ui()
        self._refresh_model_status()
        if self.state.working_dir is None:
            self.status_bar.showMessage(tr("status_ready"))

    def _open_sensitivity_settings(self) -> None:
        dlg = SensitivitySettingsDialog(self.settings, parent=self)
        dlg.live_settings_changed.connect(self._on_live_sensitivity_changed)
        if dlg.exec():
            if self.state.has_analysis:
                self._apply_instant_refilter()
            self.status_bar.showMessage(
                f"Đã cập nhật độ nhạy (Blur={self.settings.blur_sensitivity}/10, "
                f"Blink={self.settings.blink_sensitivity}/10, "
                f"Gaze/Expr={self.settings.gaze_expr_sensitivity}/10, "
                f"Exposure={self.settings.exposure_sensitivity}/10)",
                5000,
            )

    def _on_live_sensitivity_changed(self) -> None:
        if self.state.has_analysis:
            self._apply_instant_refilter(save_session=False)

    # ------------------------------------------------------------------
    # Navigation & Model Status
    # ------------------------------------------------------------------
    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for idx, btn in enumerate(
            (self.btn_nav_ingest, self.btn_nav_all, self.btn_nav_bad, self.btn_nav_best, self.btn_nav_raw)
        ):
            btn.setProperty("active", idx == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        if index == self.PAGE_ALL:
            self.page_all.grid.setFocus()
        elif index == self.PAGE_BAD:
            self.page_bad.grid.setFocus()
        elif index == self.PAGE_BEST:
            self.page_best.grid.setFocus()

    def _refresh_model_status(self) -> None:
        det_ok = get_model_path("face_detector") is not None
        lm_ok = get_model_path("face_landmarker") is not None
        aes_ok = get_model_path("aesthetic_onnx") is not None

        if det_ok and lm_ok:
            self.lbl_face_ai_status.setText(tr("face_ai_ready"))
            self.lbl_face_ai_status.setStyleSheet("color: #86EFAC; font-size: 12px;")
            self.btn_download_models.setVisible(False)
        else:
            self.lbl_face_ai_status.setText(tr("face_ai_missing"))
            self.lbl_face_ai_status.setStyleSheet("color: #FCD34D; font-size: 12px;")
            self.btn_download_models.setVisible(True)

        if aes_ok:
            self.lbl_aes_ai_status.setText(tr("aes_ai_onnx"))
            self.lbl_aes_ai_status.setStyleSheet("color: #86EFAC; font-size: 12px;")
        else:
            self.lbl_aes_ai_status.setText(tr("aes_ai_cv"))
            self.lbl_aes_ai_status.setStyleSheet("color: #93C5FD; font-size: 12px;")

    def _download_face_models(self) -> bool:
        missing = [k for k in ("face_detector", "face_landmarker") if get_model_path(k) is None]
        if not missing:
            self._refresh_model_status()
            return True

        def _task(prog, cancel):
            for idx, key in enumerate(missing, start=1):
                def _dl_cb(filename: str, done_b: int, total_b: int) -> None:
                    prog(
                        done_b // 1024,
                        max(1, total_b // 1024),
                        f"[{idx}/{len(missing)}] {filename} ({done_b // 1024:,} KB)",
                    )

                download_model(key, progress_cb=_dl_cb, cancel_check=cancel)
            return True

        dlg = TaskProgressDialog(
            title=tr("btn_download_models"),
            subtitle="Downloading MediaPipe FaceDetector + FaceLandmarker (~4.0 MB)...",
            task_fn=_task,
            parent=self,
        )
        ok = dlg.run_and_wait()
        self._refresh_model_status()
        if dlg.error_message:
            QMessageBox.warning(self, "Model Download Error", dlg.error_message)
            return False
        return ok

    # ------------------------------------------------------------------
    # Linked Ceiling Synchronization & Auto-Save Session
    # ------------------------------------------------------------------
    def _sync_linked_sliders(self) -> None:
        """Keep Bad% and Best% sliders strictly synced to `Max Good + Max Bad = 100% / Total JPG`."""
        bad_pct = max(0, min(95, int(round(self.settings.max_bad_ratio * 100.0))))
        max_best_pct = self.state.compute_max_best_pct(self.settings)

        if self.settings.best_at_max:
            best_pct = max_best_pct
            self.settings.best_ratio = max_best_pct / 100.0
        else:
            best_pct = max(min(5, max_best_pct), min(max_best_pct, int(round(self.settings.best_ratio * 100.0))))
            self.settings.best_ratio = best_pct / 100.0

        self.page_bad.set_bad_ratio_value(bad_pct)
        self.page_bad.set_prioritize_eyes_value(self.settings.prioritize_eye_defects)
        self.page_best.set_max_best_ceiling(max_best_pct, current_pct=best_pct, is_at_max=self.settings.best_at_max)

    def _schedule_autosave(self) -> None:
        if self.state.working_dir is not None and self.state.total_count > 0:
            self._autosave_timer.start()

    def _save_session_now(self) -> None:
        if self.state.working_dir is not None and self.state.total_count > 0:
            self.state.save_session(self.settings)

    # ------------------------------------------------------------------
    # Staging, Auto-Restore Session & Unified Single-Pass "LỌC ẢNH"
    # ------------------------------------------------------------------
    def _on_staging_completed(self, working_dir: Path, staged_files: List[Path]) -> None:
        self.thumb_cache.clear_memory()
        restored_full, restored_count = self.state.load_workspace(
            working_dir,
            staged_files,
            self.settings,
            try_restore_session=True,
        )

        has_files = self.state.total_count > 0
        self.btn_nav_all.setEnabled(has_files)
        self.btn_nav_bad.setEnabled(has_files)
        self.btn_nav_best.setEnabled(has_files)

        self._sync_linked_sliders()
        self._refresh_all_views()

        self.page_ingest.set_session_status(
            restored=(restored_count > 0),
            restored_count=restored_count,
            total_count=len(staged_files),
        )

        if restored_full:
            self.status_bar.showMessage(
                tr("session_restored", count=restored_count, total=len(staged_files)),
                7000,
            )
        elif restored_count > 0:
            self.status_bar.showMessage(
                f"Đã khôi phục {restored_count:,}/{len(staged_files):,} ảnh từ phiên trước • Bấm 'LỌC ẢNH' để phân tích phần còn lại.",
                7000,
            )
        else:
            self.status_bar.showMessage(
                f"Sẵn sàng {len(staged_files):,} ảnh JPEG tại {working_dir} — có thể xem trước ở mục Tất Cả Ảnh.",
                6000,
            )

    def _reanalyze_from_scratch(self) -> None:
        if self.state.working_dir is None or self.state.total_count == 0:
            return
        ans = QMessageBox.question(
            self,
            tr("btn_reanalyze"),
            "Quét và phân tích AI lại toàn bộ ảnh từ đầu?\n"
            "Phiên đã lưu trước đó và các đánh dấu thủ công của thư mục này sẽ được đặt lại.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        self.state.delete_saved_session()
        self.state.clear_analysis_and_overrides()
        self._run_unified_analysis(force_fresh=True)

    def _run_unified_analysis(self, force_fresh: bool = False) -> bool:
        if self.state.working_dir is None or self.state.total_count == 0:
            QMessageBox.information(self, APP_NAME, tr("ingest_ready_wait"))
            return False

        files_to_analyze = (
            [p for p in self.state.all_paths() if p.exists()]
            if force_fresh
            else [p for p in self.state.unanalyzed_paths() if p.exists()]
        )

        if files_to_analyze:
            if get_model_path("face_detector") is None or get_model_path("face_landmarker") is None:
                ans = QMessageBox.question(
                    self,
                    tr("btn_download_models"),
                    "MediaPipe 2-Stage Face AI models (~4 MB) are not downloaded yet.\n"
                    "Download now for accurate Eye/Expression & Motion Blur detection?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self._download_face_models()

            analyzer = PhotoAnalyzer(self.settings)
            if analyzer._get_face_detector() is None or analyzer._get_face_landmarker(1) is None:
                QMessageBox.warning(
                    self,
                    "Cảnh báo AI Khuôn mặt",
                    "MediaPipe Face AI chưa khởi tạo được trên máy này.\n"
                    "Kết quả bắt lỗi nhắm mắt / liếc / trợn có thể bị thiếu.\n"
                    "Chi tiết đã được ghi trong thư mục logs của PickLab.",
                )

            dlg = TaskProgressDialog(
                title="LỌC ẢNH — Offline AI Pipeline",
                subtitle=f"Đang phân tích lỗi, độ nét, mắt/biểu cảm & thẩm mỹ cho {len(files_to_analyze):,} ảnh...",
                task_fn=lambda prog, cancel: analyzer.analyze_batch(
                    files_to_analyze, progress_cb=prog, cancel_check=cancel
                ),
                parent=self,
            )
            dlg.run_and_wait()
            if dlg.error_message:
                QMessageBox.critical(self, "AI Analysis Error", dlg.error_message)
                return False

            results: List[AnalysisResult] = dlg.task_result or []
            if not results:
                return False

            self.state.set_analysis_results(results, self.settings, reset_overrides=force_fresh)
            self._save_session_now()
        else:
            self.state.recompute_partition(self.settings)

        self._sync_linked_sliders()
        self._refresh_all_views()
        self.page_ingest.set_session_status(
            restored=False,
            restored_count=self.state.total_count,
            total_count=self.state.total_count,
        )

        total, good, bad, normal = self.state.counts()
        self.status_bar.showMessage(
            f"Hoàn tất LỌC ẢNH ({total:,} ảnh) • Đẹp: {good:,} • Hỏng: {bad:,} • Bình thường: {normal:,}",
            6000,
        )
        self._switch_page(self.PAGE_BAD)
        return True

    def _open_review_page(self, page_idx: int) -> None:
        total, good, bad, _normal = self.state.counts()
        if not self.state.has_analysis:
            if (page_idx == self.PAGE_BAD and bad == 0) or (page_idx == self.PAGE_BEST and good == 0):
                if not self._run_unified_analysis():
                    return
        self._switch_page(page_idx)

    # ------------------------------------------------------------------
    # Real-Time Synchronized View Refreshing & Instant Re-Filter
    # ------------------------------------------------------------------
    def _refresh_all_photos_view(self) -> None:
        if self.state.working_dir is None:
            return
        items = self.state.get_all_photo_items(
            filter_mode=self.page_all.current_filter(),
            sort_mode=self.page_all.current_sort(),
        )
        self.page_all.set_data(self.state.working_dir, items, total_pool=self.state.total_count)

    def _refresh_bad_view(self) -> None:
        if self.state.working_dir is None:
            return
        bad_items = self.state.get_bad_photo_items(severity_filter=self._bad_severity_filter)
        self.page_bad.set_data(self.state.working_dir, bad_items, total_analyzed=self.state.total_count)

    def _refresh_best_view(self) -> None:
        if self.state.working_dir is None:
            return
        best_items = self.state.get_best_photo_items()
        self.page_best.set_data(
            self.state.working_dir,
            best_items,
            total_analyzed=self.state.total_count,
            max_good_count=self.state.max_good_count(),
        )

    def _refresh_all_views(self) -> None:
        self._refresh_all_photos_view()
        self._refresh_bad_view()
        self._refresh_best_view()
        self._update_sidebar_badges()

    def _apply_instant_refilter(self, save_session: bool = True) -> None:
        """Re-evaluate partition in <0.3s using cached raw metrics without re-running AI."""
        self.state.recompute_partition(self.settings)
        self._sync_linked_sliders()
        self._refresh_all_views()
        if save_session:
            self.settings.save()
            self._schedule_autosave()

    # ------------------------------------------------------------------
    # Slider, Filter & Manual Sync Handlers
    # ------------------------------------------------------------------
    def _on_bad_ratio_changed(self, ratio: float) -> None:
        self.settings.max_bad_ratio = max(0.0, min(0.95, float(ratio)))
        if not self.state.has_analysis:
            # Pre-analysis linked ceiling: Max Best % = 100% - Max Bad %
            self._sync_linked_sliders()
            self.settings.save()
            return
        self._refilter_timer.start()

    def _on_prioritize_eyes_changed(self, enabled: bool) -> None:
        self.settings.prioritize_eye_defects = enabled
        self.settings.save()
        if self.state.has_analysis:
            self._apply_instant_refilter()

    def _on_severity_filter_changed(self, filter_mode: str) -> None:
        self._bad_severity_filter = filter_mode
        self._refresh_bad_view()

    def _on_best_ratio_changed(self, ratio: float, is_at_max: bool) -> None:
        self.settings.best_ratio = max(0.0, min(1.0, float(ratio)))
        self.settings.best_at_max = bool(is_at_max)
        if not self.state.has_analysis:
            # Keep Max Bad % + Max Best % <= 100%
            best_pct = int(round(self.settings.best_ratio * 100.0))
            bad_pct = int(round(self.settings.max_bad_ratio * 100.0))
            if bad_pct + best_pct > 100:
                self.settings.max_bad_ratio = max(0.0, (100 - best_pct) / 100.0)
                self._sync_linked_sliders()
            self.settings.save()
            return
        self._refilter_timer.start()

    def _on_check_changed(self, path: Path, checked: bool) -> None:
        self.state.set_checked(path, checked)
        # Keep non-active views synced with the checked toggle
        cur = self.stack.currentIndex()
        if cur != self.PAGE_ALL:
            self._refresh_all_photos_view()
        if cur != self.PAGE_BAD:
            self._refresh_bad_view()
        if cur != self.PAGE_BEST:
            self._refresh_best_view()
        self._schedule_autosave()

    def _on_checks_batch_changed(self, paths: List[Path], checked: bool) -> None:
        self.state.set_many_checked(paths, checked)
        cur = self.stack.currentIndex()
        if cur != self.PAGE_ALL:
            self._refresh_all_photos_view()
        if cur != self.PAGE_BAD:
            self._refresh_bad_view()
        if cur != self.PAGE_BEST:
            self._refresh_best_view()
        self._schedule_autosave()

    def _on_manual_status_set(self, paths: List[Path], target_status: str) -> None:
        changed = self.state.set_manual_status(paths, target_status, self.settings)
        if changed:
            self._sync_linked_sliders()
            self._refresh_all_views()
            self._schedule_autosave()
            label = {
                "good": tr("badge_status_good"),
                "bad": tr("badge_status_bad"),
                "normal": tr("badge_status_normal"),
            }.get(target_status, target_status)
            self.status_bar.showMessage(f"Đã cập nhật {changed:,} ảnh → {label}", 4000)

    def _on_manual_status_toggle(self, path: Path, target_status: str) -> None:
        new_st = self.state.toggle_manual_status(path, target_status, self.settings)
        if new_st is not None:
            self._sync_linked_sliders()
            self._refresh_all_views()
            self._schedule_autosave()

    def _on_photos_deleted(self, deleted_paths: List[Path]) -> None:
        self.state.remove_deleted(deleted_paths, self.settings)
        self._sync_linked_sliders()
        self._refresh_all_views()
        self._save_session_now()
        self.status_bar.showMessage(
            f"Đã chuyển {len(deleted_paths):,} ảnh vào Thùng rác & ghi Log TXT.",
            5000,
        )

    def _on_photos_kept(self, kept_paths: List[Path]) -> None:
        """Clicking 'Giữ lại' in Bad Photos clears defects & moves photos into Best Photos."""
        self.state.set_manual_status(kept_paths, STATUS_GOOD, self.settings)
        self._sync_linked_sliders()
        self._refresh_all_views()
        self._save_session_now()
        self.status_bar.showMessage(
            f"Đã giữ lại {len(kept_paths):,} ảnh (đã xóa lỗi & chuyển sang mục Ảnh Đẹp).",
            5000,
        )

    # ------------------------------------------------------------------
    # 1-Click Send to Raw Pick
    # ------------------------------------------------------------------
    def _on_send_to_raw_pick(self, filenames: List[str]) -> None:
        names = list(filenames)
        if not names:
            names = [p.name for p in self.state.paths_by_status(STATUS_GOOD)]
        if not names:
            QMessageBox.information(
                self,
                "Raw Pick",
                "Chưa có ảnh nào được tick chọn hoặc nằm trong mục Ảnh Đẹp để gửi sang Raw Pick.",
            )
            return
        self.page_raw.load_filenames_and_match(names)
        self._switch_page(self.PAGE_RAW)
        self.status_bar.showMessage(
            f"Đã nạp {len(names):,} tên ảnh sang tab Raw Pick.",
            5000,
        )
