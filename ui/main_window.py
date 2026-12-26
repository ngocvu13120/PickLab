"""Main Application Window orchestrating Single-Pass 'LỌC ẢNH', Bad/Best, Raw Pick, Auto-Update, About & Shortcuts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Set

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence, QShortcut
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

from core.analyzer import (
    PhotoAnalyzer,
    apply_settings_to_result,
    mark_photo_kept,
    select_bad_photos,
    select_best_photos,
)
from core.i18n import set_language, tr
from core.model_manager import download_model, get_model_path
from core.models import AnalysisResult, CullSettings
from core.thumbnail_cache import ThumbnailCache
from core.updater import ReleaseInfo, check_for_updates, download_update_asset, launch_installer
from core.version import APP_NAME, APP_VERSION, GITHUB_RELEASES_URL
from ui.about_dialog import AboutDialog
from ui.ingestion_panel import IngestionPanel
from ui.progress_dialog import TaskProgressDialog
from ui.raw_pick_view import RawPickView
from ui.review_bad_view import ReviewBadView
from ui.review_best_view import ReviewBestView
from ui.settings_dialog import SensitivitySettingsDialog


class MainWindow(QMainWindow):
    """PickLab Desktop Main Window."""

    def __init__(self) -> None:
        super().__init__()
        self.settings = CullSettings.load()
        set_language(self.settings.language)

        self.resize(1420, 880)
        self.setMinimumSize(1060, 680)

        self.thumb_cache = ThumbnailCache(thumb_size=self.settings.thumbnail_size, parent=self)

        self._working_dir: Optional[Path] = None
        self._staged_files: List[Path] = []
        self._analysis_by_path: Dict[Path, AnalysisResult] = {}
        self._kept_paths: Set[Path] = set()
        self._bad_count: int = 0
        self._best_count: int = 0
        self._bad_severity_filter: str = "all"

        self._build_menu_bar()
        self._build_ui()
        self._install_global_shortcuts()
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
        sidebar.setFixedWidth(256)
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

        self.btn_nav_ingest = QPushButton()
        self.btn_nav_ingest.setObjectName("NavButton")
        self.btn_nav_ingest.clicked.connect(lambda: self._switch_page(0))

        self.btn_nav_bad = QPushButton()
        self.btn_nav_bad.setObjectName("NavButton")
        self.btn_nav_bad.setEnabled(False)
        self.btn_nav_bad.clicked.connect(lambda: self._open_review_page(1))

        self.btn_nav_best = QPushButton()
        self.btn_nav_best.setObjectName("NavButton")
        self.btn_nav_best.setEnabled(False)
        self.btn_nav_best.clicked.connect(lambda: self._open_review_page(2))

        self.btn_nav_raw = QPushButton()
        self.btn_nav_raw.setObjectName("NavButton")
        self.btn_nav_raw.clicked.connect(lambda: self._switch_page(3))

        sb_layout.addWidget(self.btn_nav_ingest)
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

        # Prevent sidebar controls from EVER stealing Space/Del/Arrow focus!
        for w in (
            self.btn_nav_ingest, self.btn_nav_bad, self.btn_nav_best, self.btn_nav_raw,
            self.btn_settings, self.combo_lang, self.btn_download_models,
            self.btn_check_update, self.btn_about,
        ):
            w.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        main_layout.addWidget(sidebar)

        # Main Stacked Content Area
        self.stack = QStackedWidget()
        self.page_ingest = IngestionPanel(self)
        self.page_bad = ReviewBadView(self.thumb_cache, self)
        self.page_best = ReviewBestView(self.thumb_cache, self)
        self.page_raw = RawPickView(self.thumb_cache, self)

        self.page_bad.slider_ratio.setValue(int(round(self.settings.max_bad_ratio * 100)))
        self.page_bad.chk_prioritize_eyes.setChecked(self.settings.prioritize_eye_defects)
        self.page_best.slider_ratio.setValue(int(round(self.settings.best_ratio * 100)))

        self.stack.addWidget(self.page_ingest)
        self.stack.addWidget(self.page_bad)
        self.stack.addWidget(self.page_best)
        self.stack.addWidget(self.page_raw)
        main_layout.addWidget(self.stack, stretch=1)

        # Wire signals
        self.page_ingest.staging_completed.connect(self._on_staging_completed)
        self.page_ingest.request_analyze_all.connect(self._run_unified_analysis)

        self.page_bad.max_ratio_changed.connect(self._on_bad_ratio_changed)
        self.page_bad.prioritize_eyes_changed.connect(self._on_prioritize_eyes_changed)
        self.page_bad.severity_filter_changed.connect(self._on_severity_filter_changed)
        self.page_bad.photos_deleted.connect(self._on_photos_deleted)
        self.page_bad.photos_kept.connect(self._on_photos_kept)

        self.page_best.best_ratio_changed.connect(self._on_best_ratio_changed)
        self.page_best.photos_deleted.connect(self._on_photos_deleted)

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        self._switch_page(0)

    # ------------------------------------------------------------------
    # Centralized Window Shortcuts (Zero Focus-Stealing!)
    # ------------------------------------------------------------------
    def _is_typing_in_text_input(self) -> bool:
        fw = QApplication.focusWidget()
        return isinstance(fw, (QLineEdit, QPlainTextEdit, QTextEdit))

    def _install_global_shortcuts(self) -> None:
        sc_space = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        sc_space.setContext(Qt.ShortcutContext.WindowShortcut)
        sc_space.activated.connect(self._on_global_space)

        for del_key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            sc_del = QShortcut(QKeySequence(del_key), self)
            sc_del.setContext(Qt.ShortcutContext.WindowShortcut)
            sc_del.activated.connect(self._on_global_delete)

    def _on_global_space(self) -> None:
        if self._is_typing_in_text_input():
            return
        idx = self.stack.currentIndex()
        if idx == 1:
            self.page_bad.handle_space_shortcut()
        elif idx == 2:
            self.page_best.handle_space_shortcut()
        elif idx == 3:
            cur = self.page_raw.grid.currentIndex()
            if cur.isValid():
                self.page_raw._on_toggle_check(cur.row())

    def _on_global_delete(self) -> None:
        if self._is_typing_in_text_input():
            return
        idx = self.stack.currentIndex()
        if idx == 1:
            self.page_bad.handle_delete_shortcut()
        elif idx == 2:
            self.page_best.handle_delete_shortcut()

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
    # i18n, Badges & Settings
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
        bad_suffix = f"  ({self._bad_count:,})" if self._analysis_by_path else ""
        best_suffix = f"  ({self._best_count:,})" if self._analysis_by_path else ""
        self.btn_nav_bad.setText(f"{tr('nav_bad')}{bad_suffix}")
        self.btn_nav_best.setText(f"{tr('nav_best')}{best_suffix}")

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
        self.page_bad.retranslate_ui()
        self.page_best.retranslate_ui()
        self.page_raw.retranslate_ui()
        self._refresh_model_status()
        if not self._working_dir:
            self.status_bar.showMessage(tr("status_ready"))

    def _open_sensitivity_settings(self) -> None:
        dlg = SensitivitySettingsDialog(self.settings, parent=self)
        if dlg.exec() and self._analysis_by_path:
            for res in self._analysis_by_path.values():
                apply_settings_to_result(res, self.settings)
            self._refresh_bad_view()
            self._refresh_best_view()
            self.status_bar.showMessage(
                f"Đã cập nhật độ nhạy (Blur={self.settings.blur_sensitivity}/10, "
                f"Blink={self.settings.blink_sensitivity}/10, "
                f"Gaze/Expr={self.settings.gaze_expr_sensitivity}/10, "
                f"Exposure={self.settings.exposure_sensitivity}/10)"
            )

    # ------------------------------------------------------------------
    # Navigation & Model Status
    # ------------------------------------------------------------------
    def _switch_page(self, index: int) -> None:
        self.stack.setCurrentIndex(index)
        for idx, btn in enumerate(
            (self.btn_nav_ingest, self.btn_nav_bad, self.btn_nav_best, self.btn_nav_raw)
        ):
            btn.setProperty("active", idx == index)
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        # Keep keyboard focus on the active photo grid so Arrow/Space/Del work immediately
        if index == 1:
            self.page_bad.grid.setFocus()
        elif index == 2:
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
    # Staging & Unified Single-Pass "LỌC ẢNH" Pipeline
    # ------------------------------------------------------------------
    def _on_staging_completed(self, working_dir: Path, staged_files: List[Path]) -> None:
        self._working_dir = working_dir
        self._staged_files = list(staged_files)
        self._analysis_by_path.clear()
        self._kept_paths.clear()
        self._bad_count = 0
        self._best_count = 0
        self.thumb_cache.clear_memory()

        has_files = len(self._staged_files) > 0
        self.btn_nav_bad.setEnabled(has_files)
        self.btn_nav_best.setEnabled(has_files)
        self._update_sidebar_badges()
        self.status_bar.showMessage(
            f"{len(self._staged_files):,} JPEG photos ready at {working_dir}"
        )

    def _run_unified_analysis(self) -> bool:
        if not self._working_dir or not self._staged_files:
            QMessageBox.information(self, APP_NAME, tr("ingest_ready_wait"))
            return False

        if not self._analysis_by_path:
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
            files_to_analyze = [p for p in self._staged_files if p.exists()]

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

            self._analysis_by_path = {r.file_path: r for r in results}

        self._refresh_bad_view()
        self._refresh_best_view()
        faces_photos = sum(1 for r in self._analysis_by_path.values() if r.face_count > 0)
        self.status_bar.showMessage(
            f"Hoàn tất LỌC ẢNH ({len(self._analysis_by_path):,} ảnh • Có khuôn mặt: {faces_photos:,}) • "
            f"Ảnh Hỏng: {self._bad_count:,} • Ảnh Đẹp: {self._best_count:,}"
        )
        self._switch_page(1)
        return True

    def _open_review_page(self, page_idx: int) -> None:
        if not self._analysis_by_path:
            if not self._run_unified_analysis():
                return
        self._switch_page(page_idx)

    def _refresh_bad_view(self) -> None:
        if self._working_dir is None:
            return
        all_results = [
            r for p, r in self._analysis_by_path.items()
            if p not in self._kept_paths and p.exists()
        ]
        total = max(1, len(self._analysis_by_path))
        bad_list = select_bad_photos(
            all_results,
            settings=self.settings,
            severity_filter=self._bad_severity_filter,
        )
        self._bad_count = len(bad_list)
        self.page_bad.set_data(self._working_dir, bad_list, total_analyzed=total)
        self._update_sidebar_badges()

    def _refresh_best_view(self) -> None:
        if self._working_dir is None:
            return
        all_results = [r for p, r in self._analysis_by_path.items() if p.exists()]
        best_list, vetoed_count = select_best_photos(all_results, settings=self.settings)
        self._best_count = len(best_list)
        self.page_best.set_data(
            self._working_dir,
            best_list,
            total_analyzed=len(all_results),
            vetoed_count=vetoed_count,
        )
        self._update_sidebar_badges()

    def _on_bad_ratio_changed(self, ratio: float) -> None:
        self.settings.max_bad_ratio = ratio
        self.settings.save()
        if self._analysis_by_path:
            self._refresh_bad_view()

    def _on_prioritize_eyes_changed(self, enabled: bool) -> None:
        self.settings.prioritize_eye_defects = enabled
        self.settings.save()
        if self._analysis_by_path:
            self._refresh_bad_view()

    def _on_severity_filter_changed(self, filter_mode: str) -> None:
        self._bad_severity_filter = filter_mode
        if self._analysis_by_path:
            self._refresh_bad_view()

    def _on_best_ratio_changed(self, ratio: float) -> None:
        self.settings.best_ratio = ratio
        self.settings.save()
        if self._analysis_by_path:
            self._refresh_best_view()

    def _on_photos_deleted(self, deleted_paths: List[Path]) -> None:
        for p in deleted_paths:
            self._analysis_by_path.pop(p, None)
            self._kept_paths.discard(p)
        self._refresh_bad_view()
        self._refresh_best_view()
        self.status_bar.showMessage(
            f"Đã chuyển {len(deleted_paths):,} ảnh vào Thùng rác & ghi Log TXT."
        )

    def _on_photos_kept(self, kept_paths: List[Path]) -> None:
        self._kept_paths.update(kept_paths)
        for p in kept_paths:
            res = self._analysis_by_path.get(p)
            if res is not None:
                mark_photo_kept(res, self.settings)
        self._refresh_bad_view()
        self._refresh_best_view()
        self.status_bar.showMessage(
            f"Đã giữ lại {len(kept_paths):,} ảnh (đã xóa lỗi & chuyển sang mục Ảnh Đẹp)."
        )
