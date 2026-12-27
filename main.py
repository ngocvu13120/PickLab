"""PickLab v1.0 — Cross-Platform Offline AI Photo Culling Desktop Application (Windows & macOS)."""

from __future__ import annotations

import datetime
import os
import sys
import traceback
from pathlib import Path

# Cross-platform stability for Windows & macOS (OpenMP, Apple Silicon MPS fallback, headless matplotlib for MediaPipe)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("MPLBACKEND", "Agg")

from core.paths import (
    APP_NAME,
    APP_VERSION,
    configure_offline_model_env,
    get_user_logs_dir,
    resource_path,
)


def _write_crash_log(exc_type, exc_value, exc_tb) -> Path:
    """Write full exception traceback into OS-writable user logs directory."""
    logs_dir = get_user_logs_dir()
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = logs_dir / f"crash_{stamp}.log"
    tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
    try:
        log_path.write_text(
            f"{APP_NAME} v{APP_VERSION} Crash Report ({stamp})\n"
            f"Platform: {sys.platform} | Python: {sys.version}\n"
            f"{'=' * 72}\n{tb_text}\n",
            encoding="utf-8",
        )
    except OSError:
        pass
    return log_path


def _show_fatal_dialog(exc_type, exc_value, exc_tb) -> None:
    """Display a friendly Qt error dialog instead of silently exiting (console=False)."""
    log_path = _write_crash_log(exc_type, exc_value, exc_tb)
    err_summary = f"{exc_type.__name__}: {exc_value}"
    try:
        from PySide6.QtWidgets import QApplication, QMessageBox

        app = QApplication.instance() or QApplication(sys.argv)
        QMessageBox.critical(
            None,
            f"{APP_NAME} — Lỗi khởi động / Startup Error",
            f"Ứng dụng gặp lỗi không mong muốn:\n\n{err_summary}\n\n"
            f"Chi tiết kỹ thuật đã được lưu tại:\n{log_path}",
        )
    except Exception:  # noqa: BLE001
        sys.stderr.write(f"[FATAL] {err_summary}\nCrash log: {log_path}\n")


def _run_self_test() -> int:
    """
    Headless diagnostic self-test (--self-test) used by CI & build verification to guarantee
    that the frozen PickLab.exe / PickLab.app loads MediaPipe FaceDetector, FaceLandmarker,
    OpenCV, rawpy, and detects bad photos without missing DLLs or broken paths.
    """
    import tempfile
    import numpy as np
    from PIL import Image
    from core.analyzer import PhotoAnalyzer, select_bad_photos
    from core.models import CullSettings

    lines = []

    def _log(msg: str) -> None:
        lines.append(msg)
        print(msg, flush=True)

    def _flush_log() -> None:
        try:
            (Path.cwd() / "self_test.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
        except OSError:
            pass

    try:
        from core.analyzer import HAS_MEDIAPIPE, MEDIAPIPE_IMPORT_ERROR

        _log(f"[SELF-TEST] {APP_NAME} v{APP_VERSION} (frozen={getattr(sys, 'frozen', False)})")
        _log(f"[SELF-TEST] HAS_MEDIAPIPE={HAS_MEDIAPIPE}")
        if MEDIAPIPE_IMPORT_ERROR:
            _log(f"[SELF-TEST] MEDIAPIPE_IMPORT_ERROR:\n{MEDIAPIPE_IMPORT_ERROR}")

        for rel in ("assets/models/blaze_face_short_range.tflite", "assets/models/face_landmarker.task"):
            mp_p = resource_path(rel)
            exists = mp_p.exists()
            size = mp_p.stat().st_size if exists else 0
            _log(f"[SELF-TEST] model_path={mp_p} exists={exists} size={size}")

        analyzer = PhotoAnalyzer(CullSettings())
        det = analyzer._get_face_detector()
        lm = analyzer._get_face_landmarker(1)
        _log(f"[SELF-TEST] has_face_ai={analyzer.has_face_ai} det_ok={det is not None} lm_ok={lm is not None}")
        if analyzer.last_mp_error:
            _log(f"[SELF-TEST] last_mp_error:\n{analyzer.last_mp_error}")
        if not (analyzer.has_face_ai and det is not None and lm is not None):
            _log("[SELF-TEST] FAILED: MediaPipe FaceDetector or FaceLandmarker failed to initialize!")
            _flush_log()
            return 2

        # Run real C++ MediaPipe inference on a dummy RGB image to prove all native DLLs/dylibs work
        import mediapipe as mp
        dummy_rgb = np.full((256, 256, 3), 128, dtype=np.uint8)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=dummy_rgb)
        det.detect(mp_img)
        lm.detect(mp_img)
        _log("[SELF-TEST] MediaPipe C++ inference (FaceDetector + FaceLandmarker) OK")

        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            photo_dir = td_path / "photos"
            sess_dir = td_path / "sessions"
            photo_dir.mkdir(parents=True, exist_ok=True)
            sess_dir.mkdir(parents=True, exist_ok=True)

            dark_path = photo_dir / "dark_blur.jpg"
            Image.fromarray(np.full((480, 640, 3), 6, dtype=np.uint8)).save(dark_path, quality=90)
            res = analyzer.analyze_photo(dark_path)
            bads = select_bad_photos([res], settings=analyzer.settings)
            _log(f"[SELF-TEST] dark_blur -> reasons={[r.value for r in res.bad_reasons]} bad_count={len(bads)}")
            if len(bads) != 1:
                _log("[SELF-TEST] FAILED: Expected dark_blur.jpg to be flagged as bad!")
                _flush_log()
                return 3

            # Verify StateManager mathematical invariant, manual sync, and session auto-save/restore
            from core.models import AnalysisResult, BadReason
            from core.state_manager import PhotoStateManager, STATUS_BAD, STATUS_GOOD, STATUS_NORMAL

            test_files = []
            for idx in range(10):
                fp = photo_dir / f"IMG_{idx:04d}.jpg"
                Image.fromarray(np.full((64, 64, 3), 120, dtype=np.uint8)).save(fp, quality=85)
                test_files.append(fp)

            cfg = CullSettings(max_bad_ratio=0.20, best_ratio=0.30, best_at_max=False)
            sm = PhotoStateManager(sessions_dir=sess_dir)
            sm.load_workspace(photo_dir, test_files, cfg, try_restore_session=False)

            # 1) Pre-analysis linked ceiling check: Max Bad % + Max Best % == 100%
            pre_max_best_pct = sm.compute_max_best_pct(cfg)
            if int(round(cfg.max_bad_ratio * 100)) + pre_max_best_pct != 100:
                _log(f"[SELF-TEST] FAILED: Pre-analysis ceiling mismatch: 20 + {pre_max_best_pct} != 100")
                _flush_log()
                return 4

            # 2) Post-analysis partition invariant check (2 bad + 8 clean)
            synth_results = []
            for idx, fp in enumerate(test_files):
                if idx < 2:
                    ar = AnalysisResult(
                        file_path=fp, width=64, height=64,
                        raw_underexposed=0.92, sharpness_raw=10.0,
                        technical_score=0.2, composition_score=0.3, artistic_score=0.3,
                    )
                else:
                    ar = AnalysisResult(
                        file_path=fp, width=64, height=64,
                        sharpness_raw=220.0, mean_luminance=130.0, subject_luminance=130.0,
                        technical_score=0.85, composition_score=0.80, artistic_score=0.80 - idx * 0.02,
                        exif_timestamp=1700000000.0 + idx * 120.0,
                    )
                synth_results.append(ar)

            cfg.best_at_max = True
            sm.set_analysis_results(synth_results, cfg, reset_overrides=True)
            total, good, bad, normal = sm.counts()
            good_set = set(sm.paths_by_status(STATUS_GOOD))
            bad_set = set(sm.paths_by_status(STATUS_BAD))
            _log(
                f"[SELF-TEST] Partition@Max -> total={total} good={good} bad={bad} "
                f"normal={normal} max_good={sm.max_good_count()} overlap={len(good_set & bad_set)}"
            )
            if (good_set & bad_set) or (good + bad != total) or (sm.max_good_count() + bad != total):
                _log("[SELF-TEST] FAILED: Mathematical partition invariant violated at Max ceiling!")
                _flush_log()
                return 5

            # 3) Mid-range ratio check
            cfg.best_at_max = False
            cfg.best_ratio = 0.30
            sm.recompute_partition(cfg)
            total, good, bad, normal = sm.counts()
            if (set(sm.paths_by_status(STATUS_GOOD)) & set(sm.paths_by_status(STATUS_BAD))) or (
                good + bad + normal != total
            ):
                _log("[SELF-TEST] FAILED: Mid-range partition invariant violated!")
                _flush_log()
                return 6

            # 4) Manual state transitions + override survival under sensitivity re-filter
            p_was_bad = test_files[0]
            p_mark_bad = test_files[9]
            p_mark_norm = test_files[2]
            sm.set_manual_status([p_was_bad], STATUS_GOOD, cfg)
            sm.set_manual_status([p_mark_bad], STATUS_BAD, cfg)
            sm.set_manual_status([p_mark_norm], STATUS_NORMAL, cfg)
            sm.set_checked(p_was_bad, True)

            cfg.blur_sensitivity = 9
            cfg.exposure_sensitivity = 9
            sm.recompute_partition(cfg)

            if (
                sm.get_record(p_was_bad).status != STATUS_GOOD
                or sm.get_record(p_mark_bad).status != STATUS_BAD
                or sm.get_record(p_mark_norm).status != STATUS_NORMAL
                or (set(sm.paths_by_status(STATUS_GOOD)) & set(sm.paths_by_status(STATUS_BAD)))
            ):
                _log("[SELF-TEST] FAILED: Manual override or mutual exclusion check failed!")
                _flush_log()
                return 7

            # 5) Auto-Save & Restore Session round-trip (zero junk files in photo_dir)
            sess_file = sm.save_session(cfg)
            if sess_file is None or not sess_file.exists():
                _log("[SELF-TEST] FAILED: Session auto-save failed!")
                _flush_log()
                return 8
            if any(p.suffix.lower() == ".json" for p in photo_dir.iterdir()):
                _log("[SELF-TEST] FAILED: Session wrote JSON file inside photo directory!")
                _flush_log()
                return 9

            sm2 = PhotoStateManager(sessions_dir=sess_dir)
            cfg2 = CullSettings()
            restored_full, restored_cnt = sm2.load_workspace(photo_dir, test_files, cfg2, try_restore_session=True)
            if (
                not restored_full
                or restored_cnt != len(test_files)
                or sm2.get_record(p_was_bad).status != STATUS_GOOD
                or not sm2.get_record(p_was_bad).checked
                or sm2.get_record(p_mark_bad).status != STATUS_BAD
            ):
                _log(f"[SELF-TEST] FAILED: Session restore mismatch (full={restored_full}, cnt={restored_cnt})!")
                _flush_log()
                return 10
            _log("[SELF-TEST] StateManager Partition + Manual Sync + Session Auto-Save/Restore OK")

        _log("[SELF-TEST] PASSED 100%")
        _flush_log()
        return 0
    except Exception as exc:  # noqa: BLE001
        _log(f"[SELF-TEST] EXCEPTION: {type(exc).__name__}: {exc}")
        _log(traceback.format_exc())
        _flush_log()
        return 1


def main() -> int:
    # Configure bundled offline AI cache paths BEFORE importing torch / open_clip / pyiqa
    configure_offline_model_env()

    if "--self-test" in sys.argv:
        return _run_self_test()

    # Install global crash hook for unhandled exceptions in Qt slots
    sys.excepthook = _show_fatal_dialog

    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QIcon
        from PySide6.QtWidgets import QApplication

        from ui.main_window import MainWindow
        from ui.theme import DARK_STYLESHEET

        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

        app = QApplication(sys.argv)
        app.setApplicationName(APP_NAME)
        app.setApplicationVersion(APP_VERSION)
        app.setOrganizationName(APP_NAME)
        app.setStyleSheet(DARK_STYLESHEET)

        icon_png = resource_path("assets/icon.png")
        if icon_png.exists():
            app.setWindowIcon(QIcon(str(icon_png)))

        window = MainWindow()
        window.show()
        return app.exec()
    except Exception:  # noqa: BLE001
        _show_fatal_dialog(*sys.exc_info())
        return 1


if __name__ == "__main__":
    sys.exit(main())
