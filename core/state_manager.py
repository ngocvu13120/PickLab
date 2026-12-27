"""
Centralized Single-Source-of-Truth State Manager & Session Persistence for PickLab.

Guarantees:
1. Strict Mutually Exclusive Partition: Every active JPG has status in {'good', 'bad', 'normal'}.
   `set(good) & set(bad) == set()` and `len(good) + len(bad) + len(normal) == Total JPG`.
2. Mathematical Ceiling Link:
   - Pre-analysis: `max_bad_pct + max_best_pct == 100`.
   - Post-analysis: `max_good_count == N - B_actual`, and pulling Best Photos to Max assigns
     all `N - B_actual` non-bad (non-manually-pinned-normal) photos to Best Photos so
     `Good(Max) + Bad == Total JPG`.
3. Manual Override Protection: Manual status changes (`good` / `bad` / `normal`) survive
   instant re-filtering when the user drags sensitivity or ratio sliders.
4. Auto-Save & Restore Session: Persisted as JSON inside `get_user_data_dir()/sessions/`
   (never writes junk files into the user's photo directory).
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from core.analyzer import (
    apply_settings_to_result,
    mark_photo_kept,
    pick_diverse_best_subset,
    select_bad_photos,
)
from core.models import AnalysisResult, BadReason, CullSettings, GoodTag, PhotoItem
from core.paths import get_user_sessions_dir

STATUS_GOOD = "good"
STATUS_BAD = "bad"
STATUS_NORMAL = "normal"
VALID_STATUSES = (STATUS_GOOD, STATUS_BAD, STATUS_NORMAL)

SESSION_SCHEMA_VERSION = 1

_SCALAR_ANALYSIS_FIELDS = (
    "width",
    "height",
    "blur_score",
    "motion_blur_score",
    "underexposed_score",
    "overexposed_score",
    "closed_eyes_score",
    "sidelong_gaze_score",
    "wide_eyes_score",
    "awkward_expr_score",
    "raw_blink",
    "raw_blink_left",
    "raw_blink_right",
    "raw_ear",
    "raw_smile",
    "raw_cheek_squint",
    "raw_look_down",
    "raw_pupil_visibility",
    "raw_nose_chin_ratio",
    "raw_gaze",
    "raw_wide",
    "raw_awkward",
    "raw_motion_blur",
    "clip_awkward_prob",
    "iqa_quality_score",
    "clip_semantic_score",
    "head_yaw_deg",
    "head_pitch_deg",
    "eye_sharpness_raw",
    "face_sharpness_raw",
    "bg_max_sharpness",
    "sharpness_raw",
    "mean_luminance",
    "subject_luminance",
    "raw_underexposed",
    "raw_overexposed",
    "vlm_note",
    "exif_timestamp",
    "scene_cluster_id",
    "user_kept",
    "badness_score",
    "has_critical_eye_defect",
    "has_severe_defect",
    "has_minor_defect",
    "veto_rejected",
    "technical_score",
    "composition_score",
    "emotion_score",
    "artistic_score",
    "aesthetic_score",
    "face_count",
    "error",
)


@dataclass
class PhotoRecord:
    """Canonical in-memory record for one JPEG photo in the working folder."""

    path: Path
    file_size: int = 0
    mtime_ns: int = 0
    analysis: Optional[AnalysisResult] = None
    status: str = STATUS_NORMAL          # 'good' | 'bad' | 'normal'
    manual_override: bool = False        # True when user explicitly set status
    checked: bool = False                # Selection checkbox synced across views


def session_file_for_dir(working_dir: Path, sessions_dir: Optional[Path] = None) -> Path:
    """Deterministic session JSON path inside user data dir (never in photo folder)."""
    resolved = str(working_dir.resolve())
    norm = resolved.lower() if sys.platform == "win32" else resolved
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:20]
    base_dir = sessions_dir if sessions_dir is not None else get_user_sessions_dir()
    return base_dir / f"session_{digest}.json"


def _serialize_analysis(res: AnalysisResult) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    for fname in _SCALAR_ANALYSIS_FIELDS:
        data[fname] = getattr(res, fname)
    data["bad_reasons"] = [r.name for r in res.bad_reasons]
    data["veto_reasons"] = [r.name for r in res.veto_reasons]
    data["good_tags"] = [t.name for t in res.good_tags]
    data["defect_categories"] = sorted(res.defect_categories)
    if res.phash is not None:
        try:
            arr = np.asarray(res.phash, dtype=bool).ravel()
            data["phash_bits"] = "".join("1" if b else "0" for b in arr)
        except Exception:  # noqa: BLE001
            data["phash_bits"] = None
    else:
        data["phash_bits"] = None
    return data


def _deserialize_analysis(file_path: Path, data: Dict[str, Any]) -> Optional[AnalysisResult]:
    if not isinstance(data, dict):
        return None
    try:
        kwargs: Dict[str, Any] = {"file_path": file_path}
        for fname in _SCALAR_ANALYSIS_FIELDS:
            if fname in data:
                kwargs[fname] = data[fname]
        res = AnalysisResult(**kwargs)
        res.bad_reasons = [
            BadReason[name] for name in data.get("bad_reasons", []) if name in BadReason.__members__
        ]
        res.veto_reasons = [
            BadReason[name] for name in data.get("veto_reasons", []) if name in BadReason.__members__
        ]
        res.good_tags = [
            GoodTag[name] for name in data.get("good_tags", []) if name in GoodTag.__members__
        ]
        res.defect_categories = set(data.get("defect_categories", []))
        phash_bits = data.get("phash_bits")
        if isinstance(phash_bits, str) and len(phash_bits) > 0:
            res.phash = np.array([c == "1" for c in phash_bits], dtype=bool)
        return res
    except Exception:  # noqa: BLE001
        return None


def _safe_stat(path: Path) -> Tuple[int, int]:
    try:
        st = path.stat()
        return int(st.st_size), int(st.st_mtime_ns)
    except OSError:
        return 0, 0


class PhotoStateManager:
    """
    Centralized state manager synchronizing All Photos, Bad Photos, and Best Photos.
    Pure Python + numpy only (zero extra dependencies).
    """

    def __init__(self, sessions_dir: Optional[Path] = None) -> None:
        self._sessions_dir = sessions_dir
        self.working_dir: Optional[Path] = None
        self._ordered_paths: List[Path] = []
        self._records: Dict[Path, PhotoRecord] = {}
        self._vetoed_count: int = 0
        self._session_restored: bool = False

    # ------------------------------------------------------------------
    # Properties & Counts
    # ------------------------------------------------------------------
    @property
    def total_count(self) -> int:
        return len(self._ordered_paths)

    @property
    def has_analysis(self) -> bool:
        return any(rec.analysis is not None for rec in self._records.values())

    @property
    def all_analyzed(self) -> bool:
        return bool(self._ordered_paths) and all(
            self._records[p].analysis is not None for p in self._ordered_paths
        )

    @property
    def vetoed_count(self) -> int:
        return self._vetoed_count

    @property
    def session_restored(self) -> bool:
        return self._session_restored

    def counts(self) -> Tuple[int, int, int, int]:
        """Return (total, good, bad, normal) guaranteeing good + bad + normal == total."""
        good = 0
        bad = 0
        normal = 0
        for p in self._ordered_paths:
            st = self._records[p].status
            if st == STATUS_GOOD:
                good += 1
            elif st == STATUS_BAD:
                bad += 1
            else:
                normal += 1
        return len(self._ordered_paths), good, bad, normal

    def get_record(self, path: Path) -> Optional[PhotoRecord]:
        return self._records.get(path)

    def all_paths(self) -> List[Path]:
        return list(self._ordered_paths)

    def paths_by_status(self, status: str) -> List[Path]:
        return [p for p in self._ordered_paths if self._records[p].status == status]

    def unanalyzed_paths(self) -> List[Path]:
        return [p for p in self._ordered_paths if self._records[p].analysis is None]

    # ------------------------------------------------------------------
    # Linked Ceiling Math (Max Good + Max Bad == Total JPG / 100%)
    # ------------------------------------------------------------------
    def compute_max_best_pct(self, settings: CullSettings) -> int:
        """
        Return the integer maximum percentage (0..100) for the Best Photos slider:
        - Before analysis: `100 - round(settings.max_bad_ratio * 100)`
        - After analysis:  `100 - round(B_actual / N * 100)` (equivalently `round((N - B_actual) / N * 100)`)
        """
        total, _good, bad, _normal = self.counts()
        if not self.has_analysis or total == 0:
            bad_pct = max(0, min(100, int(round(settings.max_bad_ratio * 100.0))))
            return max(0, 100 - bad_pct)
        bad_pct = int(round((bad / float(total)) * 100.0))
        return max(0, min(100, 100 - bad_pct))

    def max_good_count(self) -> int:
        """Exact maximum number of Best Photos = Total JPG - Actual Bad Photos."""
        total, _good, bad, _normal = self.counts()
        return max(0, total - bad)

    # ------------------------------------------------------------------
    # Workspace Loading & Analysis Ingestion
    # ------------------------------------------------------------------
    def load_workspace(
        self,
        working_dir: Path,
        staged_files: Sequence[Path],
        settings: CullSettings,
        try_restore_session: bool = True,
    ) -> Tuple[bool, int]:
        """
        Load a staged working directory.
        Returns (restored_full_session, restored_analysis_count).
        """
        self.working_dir = working_dir
        self._ordered_paths = list(staged_files)
        self._records.clear()
        self._vetoed_count = 0
        self._session_restored = False

        for p in self._ordered_paths:
            sz, mt = _safe_stat(p)
            self._records[p] = PhotoRecord(path=p, file_size=sz, mtime_ns=mt)

        if try_restore_session and self._ordered_paths:
            restored_full, restored_count = self.load_session(settings)
            if restored_count > 0:
                self._session_restored = True
                return restored_full, restored_count

        return False, 0

    def clear_analysis_and_overrides(self) -> None:
        """Reset analysis data and manual overrides for a fresh full AI re-scan."""
        self._vetoed_count = 0
        self._session_restored = False
        for rec in self._records.values():
            rec.analysis = None
            rec.status = STATUS_NORMAL
            rec.manual_override = False
            rec.checked = False

    def set_analysis_results(
        self,
        results: Sequence[AnalysisResult],
        settings: CullSettings,
        reset_overrides: bool = False,
    ) -> None:
        """Attach AI analysis results and compute the mutually exclusive partition."""
        if reset_overrides:
            for rec in self._records.values():
                rec.manual_override = False
                rec.status = STATUS_NORMAL

        for res in results:
            rec = self._records.get(res.file_path)
            if rec is None:
                sz, mt = _safe_stat(res.file_path)
                rec = PhotoRecord(path=res.file_path, file_size=sz, mtime_ns=mt)
                self._records[res.file_path] = rec
                self._ordered_paths.append(res.file_path)
            rec.analysis = res

        self.recompute_partition(settings)

    # ------------------------------------------------------------------
    # Core Partitioning Engine (Instant Re-Filter < 0.3s, Zero AI Re-scan)
    # ------------------------------------------------------------------
    def recompute_partition(self, settings: CullSettings) -> Tuple[int, int, int, int]:
        """
        Recompute mutually exclusive 'good' / 'bad' / 'normal' assignments using cached
        raw AI metrics and current CullSettings, while preserving all `manual_override` items.
        """
        total = len(self._ordered_paths)
        if total == 0:
            self._vetoed_count = 0
            return (0, 0, 0, 0)

        manual_bad: List[PhotoRecord] = []
        manual_good: List[PhotoRecord] = []
        manual_normal: List[PhotoRecord] = []
        auto_recs: List[PhotoRecord] = []

        for p in self._ordered_paths:
            rec = self._records[p]
            if rec.manual_override:
                if rec.status == STATUS_BAD:
                    if rec.analysis is not None:
                        rec.analysis.user_kept = False
                        apply_settings_to_result(rec.analysis, settings)
                        rec.analysis.veto_rejected = True
                    manual_bad.append(rec)
                elif rec.status == STATUS_GOOD:
                    if rec.analysis is not None:
                        mark_photo_kept(rec.analysis, settings)
                    manual_good.append(rec)
                else:
                    rec.status = STATUS_NORMAL
                    if rec.analysis is not None:
                        rec.analysis.user_kept = False
                        apply_settings_to_result(rec.analysis, settings)
                    manual_normal.append(rec)
            else:
                auto_recs.append(rec)

        # If no AI analysis has run yet, keep manual statuses and leave remaining as normal
        if not self.has_analysis:
            for rec in auto_recs:
                rec.status = STATUS_NORMAL
            self._vetoed_count = len(manual_bad)
            return self.counts()

        # Re-evaluate thresholds on all non-overridden analyzed photos (fast pure-Python math)
        auto_analyzed: List[AnalysisResult] = []
        for rec in auto_recs:
            if rec.analysis is not None:
                rec.analysis.user_kept = False
                apply_settings_to_result(rec.analysis, settings)
                auto_analyzed.append(rec.analysis)

        # Step 1: Assign 'bad' photos (manual_bad U AI-selected bad)
        ai_bad_results = select_bad_photos(
            auto_analyzed,
            settings=settings,
            severity_filter="all",
            total_override=total,
            reserved_bad_count=len(manual_bad),
        )
        ai_bad_paths: Set[Path] = {r.file_path for r in ai_bad_results}
        bad_paths: Set[Path] = {r.path for r in manual_bad} | ai_bad_paths

        for rec in auto_recs:
            rec.status = STATUS_BAD if rec.path in ai_bad_paths else STATUS_NORMAL

        actual_bad_count = len(bad_paths)
        max_good_possible = max(0, total - actual_bad_count)

        # Enforce linked Best Photos ratio ceiling against actual bad count
        max_best_pct = max(0, min(100, 100 - int(round((actual_bad_count / float(total)) * 100.0))))
        max_best_ratio = max_best_pct / 100.0
        if settings.best_at_max:
            settings.best_ratio = max_best_ratio
        elif settings.best_ratio > max_best_ratio + 1e-6:
            settings.best_ratio = max_best_ratio

        # Step 2: Compute Best Photos target strictly from non-bad photos (mutual exclusion!)
        auto_non_bad = [rec for rec in auto_recs if rec.path not in ai_bad_paths]
        clean_auto: List[AnalysisResult] = []
        veto_overflow_auto: List[AnalysisResult] = []
        unanalyzed_auto: List[PhotoRecord] = []

        for rec in auto_non_bad:
            if rec.analysis is None:
                unanalyzed_auto.append(rec)
            elif rec.analysis.error is None and not rec.analysis.veto_rejected:
                clean_auto.append(rec.analysis)
            elif rec.analysis.error is None:
                veto_overflow_auto.append(rec.analysis)

        self._vetoed_count = actual_bad_count + len(veto_overflow_auto)

        is_at_max = settings.best_at_max or (
            max_best_pct > 0 and int(round(settings.best_ratio * 100.0)) >= max_best_pct
        )

        if max_good_possible == 0:
            target_good_total = 0
        elif is_at_max:
            target_good_total = max_good_possible
        else:
            raw_target = int(round(total * max(0.0, settings.best_ratio)))
            if settings.best_ratio > 0.0 and raw_target == 0:
                raw_target = 1
            target_good_total = min(max_good_possible, raw_target)

        auto_good_slots = max(0, target_good_total - len(manual_good))
        chosen_auto_good_paths: Set[Path] = set()

        if auto_good_slots > 0:
            if is_at_max:
                # At Max ceiling: ALL non-bad auto photos enter Best Photos -> Good(Max) + Bad == Total
                chosen_auto_good_paths = {rec.path for rec in auto_non_bad}
            else:
                # Hard Veto Gate first: pick diverse top photos exclusively from clean_auto
                picked_clean = pick_diverse_best_subset(clean_auto, auto_good_slots)
                chosen_auto_good_paths = {r.file_path for r in picked_clean}
                # Only if user explicitly requests more than total clean photos, fill from non-bad overflow
                shortfall = auto_good_slots - len(chosen_auto_good_paths)
                if shortfall > 0 and veto_overflow_auto:
                    veto_overflow_auto.sort(key=lambda r: r.aesthetic_score, reverse=True)
                    for r in veto_overflow_auto[:shortfall]:
                        chosen_auto_good_paths.add(r.file_path)

        for rec in auto_non_bad:
            rec.status = STATUS_GOOD if rec.path in chosen_auto_good_paths else STATUS_NORMAL

        return self.counts()

    # ------------------------------------------------------------------
    # Manual Mutations (Real-time 2-way Sync across all 3 views)
    # ------------------------------------------------------------------
    def set_manual_status(
        self,
        paths: Sequence[Path],
        target_status: str,
        settings: CullSettings,
    ) -> int:
        """Manually assign `paths` to 'good', 'bad', or 'normal' with manual_override=True."""
        if target_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {target_status}")
        changed = 0
        for p in paths:
            rec = self._records.get(p)
            if rec is None:
                continue
            rec.status = target_status
            rec.manual_override = True
            if rec.analysis is not None:
                if target_status == STATUS_GOOD:
                    mark_photo_kept(rec.analysis, settings)
                elif target_status == STATUS_BAD:
                    rec.analysis.user_kept = False
                    rec.analysis.veto_rejected = True
                else:
                    rec.analysis.user_kept = False
            changed += 1

        if changed > 0:
            self.recompute_partition(settings)
        return changed

    def toggle_manual_status(
        self,
        path: Path,
        target_status: str,
        settings: CullSettings,
    ) -> Optional[str]:
        """
        Toggle `path` to `target_status` ('good' or 'bad').
        If it is ALREADY in `target_status`, reset it to 'normal'.
        Returns the resulting status.
        """
        rec = self._records.get(path)
        if rec is None:
            return None
        new_status = STATUS_NORMAL if rec.status == target_status else target_status
        self.set_manual_status([path], new_status, settings)
        return new_status

    def set_checked(self, path: Path, checked: bool) -> None:
        rec = self._records.get(path)
        if rec is not None:
            rec.checked = checked

    def toggle_checked(self, path: Path) -> bool:
        rec = self._records.get(path)
        if rec is None:
            return False
        rec.checked = not rec.checked
        return rec.checked

    def set_many_checked(self, paths: Sequence[Path], checked: bool) -> None:
        for p in paths:
            rec = self._records.get(p)
            if rec is not None:
                rec.checked = checked

    def remove_deleted(self, deleted_paths: Sequence[Path], settings: CullSettings) -> None:
        """Remove trashed photos from canonical state and re-sync partition."""
        del_set = set(deleted_paths)
        if not del_set:
            return
        self._ordered_paths = [p for p in self._ordered_paths if p not in del_set]
        for p in del_set:
            self._records.pop(p, None)
        self.recompute_partition(settings)

    # ------------------------------------------------------------------
    # View Projections (All Photos, Bad Photos, Best Photos)
    # ------------------------------------------------------------------
    def _make_photo_item(self, rec: PhotoRecord) -> PhotoItem:
        return PhotoItem(
            path=rec.path,
            analysis=rec.analysis,
            checked=rec.checked,
            kept=(rec.status == STATUS_GOOD and rec.manual_override),
            file_size_bytes=rec.file_size,
            status=rec.status,
            manual_override=rec.manual_override,
        )

    def get_all_photo_items(
        self,
        filter_mode: str = "all",
        sort_mode: str = "name_time",
    ) -> List[PhotoItem]:
        """
        Return PhotoItems for the 'Tất Cả Ảnh' view.
        filter_mode: 'all' | 'normal' | 'good' | 'bad' | 'checked'
        sort_mode:   'name_time' | 'aesthetic_desc' | 'badness_desc'
        """
        recs: List[PhotoRecord] = []
        for p in self._ordered_paths:
            rec = self._records[p]
            if filter_mode == "normal" and rec.status != STATUS_NORMAL:
                continue
            if filter_mode == "good" and rec.status != STATUS_GOOD:
                continue
            if filter_mode == "bad" and rec.status != STATUS_BAD:
                continue
            if filter_mode == "checked" and not rec.checked:
                continue
            recs.append(rec)

        if sort_mode == "aesthetic_desc":
            recs.sort(
                key=lambda r: (
                    1 if r.status == STATUS_GOOD else (0 if r.status == STATUS_NORMAL else -1),
                    r.analysis.aesthetic_score if r.analysis else -1.0,
                    r.path.name.lower(),
                ),
                reverse=True,
            )
        elif sort_mode == "badness_desc":
            recs.sort(
                key=lambda r: (
                    1 if r.status == STATUS_BAD else 0,
                    r.analysis.badness_score if r.analysis else -1.0,
                    r.path.name.lower(),
                ),
                reverse=True,
            )
        else:
            # Capture timestamp (if available) + filename order
            recs.sort(
                key=lambda r: (
                    r.analysis.exif_timestamp if (r.analysis and r.analysis.exif_timestamp > 0) else 0.0,
                    r.path.name.lower(),
                )
            )

        return [self._make_photo_item(r) for r in recs]

    def get_bad_photo_items(self, severity_filter: str = "all") -> List[PhotoItem]:
        """Return PhotoItems for 'Ảnh Hỏng' strictly matching status == 'bad' + dropdown filter."""
        recs: List[PhotoRecord] = []
        for p in self._ordered_paths:
            rec = self._records[p]
            if rec.status != STATUS_BAD:
                continue
            a = rec.analysis
            if severity_filter != "all":
                if a is None:
                    # Manual bad photo without AI defects only appears in 'all' or 'severe'
                    if severity_filter != "severe":
                        continue
                elif severity_filter == "severe":
                    if not (a.has_severe_defect or (rec.manual_override and not a.has_minor_defect)):
                        continue
                elif severity_filter == "minor":
                    if not a.is_minor_only:
                        continue
                elif severity_filter in ("closed_eye", "gaze", "exposure", "blur", "expression"):
                    if severity_filter not in a.defect_categories:
                        continue
            recs.append(rec)

        recs.sort(
            key=lambda r: (
                2 if (r.analysis and r.analysis.has_critical_eye_defect) else (
                    1 if (r.analysis and r.analysis.has_severe_defect) or r.manual_override else 0
                ),
                r.analysis.badness_score if r.analysis else 0.5,
                r.path.name.lower(),
            ),
            reverse=True,
        )
        return [self._make_photo_item(r) for r in recs]

    def get_best_photo_items(self) -> List[PhotoItem]:
        """Return PhotoItems for 'Ảnh Đẹp' strictly matching status == 'good'."""
        recs = [
            self._records[p] for p in self._ordered_paths
            if self._records[p].status == STATUS_GOOD
        ]
        recs.sort(
            key=lambda r: (
                r.analysis.aesthetic_score if r.analysis else 0.0,
                1 if r.manual_override else 0,
                r.path.name.lower(),
            ),
            reverse=True,
        )
        return [self._make_photo_item(r) for r in recs]

    # ------------------------------------------------------------------
    # Auto-Save & Restore Session (JSON inside get_user_data_dir()/sessions/)
    # ------------------------------------------------------------------
    def save_session(self, settings: CullSettings) -> Optional[Path]:
        """Atomically persist current session to user data dir (never writes to photo dir)."""
        if self.working_dir is None or not self._ordered_paths:
            return None

        sess_path = session_file_for_dir(self.working_dir, self._sessions_dir)
        items_payload: Dict[str, Any] = {}
        for p in self._ordered_paths:
            rec = self._records[p]
            items_payload[p.name] = {
                "size": rec.file_size,
                "mtime_ns": rec.mtime_ns,
                "status": rec.status,
                "manual_override": rec.manual_override,
                "checked": rec.checked,
                "analysis": _serialize_analysis(rec.analysis) if rec.analysis is not None else None,
            }

        payload = {
            "schema_version": SESSION_SCHEMA_VERSION,
            "working_dir": str(self.working_dir.resolve()),
            "saved_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "settings": {
                "max_bad_ratio": settings.max_bad_ratio,
                "best_ratio": settings.best_ratio,
                "best_at_max": settings.best_at_max,
                "prioritize_eye_defects": settings.prioritize_eye_defects,
                "blur_sensitivity": settings.blur_sensitivity,
                "blink_sensitivity": settings.blink_sensitivity,
                "gaze_expr_sensitivity": settings.gaze_expr_sensitivity,
                "exposure_sensitivity": settings.exposure_sensitivity,
            },
            "items": items_payload,
        }

        try:
            sess_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = sess_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, sess_path)
            return sess_path
        except OSError:
            return None

    def delete_saved_session(self) -> None:
        if self.working_dir is None:
            return
        sess_path = session_file_for_dir(self.working_dir, self._sessions_dir)
        try:
            if sess_path.exists():
                sess_path.unlink()
        except OSError:
            pass

    def load_session(self, settings: CullSettings) -> Tuple[bool, int]:
        """
        Restore matching records from saved session JSON for `self.working_dir`.
        Returns (all_files_had_analysis, restored_analyzed_count).
        """
        if self.working_dir is None or not self._ordered_paths:
            return False, 0

        sess_path = session_file_for_dir(self.working_dir, self._sessions_dir)
        if not sess_path.exists():
            return False, 0

        try:
            payload = json.loads(sess_path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return False, 0

        if not isinstance(payload, dict) or payload.get("schema_version") != SESSION_SCHEMA_VERSION:
            return False, 0

        saved_items = payload.get("items")
        if not isinstance(saved_items, dict):
            return False, 0

        # Restore saved slider settings if present
        saved_cfg = payload.get("settings")
        if isinstance(saved_cfg, dict):
            if "max_bad_ratio" in saved_cfg:
                settings.max_bad_ratio = max(0.0, min(0.95, float(saved_cfg["max_bad_ratio"])))
            if "best_at_max" in saved_cfg:
                settings.best_at_max = bool(saved_cfg["best_at_max"])
            if "best_ratio" in saved_cfg:
                settings.best_ratio = max(0.0, min(1.0, float(saved_cfg["best_ratio"])))
            if "prioritize_eye_defects" in saved_cfg:
                settings.prioritize_eye_defects = bool(saved_cfg["prioritize_eye_defects"])
            for k in ("blur_sensitivity", "blink_sensitivity", "gaze_expr_sensitivity", "exposure_sensitivity"):
                if k in saved_cfg:
                    setattr(settings, k, max(1, min(10, int(saved_cfg[k]))))

        restored_analyzed = 0
        restored_any_state = 0
        for p in self._ordered_paths:
            entry = saved_items.get(p.name)
            if not isinstance(entry, dict):
                continue
            rec = self._records[p]
            saved_size = int(entry.get("size", -1))
            saved_mtime = int(entry.get("mtime_ns", -1))
            # Allow up to 2s mtime delta for FAT32/exFAT drives; require exact file size
            if saved_size != rec.file_size:
                continue
            if saved_mtime > 0 and rec.mtime_ns > 0 and abs(saved_mtime - rec.mtime_ns) > 2_000_000_000:
                continue

            st = entry.get("status", STATUS_NORMAL)
            rec.status = st if st in VALID_STATUSES else STATUS_NORMAL
            rec.manual_override = bool(entry.get("manual_override", False))
            rec.checked = bool(entry.get("checked", False))
            restored_any_state += 1

            raw_a = entry.get("analysis")
            if isinstance(raw_a, dict):
                a_obj = _deserialize_analysis(p, raw_a)
                if a_obj is not None:
                    rec.analysis = a_obj
                    restored_analyzed += 1

        if restored_analyzed > 0 or restored_any_state > 0:
            self.recompute_partition(settings)

        all_matched_analyzed = restored_analyzed == len(self._ordered_paths) and restored_analyzed > 0
        return all_matched_analyzed, restored_analyzed
