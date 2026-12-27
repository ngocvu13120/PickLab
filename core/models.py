"""Core data models and persistent user config.json settings for PickLab v1.1.0."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from core.i18n import tr
from core.paths import get_config_file


class FileOperation(str, Enum):
    COPY = "copy"
    CUT = "cut"


class BadReason(str, Enum):
    # Severe defects (Red badges)
    SEVERE_BLUR = "Out nét / Mờ"
    SUBJECT_OUT_OF_FOCUS = "Out nét chủ thể"
    MOTION_BLUR = "Rung nhòe"
    UNDEREXPOSED = "Quá tối"
    OVEREXPOSED = "Quá sáng"
    CLOSED_EYES = "Nhắm mắt"
    LOOKING_DOWN = "Nhìn xuống"
    SIDELONG_GAZE = "Mắt liếc"
    WIDE_EYES = "Mắt trợn"
    AWKWARD_EXPRESSION = "Biểu cảm lạ"

    # Minor eye defects (Amber/Yellow badges)
    SMILING_CLOSED_EYES = "Nhắm mắt khi cười (Nhẹ)"
    ONE_EYE_CLOSED = "Nhắm 1 mắt (Nhẹ)"

    def label(self) -> str:
        mapping = {
            BadReason.SEVERE_BLUR: "reason_blur",
            BadReason.SUBJECT_OUT_OF_FOCUS: "reason_subject_blur",
            BadReason.MOTION_BLUR: "reason_motion_blur",
            BadReason.UNDEREXPOSED: "reason_under",
            BadReason.OVEREXPOSED: "reason_over",
            BadReason.CLOSED_EYES: "reason_closed_eyes",
            BadReason.SIDELONG_GAZE: "reason_sidelong_gaze",
            BadReason.WIDE_EYES: "reason_wide_eyes",
            BadReason.AWKWARD_EXPRESSION: "reason_awkward",
            BadReason.SMILING_CLOSED_EYES: "reason_smiling_closed",
            BadReason.ONE_EYE_CLOSED: "reason_one_eye_closed",
            BadReason.LOOKING_DOWN: "reason_looking_down",
        }
        return tr(mapping[self])

    @property
    def is_minor(self) -> bool:
        return self in MINOR_DEFECT_REASONS


MINOR_DEFECT_REASONS = {
    BadReason.SMILING_CLOSED_EYES,
    BadReason.ONE_EYE_CLOSED,
}

CRITICAL_EYE_REASONS = {
    BadReason.CLOSED_EYES,
    BadReason.LOOKING_DOWN,
    BadReason.SIDELONG_GAZE,
    BadReason.WIDE_EYES,
    BadReason.AWKWARD_EXPRESSION,
}


class GoodTag(str, Enum):
    SHARP = "Sắc nét"
    GOOD_EXPOSURE = "Ánh sáng đẹp"
    GOOD_COMPOSITION = "Bố cục tốt"
    GOOD_EMOTION = "Cảm xúc tốt"
    ARTISTIC = "Nghệ thuật"

    def label(self) -> str:
        mapping = {
            GoodTag.SHARP: "tag_sharp",
            GoodTag.GOOD_EXPOSURE: "tag_exposure",
            GoodTag.GOOD_COMPOSITION: "tag_composition",
            GoodTag.GOOD_EMOTION: "tag_emotion",
            GoodTag.ARTISTIC: "tag_artistic",
        }
        return tr(mapping[self])


@dataclass
class AnalysisResult:
    """Computed computer vision & AI metrics for a single photo."""

    file_path: Path
    width: int = 0
    height: int = 0

    # --- Defect scores (0.0 = clean, 1.0 = severe defect) ---
    blur_score: float = 0.0
    motion_blur_score: float = 0.0
    underexposed_score: float = 0.0
    overexposed_score: float = 0.0
    closed_eyes_score: float = 0.0
    sidelong_gaze_score: float = 0.0
    wide_eyes_score: float = 0.0
    awkward_expr_score: float = 0.0

    # --- Raw diagnostic signals for live 1-10 sensitivity tuning & debugging ---
    raw_blink: float = 0.0              # Severe closed-eyes score (0..1)
    raw_blink_left: float = 0.0
    raw_blink_right: float = 0.0
    raw_ear: float = 0.30               # Min Eye Aspect Ratio across primary faces
    raw_smile: float = 0.0              # Max natural smile intensity (0..1)
    raw_cheek_squint: float = 0.0       # Cheek squint during big laugh
    raw_look_down: float = 0.0          # Downward eye gaze score (0..1)
    raw_pupil_visibility: float = 1.0   # Dark pupil/iris contrast inside eye polygon (0=shut, 1=open)
    raw_nose_chin_ratio: float = 1.0    # Vertical geometry ratio for head-down verification
    raw_gaze: float = 0.0               # Max sidelong gaze / eye-roll score (0..1)
    raw_wide: float = 0.0               # Max wide-eye / staring score (0..1)
    raw_awkward: float = 0.0            # Max awkward expression score (0..1)
    raw_motion_blur: float = 0.0        # Directional Sobel + 2D FFT motion blur (0..1)
    clip_awkward_prob: float = 0.0      # OpenCLIP zero-shot awkward expression prob (0..1)
    iqa_quality_score: float = 0.0      # Perceptual IQA quality (0..1)
    clip_semantic_score: float = 0.0    # OpenCLIP zero-shot photography semantic score (0..1)
    head_yaw_deg: float = 0.0
    head_pitch_deg: float = 0.0
    eye_sharpness_raw: float = 0.0      # 1:1 native eye-crop sharpness (Tenengrad + FFT High/Mid + Edge)
    face_sharpness_raw: float = 0.0     # Primary subject sharpness (equals eye_sharpness_raw when eyes found)
    bg_max_sharpness: float = 0.0       # Sharpest non-face tile for back-focus detection
    sharpness_raw: float = 0.0          # Overall / subject sharpness metric
    mean_luminance: float = 0.0
    subject_luminance: float = 0.0
    raw_underexposed: float = 0.0       # Raw exposure severity (0..1)
    raw_overexposed: float = 0.0        # Raw exposure severity (0..1)
    vlm_note: str = ""

    # --- Scene clustering / Anti-Duplicate metadata (not serialized) ---
    clip_embedding: Optional[Any] = None  # L2-normalized float32 vector (512,)
    phash: Optional[Any] = None           # 64-bit boolean perceptual hash array
    exif_timestamp: float = 0.0           # Capture timestamp (seconds)
    scene_cluster_id: int = -1

    # --- Computed decision fields (re-evaluated live when user adjusts 1-10 sliders) ---
    user_kept: bool = False
    badness_score: float = 0.0
    has_critical_eye_defect: bool = False
    has_severe_defect: bool = False
    has_minor_defect: bool = False
    veto_rejected: bool = False
    veto_reasons: List[BadReason] = field(default_factory=list)
    bad_reasons: List[BadReason] = field(default_factory=list)
    defect_categories: Set[str] = field(default_factory=set)  # {'closed_eye','gaze','exposure','blur','expression'}

    # --- Aesthetic / Quality metrics (0.0 - 1.0) ---
    technical_score: float = 0.0
    composition_score: float = 0.0
    emotion_score: float = 0.0
    artistic_score: float = 0.0

    # Overall aesthetic score (0.0 - 10.0)
    aesthetic_score: float = 0.0
    good_tags: List[GoodTag] = field(default_factory=list)

    face_count: int = 0
    error: Optional[str] = None

    @property
    def is_minor_only(self) -> bool:
        return self.has_minor_defect and not self.has_severe_defect

    def debug_summary(self) -> str:
        eye_sh = self.eye_sharpness_raw if self.eye_sharpness_raw > 0 else self.sharpness_raw
        return (
            f"EAR: {self.raw_ear:.2f} | Blink: {self.raw_blink:.2f} | "
            f"Gaze: {self.raw_gaze:.2f} | EyeSharpness: {eye_sh:.0f} | "
            f"Pitch: {self.head_pitch_deg:+.0f}°"
        )


@dataclass
class PhotoItem:
    """Represents a photo (JPEG or RAW) displayed in the UI grid."""

    path: Path
    analysis: Optional[AnalysisResult] = None
    checked: bool = False
    kept: bool = False
    deleted: bool = False
    file_size_bytes: int = 0
    status: str = "normal"          # Strictly one of: "good" | "bad" | "normal"
    manual_override: bool = False   # True if user manually assigned status

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def size_mb(self) -> float:
        return self.file_size_bytes / (1024.0 * 1024.0)


def get_config_path() -> Path:
    """Return path to writable user config.json inside OS user data directory."""
    return get_config_file()


def _lerp_1_10(level: int, v1: float, v10: float) -> float:
    """Linearly interpolate a 1..10 sensitivity level to a target threshold range."""
    clamped = max(1, min(10, int(level)))
    t = (clamped - 1) / 9.0
    return v1 + t * (v10 - v1)


@dataclass
class CullSettings:
    """
    User-configurable culling settings saved in OS user data config.json.
    All 4 sensitivity sliders follow the unified 1 -> 10 direction:
      1  = Very lenient (flags only extreme defects)
      10 = Very strict  (catches more defects)
    """

    max_bad_ratio: float = 0.10
    prioritize_eye_defects: bool = True
    badness_threshold: float = 0.48
    best_ratio: float = 0.15               # Default 15% (linked max = 100% - bad%)
    best_at_max: bool = False              # True when user pulled Best slider to ceiling (N - B_actual)

    # Unified 1 -> 10 Sensitivity Sliders
    blur_sensitivity: int = 5              # 1..10 (Out nét / Mờ / Rung nhòe)
    blink_sensitivity: int = 6             # 1..10 (Nhắm mắt)
    gaze_expr_sensitivity: int = 5         # 1..10 (Mắt liếc / Trợn / Biểu cảm lạ)
    exposure_sensitivity: int = 5          # 1..10 (Cháy sáng / Quá tối)

    language: str = "vi"                   # "vi" or "en"
    max_workers: int = 0                   # 0 = auto detect CPU cores
    thumbnail_size: int = 420

    # ------------------------------------------------------------------
    # Unified 1..10 -> Internal Threshold Mappings (v1.1.1 recalibrated)
    # ------------------------------------------------------------------
    def effective_eye_blur_threshold(self) -> float:
        # Scale-invariant 1:1 eye sharpness score (0..250+):
        # Level 1 -> 28 (very lenient), Level 5 -> 68 (balanced), Level 10 -> 135 (strict, catches soft focus)
        return _lerp_1_10(self.blur_sensitivity, 28.0, 135.0)

    def effective_face_blur_threshold(self) -> float:
        return self.effective_eye_blur_threshold()

    def effective_motion_blur_threshold(self) -> float:
        # Higher sensitivity (10) -> lower threshold -> catches more motion blur
        return _lerp_1_10(self.blur_sensitivity, 0.72, 0.28)

    def effective_blink_threshold(self) -> float:
        # Aggressive closed-eye detection (5 -> 0.42, 10 -> 0.22)
        return _lerp_1_10(self.blink_sensitivity, 0.68, 0.22)

    def effective_ear_threshold(self) -> float:
        # Higher sensitivity (10) -> higher EAR cutoff (catches squinting / half-closed eyes!)
        # Level 1 -> 0.14, Level 5 -> 0.19, Level 10 -> 0.24
        return _lerp_1_10(self.blink_sensitivity, 0.14, 0.24)

    def effective_gaze_threshold(self) -> float:
        # Relaxed to avoid false positives on normal portraits (5 -> 0.75, 10 -> 0.50)
        return _lerp_1_10(self.gaze_expr_sensitivity, 0.90, 0.50)

    def effective_wide_threshold(self) -> float:
        return _lerp_1_10(self.gaze_expr_sensitivity, 0.76, 0.34)

    def effective_awkward_threshold(self) -> float:
        return _lerp_1_10(self.gaze_expr_sensitivity, 0.76, 0.34)

    def effective_exposure_threshold(self) -> float:
        # Higher sensitivity (10) -> lower threshold -> narrower acceptable exposure range
        return _lerp_1_10(self.exposure_sensitivity, 0.78, 0.26)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "CullSettings":
        cfg_path = path or get_config_path()
        if not cfg_path.exists():
            return cls()
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            valid_fields = cls.__dataclass_fields__.keys()
            filtered = {k: v for k, v in data.items() if k in valid_fields}
            # Clamp ratios cleanly and enforce linked ceiling: max_bad_ratio + best_ratio <= 1.0
            if "max_bad_ratio" in filtered:
                filtered["max_bad_ratio"] = max(0.0, min(0.95, float(filtered["max_bad_ratio"])))
            if "best_ratio" in filtered:
                max_b = filtered.get("max_bad_ratio", 0.10)
                filtered["best_ratio"] = max(0.0, min(1.0 - max_b, float(filtered["best_ratio"])))
            return cls(**filtered)
        except Exception:  # noqa: BLE001
            return cls()

    def save(self, path: Optional[Path] = None) -> Optional[Path]:
        cfg_path = path or get_config_path()
        try:
            cfg_path.parent.mkdir(parents=True, exist_ok=True)
            cfg_path.write_text(
                json.dumps(asdict(self), indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            return cfg_path
        except OSError:
            return None
