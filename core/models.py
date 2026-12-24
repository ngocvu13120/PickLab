"""Core data models and persistent config.json settings for PickLab."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from core.i18n import tr
from core.paths import get_config_file


class FileOperation(str, Enum):
    COPY = "copy"
    CUT = "cut"


class BadReason(str, Enum):
    SEVERE_BLUR = "Out nét"
    MOTION_BLUR = "Rung nhòe"
    UNDEREXPOSED = "Quá tối"
    OVEREXPOSED = "Quá sáng"
    CLOSED_EYES = "Nhắm mắt"
    SIDELONG_GAZE = "Mắt liếc"
    WIDE_EYES = "Mắt trợn"
    AWKWARD_EXPRESSION = "Biểu cảm lạ"

    def label(self) -> str:
        mapping = {
            BadReason.SEVERE_BLUR: "reason_blur",
            BadReason.MOTION_BLUR: "reason_motion_blur",
            BadReason.UNDEREXPOSED: "reason_under",
            BadReason.OVEREXPOSED: "reason_over",
            BadReason.CLOSED_EYES: "reason_closed_eyes",
            BadReason.SIDELONG_GAZE: "reason_sidelong_gaze",
            BadReason.WIDE_EYES: "reason_wide_eyes",
            BadReason.AWKWARD_EXPRESSION: "reason_awkward",
        }
        return tr(mapping[self])


CRITICAL_EYE_REASONS = {
    BadReason.CLOSED_EYES,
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

    # --- Raw diagnostic signals for live threshold tuning & debugging ---
    raw_blink: float = 0.0          # Max eye blink / half-blink score (0..1)
    raw_ear: float = 0.30           # Min Eye Aspect Ratio across primary faces
    raw_gaze: float = 0.0           # Max sidelong gaze / eye-roll score (0..1)
    raw_wide: float = 0.0           # Max wide-eye / staring score (0..1)
    raw_awkward: float = 0.0        # Max awkward expression / asymmetric blink score (0..1)
    raw_motion_blur: float = 0.0    # 2D FFT directional motion blur score (0..1)
    clip_awkward_prob: float = 0.0  # OpenCLIP zero-shot awkward expression prob (0..1)
    iqa_quality_score: float = 0.0  # Perceptual IQA (MUSIQ/TOPIQ) quality (0..1)
    clip_semantic_score: float = 0.0 # OpenCLIP zero-shot photography semantic score (0..1)
    head_yaw_deg: float = 0.0       # Estimated head yaw angle (degrees)
    head_pitch_deg: float = 0.0     # Estimated head pitch angle (degrees)
    face_sharpness_raw: float = 0.0 # Sharpness measured directly on high-res face crop
    sharpness_raw: float = 0.0      # Overall / subject sharpness metric
    mean_luminance: float = 0.0
    subject_luminance: float = 0.0
    vlm_note: str = ""              # Optional Gemini / Ollama Vision AI verification note

    # --- Computed decision fields (re-evaluated live when user adjusts sensitivity) ---
    badness_score: float = 0.0
    has_critical_eye_defect: bool = False
    veto_rejected: bool = False
    veto_reasons: List[BadReason] = field(default_factory=list)
    bad_reasons: List[BadReason] = field(default_factory=list)

    # --- Aesthetic / Quality metrics (0.0 - 1.0) ---
    technical_score: float = 0.0
    composition_score: float = 0.0
    emotion_score: float = 0.0
    artistic_score: float = 0.0

    # Overall aesthetic score (0.0 - 10.0)
    aesthetic_score: float = 0.0
    good_tags: List[GoodTag] = field(default_factory=list)

    # Extra diagnostic metadata
    face_count: int = 0
    error: Optional[str] = None

    def debug_summary(self) -> str:
        """Compact diagnostic string for hover tooltips & Lightbox header."""
        sharp_val = self.face_sharpness_raw if self.face_count > 0 else self.sharpness_raw
        return (
            f"Blink: {self.raw_blink:.2f} | Gaze: {self.raw_gaze:.2f} | "
            f"Wide: {self.raw_wide:.2f} | Motion: {self.raw_motion_blur:.2f} | "
            f"FaceSharpness: {sharp_val:.0f}"
        )

    def to_dict(self) -> Dict:
        return {
            "file_path": str(self.file_path),
            "width": self.width,
            "height": self.height,
            "blur_score": round(self.blur_score, 4),
            "underexposed_score": round(self.underexposed_score, 4),
            "overexposed_score": round(self.overexposed_score, 4),
            "closed_eyes_score": round(self.closed_eyes_score, 4),
            "sidelong_gaze_score": round(self.sidelong_gaze_score, 4),
            "wide_eyes_score": round(self.wide_eyes_score, 4),
            "awkward_expr_score": round(self.awkward_expr_score, 4),
            "raw_blink": round(self.raw_blink, 4),
            "raw_ear": round(self.raw_ear, 4),
            "raw_gaze": round(self.raw_gaze, 4),
            "raw_wide": round(self.raw_wide, 4),
            "raw_awkward": round(self.raw_awkward, 4),
            "head_yaw_deg": round(self.head_yaw_deg, 1),
            "head_pitch_deg": round(self.head_pitch_deg, 1),
            "face_sharpness_raw": round(self.face_sharpness_raw, 2),
            "sharpness_raw": round(self.sharpness_raw, 2),
            "badness_score": round(self.badness_score, 4),
            "has_critical_eye_defect": self.has_critical_eye_defect,
            "veto_rejected": self.veto_rejected,
            "bad_reasons": [r.value for r in self.bad_reasons],
            "technical_score": round(self.technical_score, 4),
            "composition_score": round(self.composition_score, 4),
            "emotion_score": round(self.emotion_score, 4),
            "artistic_score": round(self.artistic_score, 4),
            "aesthetic_score": round(self.aesthetic_score, 4),
            "good_tags": [t.value for t in self.good_tags],
            "face_count": self.face_count,
            "mean_luminance": round(self.mean_luminance, 2),
            "error": self.error,
        }


@dataclass
class PhotoItem:
    """Represents a photo (JPEG or RAW) displayed in the UI grid."""

    path: Path
    analysis: Optional[AnalysisResult] = None
    checked: bool = False
    kept: bool = False
    deleted: bool = False
    file_size_bytes: int = 0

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


@dataclass
class CullSettings:
    """User-configurable culling thresholds, sensitivity controls, and language (saved in user config.json)."""

    max_bad_ratio: float = 0.10
    prioritize_eye_defects: bool = True
    badness_threshold: float = 0.52        # Strict confidence threshold to avoid false positives
    best_ratio: float = 0.045

    # Tunable Sensitivity Thresholds (can be adjusted in UI or config.json)
    blink_threshold: float = 0.40          # Closed / half-closed eyes threshold (0.20..0.80)
    gaze_threshold: float = 0.50           # Sidelong gaze / eye roll threshold (0.25..0.85)
    wide_threshold: float = 0.45           # Wide / staring eyes threshold (0.20..0.85)
    awkward_threshold: float = 0.50        # Awkward expression / asymmetric blink threshold
    motion_blur_threshold: float = 0.58    # 2D FFT directional motion blur threshold
    face_blur_threshold: float = 65.0      # Raw sharpness threshold on high-res face crop

    language: str = "vi"                   # "vi" or "en"
    max_workers: int = 0                   # 0 = auto detect CPU cores
    thumbnail_size: int = 400

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "CullSettings":
        cfg_path = path or get_config_path()
        if not cfg_path.exists():
            return cls()
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            valid_fields = cls.__dataclass_fields__.keys()
            filtered = {k: v for k, v in data.items() if k in valid_fields}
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
