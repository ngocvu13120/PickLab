"""
Offline Computer Vision & AI Photo Analysis Pipeline for PickLab (v2.0).

Upgraded Two-Stage High-Res Face Architecture:
- Stage 1 (Primary Face Detection): Detects faces on a ~1440px working image using
  MediaPipe BlazeFace Detector (with fallback to FaceLandmarker / OpenCV Haar),
  filtering out tiny or blurry background bystanders.
- Stage 2 (High-Res Face Crop -> 512x512): Crops each primary face DIRECTLY from the
  full-resolution EXIF-oriented original image with ~35% padding, measures face/eye
  sharpness directly on the high-res crop, resizes to 512x512 (aspect-preserving),
  and runs MediaPipe FaceLandmarker (478 landmarks incl. Iris 468-477 + 52 Blendshapes
  + Facial Transformation Matrix for Head Yaw/Pitch compensation).
- Accurate 4 Eye & Expression Defect Groups:
  1. Closed / Half-closed Eyes (Blink blendshapes + EAR)
  2. Sidelong Gaze / Eye Roll (EyeLook blendshapes + Iris offset + Head Yaw/Pitch check)
  3. Wide / Staring Eyes (EyeWide blendshapes + Sclera-to-Iris vertical gap)
  4. Awkward Expression (Asymmetric blink, mid-speech jawOpen, crooked mouth, browDown)
- Critical Penalty Ranking for "Lựa ảnh hỏng" + optional override of 10% cap for eye defects.
- Hard Veto Gate for "Lựa ảnh đẹp": completely rejects any photo with eye, expression,
  face-blur, or severe exposure defects BEFORE ranking top 3% - 6% by aesthetic score.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.ai_engines import ClipAestheticEngine, PerceptualIQAEngine
from core.model_manager import get_model_path
from core.models import AnalysisResult, BadReason, CRITICAL_EYE_REASONS, CullSettings, GoodTag
from core.paths import get_user_logs_dir, is_frozen, resource_path

HAS_MEDIAPIPE = False
MEDIAPIPE_IMPORT_ERROR: Optional[str] = None
try:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    HAS_MEDIAPIPE = True
except Exception:  # noqa: BLE001
    MEDIAPIPE_IMPORT_ERROR = traceback.format_exc()
    sys.stderr.write(f"[PickLab] MediaPipe import failed:\n{MEDIAPIPE_IMPORT_ERROR}\n")
    HAS_MEDIAPIPE = False


def _patch_frozen_mediapipe_lib_resolver() -> None:
    """
    Fix MediaPipe Tasks native library lookup inside PyInstaller bundles on Windows & macOS.
    MediaPipe calls importlib.resources.files('mediapipe.tasks.c') / lib_filename, which can
    fail or return a broken path when frozen inside PyInstaller. This resolver locates
    libmediapipe.dll / libmediapipe.dylib directly inside sys._MEIPASS.
    """
    if not HAS_MEDIAPIPE or not is_frozen():
        return
    try:
        from mediapipe.tasks.python.core import mediapipe_c_bindings

        orig_resolve = mediapipe_c_bindings._resolve_library_path

        def _frozen_resolve(lib_filename: str) -> str:
            candidates = [
                resource_path(f"mediapipe/tasks/c/{lib_filename}"),
                resource_path(lib_filename),
            ]
            for c in candidates:
                if c.exists():
                    return str(c)
            # Deep fallback search inside _MEIPASS
            meipass_root = resource_path(".")
            for hit in meipass_root.rglob(lib_filename):
                if hit.is_file():
                    return str(hit)
            return orig_resolve(lib_filename)

        mediapipe_c_bindings._resolve_library_path = _frozen_resolve
    except Exception:  # noqa: BLE001
        pass


_patch_frozen_mediapipe_lib_resolver()

try:
    import onnxruntime as ort

    HAS_ORT = True
except Exception:  # noqa: BLE001
    HAS_ORT = False

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]

# MediaPipe 478-landmark indices
LEFT_EYE_EAR_IDX = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_IDX = (362, 385, 387, 263, 373, 380)

# Eye corner & eyelid landmarks for iris offset / sclera ratio
LEFT_EYE_OUTER, LEFT_EYE_INNER = 33, 133
LEFT_EYE_TOP, LEFT_EYE_BOTTOM = 159, 145
LEFT_IRIS_CENTER, LEFT_IRIS_TOP, LEFT_IRIS_BOTTOM = 468, 470, 472

RIGHT_EYE_INNER, RIGHT_EYE_OUTER = 362, 263
RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM = 386, 374
RIGHT_IRIS_CENTER, RIGHT_IRIS_TOP, RIGHT_IRIS_BOTTOM = 473, 475, 477


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


def _compute_ear(landmarks, indices: Tuple[int, ...], w: int, h: int) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 MediaPipe eye landmarks."""
    pts = [np.array([landmarks[i].x * w, landmarks[i].y * h], dtype=np.float32) for i in indices]
    v1 = np.linalg.norm(pts[1] - pts[5])
    v2 = np.linalg.norm(pts[2] - pts[4])
    horiz = np.linalg.norm(pts[0] - pts[3])
    if horiz < 1e-4:
        return 0.30
    return float((v1 + v2) / (2.0 * horiz))


def _extract_yaw_pitch_deg(transform_matrix) -> Tuple[float, float]:
    """Extract approximate head yaw (left/right) and pitch (up/down) in degrees from 4x4 matrix."""
    try:
        m = np.asarray(transform_matrix, dtype=np.float64)
        if m.shape != (4, 4):
            return 0.0, 0.0
        yaw = math.degrees(math.atan2(m[0, 2], m[2, 2]))
        pitch = math.degrees(math.asin(_clamp(-m[1, 2], -1.0, 1.0)))
        return float(yaw), float(pitch)
    except Exception:  # noqa: BLE001
        return 0.0, 0.0


def _letterbox_square(rgb: np.ndarray, size: int = 512) -> np.ndarray:
    """Resize RGB crop to fit inside size x size with black padding, preserving exact aspect ratio."""
    h, w = rgb.shape[:2]
    if h <= 0 or w <= 0:
        return np.zeros((size, size, 3), dtype=np.uint8)
    scale = size / float(max(h, w))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    y_off = (size - new_h) // 2
    x_off = (size - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
    return canvas


def _roi_sharpness_metric(gray_patch: np.ndarray, ref_width: int = 384) -> float:
    """Scale-normalized Laplacian variance + Tenengrad gradient energy."""
    if gray_patch.size < 400:
        return 0.0
    ph, pw = gray_patch.shape[:2]
    if pw > ref_width + 32 or pw < ref_width - 64:
        scale = ref_width / float(max(1, pw))
        new_h = max(32, int(round(ph * scale)))
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        gray_patch = cv2.resize(gray_patch, (ref_width, new_h), interpolation=interp)

    lap_var = float(cv2.Laplacian(gray_patch, cv2.CV_32F, ksize=3).var())
    gx = cv2.Sobel(gray_patch, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_patch, cv2.CV_32F, 0, 1, ksize=3)
    tenengrad = float(np.mean(gx * gx + gy * gy)) / 100.0
    return 0.65 * lap_var + 0.35 * tenengrad


class _OnnxAestheticScorer:
    """Optional local ONNX Aesthetic Predictor with CoreML / CUDA / DirectML / CPU auto-selection."""

    def __init__(self, model_path: Optional[Path]) -> None:
        self.session = None
        self.input_name: Optional[str] = None
        self.input_size: Tuple[int, int] = (224, 224)

        if not HAS_ORT or model_path is None or not model_path.exists():
            return

        available = ort.get_available_providers()
        preferred = [
            p
            for p in (
                "CoreMLExecutionProvider",
                "CUDAExecutionProvider",
                "DmlExecutionProvider",
                "CPUExecutionProvider",
            )
            if p in available
        ] or ["CPUExecutionProvider"]

        try:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(model_path), sess_options=opts, providers=preferred)
            inp = self.session.get_inputs()[0]
            self.input_name = inp.name
            shape = inp.shape
            if len(shape) == 4:
                if isinstance(shape[2], int) and isinstance(shape[3], int) and shape[1] == 3:
                    self.input_size = (shape[3], shape[2])
                elif isinstance(shape[1], int) and isinstance(shape[2], int) and shape[3] == 3:
                    self.input_size = (shape[2], shape[1])
        except Exception:  # noqa: BLE001
            self.session = None

    @property
    def is_available(self) -> bool:
        return self.session is not None and self.input_name is not None

    def predict(self, rgb: np.ndarray) -> Optional[float]:
        if not self.is_available:
            return None
        try:
            resized = cv2.resize(rgb, self.input_size, interpolation=cv2.INTER_AREA)
            x = resized.astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            x = (x - mean) / std

            inp_shape = self.session.get_inputs()[0].shape  # type: ignore[union-attr]
            if len(inp_shape) == 4 and inp_shape[1] == 3:
                x = np.transpose(x, (2, 0, 1))[None, ...]
            else:
                x = x[None, ...]

            outputs = self.session.run(None, {self.input_name: x})  # type: ignore[union-attr]
            raw = np.asarray(outputs[0], dtype=np.float32).squeeze()
            if raw.ndim == 1 and raw.shape[0] == 10:
                probs = raw / (np.sum(raw) + 1e-6)
                score_10 = float(np.sum(probs * np.arange(1, 11, dtype=np.float32)))
                return _clamp((score_10 - 2.0) / 7.0)
            score_val = float(raw.flat[0])
            if score_val > 1.5:
                return _clamp((score_val - 2.0) / 7.0)
            return _clamp(score_val)
        except Exception:  # noqa: BLE001
            return None


def _detect_motion_blur_fft(gray_patch: np.ndarray) -> float:
    """
    Detect directional camera/subject motion blur using 2D FFT angular spectrum anisotropy.
    Directional motion blur attenuates high frequencies along the motion axis, creating
    strong angular variance across radial sectors combined with low high-frequency energy.
    Returns a score in [0.0, 1.0] (higher = stronger motion blur).
    """
    if gray_patch.size < 1024:
        return 0.0
    patch = cv2.resize(gray_patch, (256, 256), interpolation=cv2.INTER_AREA).astype(np.float32)
    # Apply Hann window to eliminate border FFT ringing artifacts
    win = np.outer(np.hanning(256), np.hanning(256)).astype(np.float32)
    fshift = np.fft.fftshift(np.fft.fft2((patch - float(np.mean(patch))) * win))
    mag = np.log1p(np.abs(fshift))

    # Build radial & angular masks (mid-high frequency ring: radius 18..96)
    yy, xx = np.ogrid[-128:128, -128:128]
    r2 = xx * xx + yy * yy
    ring_mask = (r2 >= 18 * 18) & (r2 <= 96 * 96)
    angles = (np.arctan2(yy, xx) + np.pi) % np.pi  # 0..pi (symmetric spectrum)

    sector_energies = []
    num_sectors = 12
    step = math.pi / num_sectors
    for k in range(num_sectors):
        smask = ring_mask & (angles >= k * step) & (angles < (k + 1) * step)
        if np.any(smask):
            sector_energies.append(float(np.mean(mag[smask])))

    if len(sector_energies) < 6:
        return 0.0

    sec_arr = np.asarray(sector_energies, dtype=np.float32)
    mean_e = float(np.mean(sec_arr)) + 1e-6
    min_e = float(np.min(sec_arr))
    max_e = float(np.max(sec_arr))

    # Directional anisotropy: ratio of strongest to weakest frequency orientation
    anisotropy = (max_e - min_e) / mean_e
    # Overall high-frequency deficiency (sharp images have high ring energy even with stripes)
    hf_low = _clamp((6.2 - mean_e) / 2.8)
    dir_score = _clamp((anisotropy - 0.16) / 0.30)

    # Motion blur requires BOTH directional notch AND reduced high-frequency crispness
    return _clamp(dir_score * (0.45 + 0.55 * hf_low))


def apply_settings_to_result(res: AnalysisResult, settings: CullSettings) -> AnalysisResult:
    """
    Re-evaluate defect flags, badness score (with Critical Penalty for eye defects & Motion Blur),
    and Hard Veto Gate for Best Photos using current CullSettings — instant without re-running AI.
    """
    if res.error is not None:
        res.badness_score = 1.0
        res.veto_rejected = True
        return res

    # 1. Compute normalized defect scores against user sensitivity thresholds
    sharp_ref = res.face_sharpness_raw if res.face_count > 0 else res.sharpness_raw
    blur_thresh = max(10.0, float(settings.face_blur_threshold))
    if sharp_ref < blur_thresh:
        res.blur_score = _clamp((blur_thresh - sharp_ref) / (blur_thresh * 0.78))
    else:
        res.blur_score = 0.0

    def _scale_against_thresh(raw_val: float, thresh: float) -> float:
        t = max(0.05, min(0.95, thresh))
        if raw_val < t * 0.65:
            return 0.0
        if raw_val < t:
            return _clamp(0.50 * (raw_val - t * 0.65) / (t * 0.35), 0.0, 0.49)
        return _clamp(0.50 + 0.50 * (raw_val - t) / max(0.10, 1.0 - t), 0.50, 1.0)

    res.closed_eyes_score = _scale_against_thresh(res.raw_blink, settings.blink_threshold)
    res.sidelong_gaze_score = _scale_against_thresh(res.raw_gaze, settings.gaze_threshold)
    res.wide_eyes_score = _scale_against_thresh(res.raw_wide, settings.wide_threshold)
    res.awkward_expr_score = _scale_against_thresh(res.raw_awkward, settings.awkward_threshold)
    res.motion_blur_score = _scale_against_thresh(res.raw_motion_blur, settings.motion_blur_threshold)

    # 2. Tag Bad Reasons (strict confidence thresholds to avoid false positives)
    bad_reasons: List[BadReason] = []
    if res.closed_eyes_score >= 0.50:
        bad_reasons.append(BadReason.CLOSED_EYES)
    if res.sidelong_gaze_score >= 0.50:
        bad_reasons.append(BadReason.SIDELONG_GAZE)
    if res.wide_eyes_score >= 0.50:
        bad_reasons.append(BadReason.WIDE_EYES)
    if res.awkward_expr_score >= 0.50:
        bad_reasons.append(BadReason.AWKWARD_EXPRESSION)
    if res.motion_blur_score >= 0.52:
        bad_reasons.append(BadReason.MOTION_BLUR)
    if res.blur_score >= 0.52:
        bad_reasons.append(BadReason.SEVERE_BLUR)
    if res.underexposed_score >= 0.60:
        bad_reasons.append(BadReason.UNDEREXPOSED)
    if res.overexposed_score >= 0.60:
        bad_reasons.append(BadReason.OVEREXPOSED)

    res.bad_reasons = bad_reasons
    res.has_critical_eye_defect = any(r in CRITICAL_EYE_REASONS for r in bad_reasons)

    # 3. Critical Penalty Ranking for Badness Score
    weighted_defects = [
        res.closed_eyes_score * 1.40,
        res.sidelong_gaze_score * 1.32,
        res.wide_eyes_score * 1.32,
        res.awkward_expr_score * 1.18,
        res.motion_blur_score * 1.25,
        res.blur_score * (1.24 if res.face_count > 0 else 1.08),
        res.underexposed_score * 0.88,
        res.overexposed_score * 0.88,
    ]
    weighted_defects.sort(reverse=True)
    res.badness_score = _clamp(weighted_defects[0] + 0.25 * weighted_defects[1], 0.0, 1.8)

    # 4. Hard Veto Gate for "Ảnh Đẹp"
    veto_reasons: List[BadReason] = []
    if BadReason.CLOSED_EYES in bad_reasons or res.raw_blink >= settings.blink_threshold * 0.90:
        veto_reasons.append(BadReason.CLOSED_EYES)
    if BadReason.SIDELONG_GAZE in bad_reasons or res.raw_gaze >= settings.gaze_threshold * 0.92:
        veto_reasons.append(BadReason.SIDELONG_GAZE)
    if BadReason.WIDE_EYES in bad_reasons or res.raw_wide >= settings.wide_threshold * 0.92:
        veto_reasons.append(BadReason.WIDE_EYES)
    if BadReason.AWKWARD_EXPRESSION in bad_reasons:
        veto_reasons.append(BadReason.AWKWARD_EXPRESSION)
    if BadReason.MOTION_BLUR in bad_reasons:
        veto_reasons.append(BadReason.MOTION_BLUR)
    if BadReason.SEVERE_BLUR in bad_reasons:
        veto_reasons.append(BadReason.SEVERE_BLUR)
    if BadReason.UNDEREXPOSED in bad_reasons:
        veto_reasons.append(BadReason.UNDEREXPOSED)
    if BadReason.OVEREXPOSED in bad_reasons:
        veto_reasons.append(BadReason.OVEREXPOSED)

    res.veto_reasons = veto_reasons
    res.veto_rejected = len(veto_reasons) > 0

    # 5. Multi-Tier Aesthetic Score (0..10)
    # Combines Perceptual IQA, OpenCLIP/LAION Aesthetic, Semantic Bonus, Composition & Emotion/Eye Sharpness
    perceptual_q = res.iqa_quality_score if res.iqa_quality_score > 0 else res.technical_score
    semantic_bonus = (res.clip_semantic_score - 0.50) * 0.16 if res.clip_semantic_score > 0 else 0.0
    eye_sharp_bonus = (
        0.05 if (res.face_count > 0 and res.face_sharpness_raw >= blur_thresh * 2.2) else 0.0
    )

    if res.face_count > 0:
        raw_aes = (
            0.28 * perceptual_q
            + 0.22 * res.composition_score
            + 0.25 * res.emotion_score
            + 0.25 * res.artistic_score
            + semantic_bonus
            + eye_sharp_bonus
        )
    else:
        raw_aes = (
            0.34 * perceptual_q
            + 0.30 * res.composition_score
            + 0.36 * res.artistic_score
            + semantic_bonus
        )

    penalty = 0.65 * min(1.0, res.badness_score)
    res.aesthetic_score = round(_clamp(raw_aes - penalty, 0.0, 1.0) * 10.0, 2)
    return res


class PhotoAnalyzer:
    """
    Multi-threaded local CV/AI analyzer with Two-Stage High-Res Face Crop pipeline.
    Uses thread-local MediaPipe FaceDetector & FaceLandmarker instances for lock-free parallelism.
    """

    def __init__(self, settings: Optional[CullSettings] = None) -> None:
        self.settings = settings or CullSettings()
        self.face_detector_path = get_model_path("face_detector")
        self.face_landmarker_path = get_model_path("face_landmarker")
        self.aesthetic_model_path = get_model_path("aesthetic_onnx")
        # Pre-read model bytes in Python so MediaPipe C++ never fails on Windows paths with spaces
        # (e.g. "C:\Program Files\PickLab") or non-ASCII / PyInstaller _MEIPASS paths!
        self._face_detector_bytes: Optional[bytes] = (
            self.face_detector_path.read_bytes() if self.face_detector_path else None
        )
        self._face_landmarker_bytes: Optional[bytes] = (
            self.face_landmarker_path.read_bytes() if self.face_landmarker_path else None
        )
        self._onnx_scorer = _OnnxAestheticScorer(self.aesthetic_model_path)
        self._clip_engine = ClipAestheticEngine()
        self._iqa_engine = PerceptualIQAEngine()
        self._thread_local = threading.local()
        self._logged_mp_error = False
        self.last_mp_error: Optional[str] = None

    def _log_mp_error(self, tag: str, exc: Exception) -> None:
        tb = traceback.format_exc()
        self.last_mp_error = f"[{tag}] {type(exc).__name__}: {exc}\n{tb}"
        sys.stderr.write(f"[PickLab] {self.last_mp_error}\n")
        if self._logged_mp_error:
            return
        self._logged_mp_error = True
        try:
            log_p = get_user_logs_dir() / "analyzer_error.log"
            log_p.write_text(self.last_mp_error, encoding="utf-8")
        except OSError:
            pass

    @staticmethod
    def _make_base_options(model_bytes: bytes):
        """Construct MediaPipe BaseOptions with model_asset_buffer and explicit CPU delegate."""
        cpu_delegate = getattr(getattr(mp_python.BaseOptions, "Delegate", None), "CPU", None)
        if cpu_delegate is not None:
            return mp_python.BaseOptions(model_asset_buffer=model_bytes, delegate=cpu_delegate)
        return mp_python.BaseOptions(model_asset_buffer=model_bytes)

    @property
    def has_face_ai(self) -> bool:
        return HAS_MEDIAPIPE and self._face_landmarker_bytes is not None

    @property
    def has_aesthetic_onnx(self) -> bool:
        return self._onnx_scorer.is_available

    def _get_face_detector(self):
        """Thread-local MediaPipe FaceDetector for Stage 1 (~1440px scan) using memory buffer + CPU delegate."""
        if not HAS_MEDIAPIPE or self._face_detector_bytes is None:
            return None
        det = getattr(self._thread_local, "detector", None)
        if det is not None:
            return det if det is not False else None
        try:
            base = self._make_base_options(self._face_detector_bytes)
            opts = mp_vision.FaceDetectorOptions(
                base_options=base,
                running_mode=mp_vision.RunningMode.IMAGE,
                min_detection_confidence=0.35,
            )
            det = mp_vision.FaceDetector.create_from_options(opts)
            self._thread_local.detector = det
            return det
        except Exception as exc:  # noqa: BLE001
            self._log_mp_error("FaceDetector", exc)
            self._thread_local.detector = False
            return None

    def _get_face_landmarker(self, num_faces: int = 1):
        """Thread-local MediaPipe FaceLandmarker using memory buffer + CPU delegate (Windows/macOS safe)."""
        if not self.has_face_ai:
            return None
        attr = f"landmarker_{num_faces}"
        lm = getattr(self._thread_local, attr, None)
        if lm is not None:
            return lm if lm is not False else None
        try:
            base = self._make_base_options(self._face_landmarker_bytes)  # type: ignore[arg-type]
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base,
                running_mode=mp_vision.RunningMode.IMAGE,
                num_faces=num_faces,
                min_face_detection_confidence=0.35,
                min_face_presence_confidence=0.35,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=True,
            )
            lm = mp_vision.FaceLandmarker.create_from_options(opts)
            setattr(self._thread_local, attr, lm)
            return lm
        except Exception as exc:  # noqa: BLE001
            self._log_mp_error("FaceLandmarker", exc)
            setattr(self._thread_local, attr, False)
            return None

    def _get_haar_cascades(self):
        cascades = getattr(self._thread_local, "haar", None)
        if cascades is not None:
            return cascades
        try:
            face_c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            eye_c = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_eye.xml")
            self._thread_local.haar = (face_c, eye_c)
            return self._thread_local.haar
        except Exception:  # noqa: BLE001
            self._thread_local.haar = (None, None)
            return self._thread_local.haar

    # ------------------------------------------------------------------
    # Single-photo Two-Stage analysis
    # ------------------------------------------------------------------
    def analyze_photo(self, file_path: Path) -> AnalysisResult:
        res = AnalysisResult(file_path=Path(file_path))
        try:
            with Image.open(res.file_path) as raw_img:
                orig_img = ImageOps.exif_transpose(raw_img)
                if orig_img.mode != "RGB":
                    orig_img = orig_img.convert("RGB")
                orig_w, orig_h = orig_img.size
                res.width = orig_w
                res.height = orig_h

                # Working copy (~1440px long edge) for Stage 1 detection & global CV metrics
                work_img = orig_img.copy()
                if max(orig_w, orig_h) > 1440:
                    work_img.thumbnail((1440, 1440), Image.Resampling.BILINEAR)
                rgb_work = np.asarray(work_img, dtype=np.uint8)

                # Stage 1: Find primary face bounding boxes on ~1440px working image
                gray_work = cv2.cvtColor(rgb_work, cv2.COLOR_RGB2GRAY)
                primary_norm_boxes, work_face_boxes = self._stage1_detect_primary_faces(rgb_work, gray_work)

                # Stage 2: High-Res Face Crop directly from full-res orig_img -> 512x512 -> FaceLandmarker
                face_info = self._stage2_inspect_highres_faces(orig_img, primary_norm_boxes)
        except Exception as exc:  # noqa: BLE001
            res.error = f"Không đọc được ảnh: {exc}"
            res.badness_score = 1.0
            res.veto_rejected = True
            return res

        # 1. Subject-Anchored Exposure & Dynamic Range (avoids low-key/high-key false positives)
        under_s, over_s, mean_lum, subj_lum, dyn_range = self._analyze_subject_exposure(gray_work, work_face_boxes)
        res.underexposed_score = under_s
        res.overexposed_score = over_s
        res.mean_luminance = mean_lum
        res.subject_luminance = subj_lum

        # 2. Populate Face, Eye & Motion Blur metrics from Stage 2
        res.face_count = face_info["face_count"]
        res.raw_blink = face_info["raw_blink"]
        res.raw_ear = face_info["raw_ear"]
        res.raw_gaze = face_info["raw_gaze"]
        res.raw_wide = face_info["raw_wide"]
        res.raw_awkward = face_info["raw_awkward"]
        res.clip_awkward_prob = face_info["clip_awkward_prob"]
        res.head_yaw_deg = face_info["head_yaw_deg"]
        res.head_pitch_deg = face_info["head_pitch_deg"]
        res.face_sharpness_raw = face_info["face_sharpness_raw"]
        res.emotion_score = face_info["emotion_score"]

        # 3. Subject-Aware Sharpness & 2D FFT Motion Blur
        if res.face_count > 0 and res.face_sharpness_raw > 0:
            res.sharpness_raw = res.face_sharpness_raw
            res.raw_motion_blur = face_info["face_motion_blur"]
        else:
            res.sharpness_raw = self._analyze_global_sharpness(gray_work)
            ch, cw = gray_work.shape[:2]
            center_crop = gray_work[ch // 4:3 * ch // 4, cw // 4:3 * cw // 4]
            res.raw_motion_blur = _detect_motion_blur_fft(center_crop)

        sharp_norm = _clamp(math.log1p(max(0.0, res.sharpness_raw)) / math.log1p(650.0))

        # 4. Noise estimate & Optional Perceptual IQA (MUSIQ/TOPIQ)
        noise_score = self._estimate_noise(gray_work)
        iqa_q = self._iqa_engine.score_quality(rgb_work)

        # 5. Composition
        res.composition_score = self._analyze_composition(rgb_work, gray_work, work_face_boxes)

        # 6. Artistic / Aesthetic (OpenCLIP + LAION Aesthetic v2 -> ONNX -> Heuristic)
        heuristic_art = self._analyze_artistic_heuristic(rgb_work, gray_work, work_face_boxes)
        clip_aes, clip_sem = self._clip_engine.score_image(rgb_work)
        if clip_aes is not None:
            res.artistic_score = _clamp(0.75 * clip_aes + 0.25 * heuristic_art)
            res.clip_semantic_score = clip_sem if clip_sem is not None else 0.5
        else:
            onnx_art = self._onnx_scorer.predict(rgb_work)
            res.artistic_score = (
                _clamp(0.68 * onnx_art + 0.32 * heuristic_art) if onnx_art is not None else heuristic_art
            )

        # 7. Technical quality & Perceptual IQA blend
        exposure_balance = _clamp(1.0 - max(under_s, over_s) * 1.15 - abs(subj_lum - 128.0) / 190.0)
        res.technical_score = _clamp(
            0.44 * sharp_norm
            + 0.28 * exposure_balance
            + 0.16 * dyn_range
            + 0.12 * noise_score
        )
        if iqa_q is not None:
            res.iqa_quality_score = _clamp(0.65 * iqa_q + 0.35 * res.technical_score)
        else:
            res.iqa_quality_score = res.technical_score

        # 8. Good tags
        good_tags: List[GoodTag] = []
        if sharp_norm >= 0.72:
            good_tags.append(GoodTag.SHARP)
        if exposure_balance >= 0.75:
            good_tags.append(GoodTag.GOOD_EXPOSURE)
        if res.composition_score >= 0.70:
            good_tags.append(GoodTag.GOOD_COMPOSITION)
        if res.face_count > 0 and res.emotion_score >= 0.72:
            good_tags.append(GoodTag.GOOD_EMOTION)
        if res.artistic_score >= 0.70:
            good_tags.append(GoodTag.ARTISTIC)
        res.good_tags = good_tags

        # 9. Apply tunable thresholds, Critical Penalty & Hard Veto Gate
        return apply_settings_to_result(res, self.settings)

    # ------------------------------------------------------------------
    # Stage 1: Primary Face Detection (~1440px)
    # ------------------------------------------------------------------
    def _stage1_detect_primary_faces(
        self, rgb_work: np.ndarray, gray_work: np.ndarray
    ) -> Tuple[List[Tuple[float, float, float, float]], List[Tuple[int, int, int, int]]]:
        """
        Detect candidate faces on ~1440px image and filter to primary subjects only.
        Returns (normalized_boxes [(nx1, ny1, nx2, ny2)], pixel_boxes_on_work [(x1, y1, x2, y2)]).
        """
        h, w = rgb_work.shape[:2]
        raw_boxes: List[Tuple[int, int, int, int]] = []

        # Method A: MediaPipe FaceDetector (fast & robust)
        detector = self._get_face_detector()
        if detector is not None:
            try:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_work))
                res = detector.detect(mp_img)
                for det in res.detections:
                    bb = det.bounding_box
                    x1 = max(0, int(bb.origin_x))
                    y1 = max(0, int(bb.origin_y))
                    x2 = min(w, int(bb.origin_x + bb.width))
                    y2 = min(h, int(bb.origin_y + bb.height))
                    if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                        raw_boxes.append((x1, y1, x2, y2))
            except Exception:  # noqa: BLE001
                pass

        # Method B: Fallback to MediaPipe FaceLandmarker on working image if FaceDetector unavailable
        if not raw_boxes and self.has_face_ai:
            lm_multi = self._get_face_landmarker(num_faces=6)
            if lm_multi is not None:
                try:
                    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_work))
                    det = lm_multi.detect(mp_img)
                    for lm_list in det.face_landmarks:
                        xs = [p.x * w for p in lm_list]
                        ys = [p.y * h for p in lm_list]
                        x1, x2 = max(0, int(min(xs))), min(w, int(max(xs)))
                        y1, y2 = max(0, int(min(ys))), min(h, int(max(ys)))
                        if (x2 - x1) >= 24 and (y2 - y1) >= 24:
                            raw_boxes.append((x1, y1, x2, y2))
                except Exception:  # noqa: BLE001
                    pass

        # Method C: Fallback to OpenCV Haar Cascade
        if not raw_boxes:
            face_c, _ = self._get_haar_cascades()
            if face_c is not None and not face_c.empty():
                scale = 800.0 / max(w, h) if max(w, h) > 800 else 1.0
                g_small = cv2.resize(gray_work, (int(w * scale), int(h * scale))) if scale < 1.0 else gray_work
                faces = face_c.detectMultiScale(g_small, scaleFactor=1.12, minNeighbors=5, minSize=(36, 36))
                for fx, fy, fw, fh in faces:
                    raw_boxes.append((
                        int(fx / scale),
                        int(fy / scale),
                        min(w, int((fx + fw) / scale)),
                        min(h, int((fy + fh) / scale)),
                    ))

        if not raw_boxes:
            return [], []

        # Filter out tiny or bokeh-blurred background bystanders
        img_area = float(w * h)
        scored = []
        for x1, y1, x2, y2 in raw_boxes:
            area = float(max(1, (x2 - x1) * (y2 - y1)))
            patch = gray_work[y1:y2, x1:x2]
            sharp = float(cv2.Laplacian(patch, cv2.CV_32F).var()) if patch.size >= 200 else 0.0
            cx = 0.5 * (x1 + x2) / w
            cy = 0.5 * (y1 + y2) / h
            center_dist = math.hypot(cx - 0.5, cy - 0.45)
            scored.append((area, sharp, center_dist, (x1, y1, x2, y2)))

        scored.sort(key=lambda item: item[0], reverse=True)
        max_area = scored[0][0]
        max_sharp = max(item[1] for item in scored) + 1e-6

        primary_work_boxes: List[Tuple[int, int, int, int]] = []
        for area, sharp, center_dist, box in scored:
            area_ratio = area / img_area
            # Always keep the largest face; keep secondary faces if they are main subjects
            if area == max_area:
                primary_work_boxes.append(box)
                continue
            is_large_enough = area >= max_area * 0.22 and area_ratio >= 0.004
            is_not_bokeh_bg = (sharp >= max_sharp * 0.22) or (area >= max_area * 0.45)
            is_in_subject_zone = center_dist <= 0.48 or area >= max_area * 0.35
            if is_large_enough and is_not_bokeh_bg and is_in_subject_zone:
                primary_work_boxes.append(box)
            if len(primary_work_boxes) >= 6:
                break

        norm_boxes = [
            (x1 / w, y1 / h, x2 / w, y2 / h)
            for (x1, y1, x2, y2) in primary_work_boxes
        ]
        return norm_boxes, primary_work_boxes

    # ------------------------------------------------------------------
    # Stage 2: High-Res Face Crop (35% pad -> 512x512) + MediaPipe FaceLandmarker
    # ------------------------------------------------------------------
    def _stage2_inspect_highres_faces(
        self, orig_img: Image.Image, norm_boxes: List[Tuple[float, float, float, float]]
    ) -> dict:
        result = {
            "face_count": 0,
            "raw_blink": 0.0,
            "raw_ear": 0.30,
            "raw_gaze": 0.0,
            "raw_wide": 0.0,
            "raw_awkward": 0.0,
            "clip_awkward_prob": 0.0,
            "head_yaw_deg": 0.0,
            "head_pitch_deg": 0.0,
            "face_sharpness_raw": 0.0,
            "face_motion_blur": 0.0,
            "emotion_score": 0.55,
        }
        if not norm_boxes:
            return result

        orig_w, orig_h = orig_img.size
        landmarker = self._get_face_landmarker(num_faces=1)

        worst_blink = 0.0
        min_ear = 0.35
        worst_gaze = 0.0
        worst_wide = 0.0
        worst_awkward = 0.0
        worst_clip_awkward = 0.0
        worst_yaw = 0.0
        worst_pitch = 0.0
        face_sharpness_list: List[float] = []
        face_motion_list: List[float] = []
        emotion_list: List[float] = []
        valid_faces = 0

        for nx1, ny1, nx2, ny2 in norm_boxes:
            fx1, fy1 = nx1 * orig_w, ny1 * orig_h
            fx2, fy2 = nx2 * orig_w, ny2 * orig_h
            bw, bh = fx2 - fx1, fy2 - fy1

            # Expand ~35% padding around face bbox directly on original full-res image
            pad_x = 0.35 * bw
            pad_y = 0.35 * bh
            cx1 = max(0, int(round(fx1 - pad_x)))
            cy1 = max(0, int(round(fy1 - pad_y)))
            cx2 = min(orig_w, int(round(fx2 + pad_x)))
            cy2 = min(orig_h, int(round(fy2 + pad_y)))
            if (cx2 - cx1) < 32 or (cy2 - cy1) < 32:
                continue

            crop_rgb = np.asarray(orig_img.crop((cx1, cy1, cx2, cy2)), dtype=np.uint8)
            crop_gray = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2GRAY)

            # High-res face & eye-band sharpness (85% full face crop + 15% upper-mid eye band)
            ch_c, cw_c = crop_gray.shape[:2]
            eye_band = crop_gray[int(ch_c * 0.22):int(ch_c * 0.62), int(cw_c * 0.15):int(cw_c * 0.85)]
            face_sharp_full = _roi_sharpness_metric(crop_gray, ref_width=384)
            eye_sharp = _roi_sharpness_metric(eye_band, ref_width=256) if eye_band.size >= 400 else face_sharp_full
            face_sharp = 0.85 * face_sharp_full + 0.15 * eye_sharp
            face_sharpness_list.append(face_sharp)

            # 2D FFT Motion Blur directly on the high-res face crop
            face_motion_list.append(_detect_motion_blur_fft(crop_gray))
            valid_faces += 1

            # Optional Zero-Shot OpenCLIP awkward expression check on face crop
            clip_awk = self._clip_engine.score_face_expression(crop_rgb)
            if clip_awk is not None:
                worst_clip_awkward = max(worst_clip_awkward, clip_awk)

            if landmarker is None:
                continue

            # Letterbox to 512x512 square (preserves iris circularity & EAR geometry)
            sq_512 = _letterbox_square(crop_rgb, size=512)
            try:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(sq_512))
                det = landmarker.detect(mp_img)
            except Exception:  # noqa: BLE001
                continue

            if not det.face_landmarks:
                continue

            lm = det.face_landmarks[0]
            bs = (
                {b.category_name: float(b.score) for b in det.face_blendshapes[0]}
                if det.face_blendshapes
                else {}
            )
            yaw_deg, pitch_deg = (
                _extract_yaw_pitch_deg(det.facial_transformation_matrixes[0])
                if det.facial_transformation_matrixes
                else (0.0, 0.0)
            )

            # 1. Closed / Half-closed Eyes (Blink Blendshapes + EAR)
            blink_l = bs.get("eyeBlinkLeft", 0.0)
            blink_r = bs.get("eyeBlinkRight", 0.0)
            avg_blink = 0.5 * (blink_l + blink_r)
            max_blink = max(blink_l, blink_r)
            min_blink = min(blink_l, blink_r)

            ear_l = _compute_ear(lm, LEFT_EYE_EAR_IDX, 512, 512)
            ear_r = _compute_ear(lm, RIGHT_EYE_EAR_IDX, 512, 512)
            avg_ear = 0.5 * (ear_l + ear_r)
            ear_closed_proxy = _clamp((0.22 - avg_ear) / 0.11)

            # Combine full blink (>0.55), drowsy half-closed (>0.35 on both), and low EAR
            drowsy_boost = 0.0
            if min_blink > 0.30 and avg_blink > 0.34:
                drowsy_boost = _clamp((avg_blink - 0.30) / 0.25) * 0.65
            face_blink = _clamp(
                max(
                    avg_blink,
                    0.68 * max_blink + 0.32 * min_blink,
                    0.55 * avg_blink + 0.45 * ear_closed_proxy,
                    drowsy_boost,
                )
            )

            # 2. Sidelong Gaze / Eye Roll (EyeLook Blendshapes + Iris 468/473 offset + Head Yaw/Pitch)
            face_gaze = 0.0
            if avg_blink < 0.60:  # Only inspect iris/gaze when eyes aren't fully shut
                look_in_l = bs.get("eyeLookInLeft", 0.0)
                look_out_l = bs.get("eyeLookOutLeft", 0.0)
                look_in_r = bs.get("eyeLookInRight", 0.0)
                look_out_r = bs.get("eyeLookOutRight", 0.0)
                look_up_l = bs.get("eyeLookUpLeft", 0.0)
                look_up_r = bs.get("eyeLookUpRight", 0.0)
                look_dn_l = bs.get("eyeLookDownLeft", 0.0)
                look_dn_r = bs.get("eyeLookDownRight", 0.0)

                # Gaze left/right pairs (both eyes moving together)
                gaze_side_1 = 0.5 * (look_out_l + look_in_r)  # looking subject-left
                gaze_side_2 = 0.5 * (look_out_r + look_in_l)  # looking subject-right
                gaze_h_bs = max(gaze_side_1, gaze_side_2)
                gaze_up_bs = 0.5 * (look_up_l + look_up_r)
                gaze_dn_bs = 0.5 * (look_dn_l + look_dn_r)

                # Iris geometric offset (landmarks 468 & 473)
                iris_h_dev, iris_v_up = self._compute_iris_deviation(lm)

                # Head yaw compensation: if head is turned moderately (12..38 deg),
                # attenuate horizontal gaze slightly when looking naturally with head turn
                yaw_atten = 1.0
                if 12.0 < abs(yaw_deg) < 38.0:
                    # Natural turn: eyes slightly following head direction -> mild attenuation
                    looking_same_dir = (yaw_deg > 0 and gaze_side_1 > gaze_side_2) or (
                        yaw_deg < 0 and gaze_side_2 > gaze_side_1
                    )
                    if looking_same_dir:
                        yaw_atten = 0.78

                horiz_gaze = _clamp(max(gaze_h_bs, 0.55 * gaze_h_bs + 0.45 * iris_h_dev) * yaw_atten)
                # Upward eye roll exposing white sclera is ALWAYS penalized strongly (no yaw attenuation)
                up_roll = _clamp(max(gaze_up_bs * 1.15, 0.55 * gaze_up_bs + 0.45 * iris_v_up))
                down_gaze = _clamp(gaze_dn_bs * (0.80 if pitch_deg < -12.0 else 0.95))

                face_gaze = _clamp(max(horiz_gaze, up_roll, down_gaze))

            # 3. Wide / Staring Eyes (EyeWide Blendshapes + Sclera-to-Iris vertical exposure)
            wide_l = bs.get("eyeWideLeft", 0.0)
            wide_r = bs.get("eyeWideRight", 0.0)
            wide_bs = max(0.5 * (wide_l + wide_r), 0.88 * max(wide_l, wide_r))
            sclera_wide = self._compute_sclera_wide_score(lm) if avg_blink < 0.35 else 0.0
            face_wide = _clamp(max(wide_bs, 0.55 * wide_bs + 0.45 * sclera_wide, sclera_wide * 0.90))

            # 4. Awkward Expression (Asymmetric blink + mid-speech + crooked mouth + browDown)
            blink_asym = abs(blink_l - blink_r)
            asym_eye_score = _clamp((blink_asym - 0.25) / 0.28) if blink_asym > 0.28 else 0.0

            jaw_open = bs.get("jawOpen", 0.0)
            smile_l = bs.get("mouthSmileLeft", 0.0)
            smile_r = bs.get("mouthSmileRight", 0.0)
            avg_smile = 0.5 * (smile_l + smile_r)
            smile_asym = abs(smile_l - smile_r)

            funnel = bs.get("mouthFunnel", 0.0)
            pucker = bs.get("mouthPucker", 0.0)
            mouth_shift = max(bs.get("mouthLeft", 0.0), bs.get("mouthRight", 0.0))
            frown = 0.5 * (bs.get("mouthFrownLeft", 0.0) + bs.get("mouthFrownRight", 0.0))
            brow_down = 0.5 * (bs.get("browDownLeft", 0.0) + bs.get("browDownRight", 0.0))
            sneer = max(bs.get("noseSneerLeft", 0.0), bs.get("noseSneerRight", 0.0))

            mid_speech = _clamp((jaw_open - 0.26) / 0.34) * _clamp(1.0 - avg_smile * 1.45)
            crooked_mouth = _clamp(max(smile_asym - 0.24, mouth_shift - 0.32) / 0.30)
            grimace = _clamp((max(funnel, pucker * 0.85, frown, sneer * 0.90) - 0.34) * 1.45)
            heavy_frown = _clamp((brow_down - 0.48) / 0.30) * _clamp(1.0 - avg_smile * 1.5)

            face_awkward = _clamp(max(asym_eye_score, mid_speech, crooked_mouth, grimace, heavy_frown))
            if clip_awk is not None and clip_awk > 0.65:
                # Blend Zero-Shot OpenCLIP awkwardness with MediaPipe blendshapes
                face_awkward = _clamp(0.65 * face_awkward + 0.35 * clip_awk)

            # 5. Good Emotion score for Best Photos ranking
            eye_clarity = _clamp(1.0 - max(face_blink, face_gaze, face_wide) * 1.35)
            smile_balance = _clamp(1.0 - smile_asym * 1.8)
            natural_smile = _clamp(avg_smile * 1.25) * smile_balance
            emo = _clamp(
                0.45 * eye_clarity
                + 0.40 * (0.45 + 0.55 * natural_smile)
                + 0.15 * (1.0 - face_awkward)
            )
            emotion_list.append(emo)

            # Aggregate worst metrics across primary faces
            if face_blink > worst_blink:
                worst_blink = face_blink
            min_ear = min(min_ear, avg_ear)
            if face_gaze > worst_gaze:
                worst_gaze = face_gaze
                worst_yaw = yaw_deg
                worst_pitch = pitch_deg
            worst_wide = max(worst_wide, face_wide)
            worst_awkward = max(worst_awkward, face_awkward)

        result["face_count"] = valid_faces
        result["raw_blink"] = worst_blink
        result["raw_ear"] = min_ear if valid_faces > 0 else 0.30
        result["raw_gaze"] = worst_gaze
        result["raw_wide"] = worst_wide
        result["raw_awkward"] = worst_awkward
        result["clip_awkward_prob"] = worst_clip_awkward
        result["head_yaw_deg"] = worst_yaw
        result["head_pitch_deg"] = worst_pitch
        if face_sharpness_list:
            result["face_sharpness_raw"] = float(min(face_sharpness_list[:2]))
        if face_motion_list:
            result["face_motion_blur"] = float(max(face_motion_list[:2]))
        if emotion_list:
            result["emotion_score"] = float(np.mean(emotion_list))
        return result

    @staticmethod
    def _compute_iris_deviation(lm) -> Tuple[float, float]:
        """
        Compute normalized horizontal iris corner deviation (0..1) and upward iris roll (0..1)
        using MediaPipe 478 landmarks (Iris centers 468 & 473).
        """
        if len(lm) <= RIGHT_IRIS_BOTTOM:
            return 0.0, 0.0

        def _eye_offsets(outer_i, inner_i, top_i, bot_i, iris_i):
            ox, oy = lm[outer_i].x, lm[outer_i].y
            ix, iy = lm[inner_i].x, lm[inner_i].y
            tx, ty = lm[top_i].x, lm[top_i].y
            bx, by = lm[bot_i].x, lm[bot_i].y
            cx, cy = lm[iris_i].x, lm[iris_i].y

            ew = math.hypot(ix - ox, iy - oy)
            eh = math.hypot(bx - tx, by - ty)
            if ew < 1e-4 or eh < 1e-4:
                return 0.5, 0.5
            # Project iris center onto outer->inner vector
            ux, uy = (ix - ox) / ew, (iy - oy) / ew
            h_ratio = ((cx - ox) * ux + (cy - oy) * uy) / ew
            # Project iris center onto top->bottom vector
            vx, vy = (bx - tx) / eh, (by - ty) / eh
            v_ratio = ((cy - ty) * vy + (cx - tx) * vx) / eh
            return _clamp(h_ratio, 0.0, 1.0), _clamp(v_ratio, 0.0, 1.0)

        lh, lv = _eye_offsets(LEFT_EYE_OUTER, LEFT_EYE_INNER, LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_CENTER)
        rh, rv = _eye_offsets(RIGHT_EYE_INNER, RIGHT_EYE_OUTER, RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_CENTER)

        # Normal centered iris has h_ratio ~ 0.45..0.55; extreme sidelong glance < 0.28 or > 0.72
        h_dev = max(abs(lh - 0.5), abs(rh - 0.5))
        iris_h_score = _clamp((h_dev - 0.14) / 0.20)

        # Normal v_ratio ~ 0.45..0.58; upward eye roll pushes iris toward top eyelid (v_ratio < 0.34)
        min_v = min(lv, rv)
        iris_up_score = _clamp((0.36 - min_v) / 0.18)
        return iris_h_score, iris_up_score

    @staticmethod
    def _compute_sclera_wide_score(lm) -> float:
        """Detect wide/staring eyes where vertical eyelid opening significantly exceeds iris diameter."""
        if len(lm) <= RIGHT_IRIS_BOTTOM:
            return 0.0

        def _eye_wide_ratio(top_i, bot_i, iris_top_i, iris_bot_i):
            eye_h = math.hypot(lm[bot_i].x - lm[top_i].x, lm[bot_i].y - lm[top_i].y)
            iris_d = math.hypot(lm[iris_bot_i].x - lm[iris_top_i].x, lm[iris_bot_i].y - lm[iris_top_i].y)
            if iris_d < 1e-4:
                return 0.90
            return eye_h / iris_d

        r_left = _eye_wide_ratio(LEFT_EYE_TOP, LEFT_EYE_BOTTOM, LEFT_IRIS_TOP, LEFT_IRIS_BOTTOM)
        r_right = _eye_wide_ratio(RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM, RIGHT_IRIS_TOP, RIGHT_IRIS_BOTTOM)
        max_ratio = max(r_left, r_right)
        # Normally eyelid covers top/bottom edge of iris (ratio ~ 0.78 - 1.05).
        # Ratio > 1.15 means sclera is exposed above/below iris (staring / wide eyes).
        return _clamp((max_ratio - 1.12) / 0.28)

    # ------------------------------------------------------------------
    # Global CV Sub-analyzers
    # ------------------------------------------------------------------
    def _analyze_subject_exposure(
        self, gray: np.ndarray, face_boxes: List[Tuple[int, int, int, int]]
    ) -> Tuple[float, float, float, float, float]:
        """
        Subject-Anchored Exposure Analysis.
        Separates subject/face luminance from global clipping to avoid false positives
        on artistic low-key (dark background) or high-key (white studio) photos.
        Returns (underexposed_score, overexposed_score, global_mean, subject_mean, dynamic_range_score).
        """
        h, w = gray.shape[:2]
        hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
        total = float(gray.size) + 1e-6
        probs = hist / total

        global_mean = float(np.mean(gray))
        p5, p95 = np.percentile(gray, (5, 95))
        global_shadow_clip = float(np.sum(probs[:16]))   # near-black pixels (<16)
        global_hl_clip = float(np.sum(probs[250:]))      # blown-out white (>250)

        # Extract subject patch (primary face inner ROI if present, else central 50%)
        if face_boxes:
            x1, y1, x2, y2 = face_boxes[0]
            subj = gray[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
            if subj.size < 200:
                subj = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
        else:
            subj = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]

        subj_mean = float(np.mean(subj)) if subj.size > 0 else global_mean
        subj_shadow_clip = float(np.mean(subj < 22)) if subj.size > 0 else global_shadow_clip
        subj_hl_clip = float(np.mean(subj > 245)) if subj.size > 0 else global_hl_clip

        # Check if a detected primary face is properly exposed (intentional low-key / high-key portrait)
        has_well_lit_face = bool(face_boxes) and (58.0 <= subj_mean <= 200.0)

        # Underexposed ONLY if subject/face is severely dark OR (>65% global shadow clip without a well-lit face)
        under = 0.0
        if subj_mean < 44.0 and subj_shadow_clip > 0.42:
            lum_term = _clamp((48.0 - subj_mean) / 34.0)
            clip_term = _clamp((subj_shadow_clip - 0.35) / 0.45)
            under = _clamp(0.55 * lum_term + 0.45 * clip_term)
        elif global_shadow_clip > 0.65 and not has_well_lit_face:
            under = _clamp(0.65 + (global_shadow_clip - 0.65) * 1.4)

        # Overexposed ONLY if subject/face skin is blown out OR (>55% global highlight clip without a well-lit face)
        over = 0.0
        if subj_mean > 214.0 and subj_hl_clip > 0.28:
            lum_term = _clamp((subj_mean - 208.0) / 38.0)
            clip_term = _clamp((subj_hl_clip - 0.22) / 0.45)
            over = _clamp(0.50 * lum_term + 0.50 * clip_term)
        elif global_hl_clip > 0.55 and not has_well_lit_face:
            over = _clamp(0.65 + (global_hl_clip - 0.55) * 1.4)

        dyn_range = _clamp((float(p95 - p5) - 60.0) / 140.0)
        return under, over, global_mean, subj_mean, dyn_range

    def _analyze_global_sharpness(self, gray: np.ndarray) -> float:
        """Evaluate sharpness on top 25% sharpest tiles (4x4 grid) to avoid bokeh false positives."""
        h, w = gray.shape[:2]
        tile_scores: List[float] = []
        step_y = max(1, h // 4)
        step_x = max(1, w // 4)
        for r in range(4):
            for c in range(4):
                patch = gray[r * step_y:(r + 1) * step_y, c * step_x:(c + 1) * step_x]
                if patch.size >= 400:
                    tile_scores.append(_roi_sharpness_metric(patch, ref_width=320))
        tile_scores.sort(reverse=True)
        return float(np.mean(tile_scores[:4])) if tile_scores else 0.0

    def _estimate_noise(self, gray: np.ndarray) -> float:
        small = cv2.resize(gray, (320, 240), interpolation=cv2.INTER_AREA)
        med = cv2.medianBlur(small, 3)
        diff = np.abs(small.astype(np.float32) - med.astype(np.float32))
        mad = float(np.median(diff))
        return _clamp(1.0 - (mad - 1.5) / 10.0)

    def _analyze_composition(
        self, rgb: np.ndarray, gray: np.ndarray, face_boxes: List[Tuple[int, int, int, int]]
    ) -> float:
        h, w = gray.shape[:2]
        third_pts = [(w / 3.0, h / 3.0), (2 * w / 3.0, h / 3.0), (w / 3.0, 2 * h / 3.0), (2 * w / 3.0, 2 * h / 3.0)]
        diag = math.hypot(w, h) + 1e-6

        if face_boxes:
            x1, y1, x2, y2 = face_boxes[0]
            cx = 0.5 * (x1 + x2)
            cy = y1 + 0.35 * (y2 - y1)
            min_dist = min(math.hypot(cx - px, cy - py) for px, py in third_pts)
            rot_score = _clamp(1.0 - (min_dist / (0.28 * diag)))
            headroom_ok = 1.0 if y1 > 0.03 * h else 0.6
        else:
            small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
            gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.sqrt(gx * gx + gy * gy)
            total_mag = float(np.sum(mag)) + 1e-6
            yy, xx = np.mgrid[0:120, 0:160]
            cx = float(np.sum(xx * mag) / total_mag) * (w / 160.0)
            cy = float(np.sum(yy * mag) / total_mag) * (h / 120.0)
            min_dist = min(math.hypot(cx - px, cy - py) for px, py in third_pts)
            rot_score = _clamp(1.0 - (min_dist / (0.30 * diag)))
            headroom_ok = 0.85

        left_mean = float(np.mean(gray[:, :w // 2]))
        right_mean = float(np.mean(gray[:, w // 2:]))
        balance_score = _clamp(1.0 - abs(left_mean - right_mean) / 110.0)

        center = gray[h // 4:3 * h // 4, w // 4:3 * w // 4]
        center_lap = float(cv2.Laplacian(center, cv2.CV_32F).var()) if center.size > 0 else 0.0
        border_lap = float(cv2.Laplacian(gray[:h // 5, :], cv2.CV_32F).var()) + 1.0
        separation = _clamp(math.log1p(center_lap / border_lap) / 2.2)

        return _clamp(0.45 * rot_score + 0.25 * balance_score + 0.20 * separation + 0.10 * headroom_ok)

    def _analyze_artistic_heuristic(
        self, rgb: np.ndarray, gray: np.ndarray, face_boxes: List[Tuple[int, int, int, int]]
    ) -> float:
        small_rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)

        sat = hsv[:, :, 1].astype(np.float32) / 255.0
        sat_score = _clamp(1.0 - abs(float(np.mean(sat)) - 0.36) / 0.42)

        r = small_rgb[:, :, 0].astype(np.float32)
        g = small_rgb[:, :, 1].astype(np.float32)
        b = small_rgb[:, :, 2].astype(np.float32)
        rg = r - g
        yb = 0.5 * (r + g) - b
        colorfulness = math.sqrt(float(np.var(rg) + np.var(yb))) + 0.3 * math.sqrt(
            float(np.mean(rg) ** 2 + np.mean(yb) ** 2)
        )
        color_score = _clamp(1.0 - abs(colorfulness - 48.0) / 55.0)

        rms_contrast = float(np.std(gray.astype(np.float32))) / 255.0
        contrast_score = _clamp(1.0 - abs(rms_contrast - 0.24) / 0.22)
        face_bonus = 0.72 if face_boxes else 0.65

        return _clamp(0.30 * sat_score + 0.28 * color_score + 0.27 * contrast_score + 0.15 * face_bonus)

    # ------------------------------------------------------------------
    # Batch parallel analysis
    # ------------------------------------------------------------------
    def analyze_batch(
        self,
        file_paths: Sequence[Path],
        progress_cb: Optional[ProgressCallback] = None,
        cancel_check: Optional[CancelCheck] = None,
    ) -> List[AnalysisResult]:
        total = len(file_paths)
        if total == 0:
            return []

        max_workers = self.settings.max_workers
        if max_workers <= 0:
            cpu_count = os.cpu_count() or 4
            max_workers = max(2, min(cpu_count, 8))

        results: List[Optional[AnalysisResult]] = [None] * total
        completed = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_idx = {
                executor.submit(self.analyze_photo, p): idx
                for idx, p in enumerate(file_paths)
            }

            for future in as_completed(future_to_idx):
                if cancel_check and cancel_check():
                    for f in future_to_idx:
                        f.cancel()
                    break

                idx = future_to_idx[future]
                path = file_paths[idx]
                try:
                    results[idx] = future.result()
                except Exception as exc:  # noqa: BLE001
                    results[idx] = AnalysisResult(file_path=Path(path), error=str(exc), veto_rejected=True)

                completed += 1
                if progress_cb:
                    progress_cb(completed, total, path.name)

        return [r for r in results if r is not None]


# ----------------------------------------------------------------------
# Filtering, Critical Eye Priority & Hard Veto Gate Selection
# ----------------------------------------------------------------------
def select_bad_photos(
    results: Sequence[AnalysisResult],
    settings: Optional[CullSettings] = None,
    max_bad_ratio: Optional[float] = None,
    badness_threshold: Optional[float] = None,
    prioritize_eye_defects: Optional[bool] = None,
) -> List[AnalysisResult]:
    """
    Select bad photos sorted with critical eye defects FIRST, then badness_score descending.
    If prioritize_eye_defects is True, all clear eye/expression defect photos are retained even
    if their count slightly exceeds max_bad_ratio (10%).
    """
    total = len(results)
    if total == 0:
        return []

    cfg = settings or CullSettings()
    ratio = cfg.max_bad_ratio if max_bad_ratio is None else max_bad_ratio
    thresh = cfg.badness_threshold if badness_threshold is None else badness_threshold
    prio_eyes = cfg.prioritize_eye_defects if prioritize_eye_defects is None else prioritize_eye_defects

    candidates = [
        r for r in results
        if r.error is None and r.bad_reasons and (r.has_critical_eye_defect or r.badness_score >= thresh)
    ]
    # Sort critical eye defects to the very top, then highest badness_score
    candidates.sort(key=lambda r: (1 if r.has_critical_eye_defect else 0, r.badness_score), reverse=True)

    max_count = max(1, int(math.floor(total * ratio))) if ratio > 0 else 0
    if not prio_eyes:
        return candidates[:max_count]

    # Keep ALL critical eye/expression defects + fill remaining cap with other bad photos
    critical = [r for r in candidates if r.has_critical_eye_defect]
    others = [r for r in candidates if not r.has_critical_eye_defect]
    remaining_slots = max(0, max_count - len(critical))
    return critical + others[:remaining_slots]


def select_best_photos(
    results: Sequence[AnalysisResult],
    settings: Optional[CullSettings] = None,
    best_ratio: Optional[float] = None,
) -> Tuple[List[AnalysisResult], int]:
    """
    Hard Veto Gate + Top 3%-6% Aesthetic Ranking.
    Returns (selected_best_photos, vetoed_count).
    """
    total = len(results)
    if total == 0:
        return [], 0

    cfg = settings or CullSettings()
    ratio = cfg.best_ratio if best_ratio is None else best_ratio

    # Hard Veto Gate: completely reject any photo with eye, expression, blur, or exposure defects
    eligible = [r for r in results if r.error is None and not r.veto_rejected]
    vetoed_count = sum(1 for r in results if r.error is None and r.veto_rejected)

    eligible.sort(key=lambda r: r.aesthetic_score, reverse=True)
    target_count = max(1, int(round(total * ratio))) if eligible else 0
    return eligible[:target_count], vetoed_count
