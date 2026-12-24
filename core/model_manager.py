"""Local offline AI model manager (discovery, download, and PyInstaller bundle support)."""

from __future__ import annotations

import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional

from core.paths import get_user_data_dir, resource_path

DownloadProgressCallback = Callable[[str, int, int], None]


@dataclass(frozen=True)
class ModelSpec:
    key: str
    filename: str
    url: str
    description: str
    required: bool = True
    approx_mb: float = 4.0


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "face_detector": ModelSpec(
        key="face_detector",
        filename="blaze_face_short_range.tflite",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
        ),
        description="MediaPipe BlazeFace Detector (Bước 1: tìm khuôn mặt chính)",
        required=True,
        approx_mb=0.23,
    ),
    "face_landmarker": ModelSpec(
        key="face_landmarker",
        filename="face_landmarker.task",
        url=(
            "https://storage.googleapis.com/mediapipe-models/"
            "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
        ),
        description="MediaPipe Face Landmarker (Bước 2: 478 landmarks + Iris + 52 Blendshapes)",
        required=True,
        approx_mb=3.8,
    ),
    "aesthetic_onnx": ModelSpec(
        key="aesthetic_onnx",
        filename="aesthetic_mobilenet.onnx",
        url="",  # Optional local ONNX model
        description="ONNX Aesthetic Predictor (chấm điểm thẩm mỹ/nghệ thuật cục bộ)",
        required=False,
        approx_mb=12.0,
    ),
}


def get_models_dir(create: bool = False) -> Path:
    """
    Return the local directory for storing AI model weights.
    Prioritizes bundled `assets/models` (via resource_path) for read-only access,
    and `get_user_data_dir()/models` when writing new downloads at runtime.
    """
    bundled = resource_path("assets/models")
    if not create and bundled.exists():
        return bundled

    legacy_models = resource_path("models")
    if not create and legacy_models.exists():
        return legacy_models

    user_models = get_user_data_dir() / "models"
    if create:
        user_models.mkdir(parents=True, exist_ok=True)
    return user_models


def get_model_path(key: str) -> Optional[Path]:
    """Return path to a model file (preferring bundled assets/models first for 100% offline use)."""
    spec = MODEL_REGISTRY.get(key)
    if not spec:
        return None

    candidates = [
        resource_path("assets/models") / spec.filename,
        resource_path("models") / spec.filename,
        get_user_data_dir() / "models" / spec.filename,
        Path.home() / ".picklab" / "models" / spec.filename,
    ]
    for path in candidates:
        try:
            if path.exists() and path.stat().st_size > 1024:
                return path
        except OSError:
            continue
    return None


def download_model(
    key: str,
    progress_cb: Optional[DownloadProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Path:
    """Download a registered model into the writable models directory with streaming progress."""
    spec = MODEL_REGISTRY[key]
    if not spec.url:
        raise ValueError(f"Model '{key}' has no direct download URL.")

    target_dir = get_models_dir(create=True)
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / spec.filename
    tmp_path = target_dir / f"{spec.filename}.part"

    req = urllib.request.Request(
        spec.url,
        headers={"User-Agent": "PickLab-Desktop/2.0"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        total_bytes = int(resp.headers.get("Content-Length") or 0)
        downloaded = 0
        chunk_size = 64 * 1024

        with tmp_path.open("wb") as out:
            while True:
                if cancel_check and cancel_check():
                    tmp_path.unlink(missing_ok=True)
                    raise InterruptedError("Model download cancelled.")
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb(spec.filename, downloaded, total_bytes)

    tmp_path.replace(target_path)
    return target_path


def ensure_default_models(
    progress_cb: Optional[DownloadProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict[str, Optional[Path]]:
    """Ensure required downloadable models exist locally; download missing ones."""
    resolved: Dict[str, Optional[Path]] = {}
    for key, spec in MODEL_REGISTRY.items():
        existing = get_model_path(key)
        if existing is not None:
            resolved[key] = existing
            continue
        if spec.required and spec.url:
            try:
                resolved[key] = download_model(key, progress_cb=progress_cb, cancel_check=cancel_check)
            except Exception:  # noqa: BLE001
                resolved[key] = None
        else:
            resolved[key] = None
    return resolved
