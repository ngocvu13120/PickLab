"""
Cross-platform path helpers for PickLab v1.0 (Dev Mode & PyInstaller Frozen Bundles).

CRITICAL RULE:
- Read-only bundled resources (models, icons) MUST be read via `resource_path(...)`.
- Writable runtime files (config.json, thumbnail cache, crash logs) MUST be written
  inside `get_user_data_dir()` / `get_user_cache_dir()` — NEVER inside the executable
  installation directory (`C:\\Program Files\\PickLab` or `/Applications/PickLab.app`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from core.version import APP_NAME, APP_VERSION

try:
    from platformdirs import user_cache_dir, user_data_dir

    HAS_PLATFORMDIRS = True
except Exception:  # noqa: BLE001
    HAS_PLATFORMDIRS = False


def is_frozen() -> bool:
    """Return True when running inside a PyInstaller standalone bundle."""
    return bool(getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"))


def resource_path(relative_path: str | Path) -> Path:
    """
    Resolve path to a bundled read-only resource (e.g. 'assets/models/face_landmarker.task').
    Uses sys._MEIPASS when packaged by PyInstaller, and project root during development.
    """
    if is_frozen():
        base = Path(sys._MEIPASS)  # type: ignore[attr-defined]
    else:
        base = Path(__file__).resolve().parent.parent
    return base / Path(relative_path)


def get_user_data_dir() -> Path:
    """
    Return OS-standard writable user data directory for PickLab:
    - Windows: %LOCALAPPDATA%\\PickLab
    - macOS:   ~/Library/Application Support/PickLab
    - Linux:   ~/.local/share/PickLab
    """
    if HAS_PLATFORMDIRS:
        p = Path(user_data_dir(APP_NAME, appauthor=False))
    elif sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        p = Path(local_app) / APP_NAME
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        p = Path.home() / ".local" / "share" / APP_NAME

    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Ultimate fallback (e.g. restricted sandbox)
        p = Path.home() / ".picklab"
        try:
            p.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    return p


def get_user_cache_dir() -> Path:
    """Return OS-standard writable cache directory for PickLab thumbnails & temp files."""
    if HAS_PLATFORMDIRS:
        p = Path(user_cache_dir(APP_NAME, appauthor=False))
    elif sys.platform == "win32":
        p = get_user_data_dir() / "Cache"
    elif sys.platform == "darwin":
        p = Path.home() / "Library" / "Caches" / APP_NAME
    else:
        p = Path.home() / ".cache" / APP_NAME

    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def get_user_logs_dir() -> Path:
    """Return writable logs directory for crash reports and diagnostics."""
    p = get_user_data_dir() / "logs"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def get_user_sessions_dir() -> Path:
    """Return writable sessions directory for auto-saved culling sessions."""
    p = get_user_data_dir() / "sessions"
    try:
        p.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return p


def get_config_file() -> Path:
    """Return path to user's writable config.json inside get_user_data_dir()."""
    return get_user_data_dir() / "config.json"


def configure_offline_model_env() -> None:
    """
    Point PyTorch / HuggingFace / OpenCLIP caches to bundled assets/models/cache if present,
    falling back to writable user cache dir so frozen apps work offline without PermissionError.
    """
    bundled_cache = resource_path("assets/models/cache")
    target_cache = bundled_cache if bundled_cache.exists() else (get_user_cache_dir() / "ai_cache")
    try:
        if not bundled_cache.exists():
            target_cache.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass

    os.environ.setdefault("TORCH_HOME", str(target_cache / "torch"))
    os.environ.setdefault("HF_HOME", str(target_cache / "huggingface"))
    os.environ.setdefault("XDG_CACHE_HOME", str(target_cache))
    if bundled_cache.exists():
        # Prefer local cached weights without failing on offline machines
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
