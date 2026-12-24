"""
Prepare Offline AI Models for PickLab v1.0 Standalone Packaging.

Downloads and stages all required model weights directly into `assets/models/` so that
PyInstaller bundles them inside PickLab.exe / PickLab.app and end-users never need
internet access on a clean machine.

Usage:
    python scripts/prepare_models.py                  # Core MediaPipe + LAION Aesthetic head
    python scripts/prepare_models.py --with-clip-cache  # Also pre-cache OpenCLIP ViT-B-32 + pyiqa MUSIQ
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ai_engines import LAION_AESTHETIC_WEIGHTS_URL
from core.model_manager import MODEL_REGISTRY

ASSETS_MODELS_DIR = ROOT / "assets" / "models"


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "PickLab-Builder/1.0"})
    with urllib.request.urlopen(req, timeout=90) as resp:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        with tmp.open("wb") as out:
            while True:
                chunk = resp.read(64 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                if total > 0:
                    print(
                        f"\r  Downloading {dest.name}: {done / 1024:.0f} / {total / 1024:.0f} KB "
                        f"({done / total * 100:.1f}%)",
                        end="",
                        flush=True,
                    )
    print()
    tmp.replace(dest)


def _stage_file(filename: str, url: str) -> Path:
    dest = ASSETS_MODELS_DIR / filename
    if dest.exists() and dest.stat().st_size > 512:
        print(f"[OK] Already bundled: {dest}")
        return dest

    # Reuse existing file from ./models or ~/.picklab/models if present
    for candidate in (
        ROOT / "models" / filename,
        Path.home() / ".picklab" / "models" / filename,
    ):
        if candidate.exists() and candidate.stat().st_size > 512:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(candidate), str(dest))
            print(f"[COPY] {candidate} -> {dest}")
            return dest

    print(f"[FETCH] {filename} ...")
    _download_file(url, dest)
    print(f"[OK] Saved to {dest}")
    return dest


def _precache_clip_and_iqa() -> None:
    """Optionally pre-download OpenCLIP ViT-B-32 and pyiqa MUSIQ into assets/models/cache."""
    cache_root = ASSETS_MODELS_DIR / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(cache_root / "torch")
    os.environ["HF_HOME"] = str(cache_root / "huggingface")
    os.environ["XDG_CACHE_HOME"] = str(cache_root)

    try:
        import open_clip

        print("[CACHE] Pre-downloading OpenCLIP ViT-B-32 (laion2b_s34b_b79k)...")
        open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        print("[OK] OpenCLIP cached.")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Could not pre-cache OpenCLIP: {exc}")

    try:
        import pyiqa

        print("[CACHE] Pre-downloading pyiqa MUSIQ weights...")
        pyiqa.create_metric("musiq", device="cpu")
        print("[OK] pyiqa MUSIQ cached.")
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] Could not pre-cache pyiqa: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare offline AI models in assets/models/")
    parser.add_argument(
        "--with-clip-cache",
        action="store_true",
        help="Also pre-download OpenCLIP ViT-B-32 & pyiqa MUSIQ weights into assets/models/cache/",
    )
    args = parser.parse_args()

    ASSETS_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Core MediaPipe FaceDetector + FaceLandmarker
    for key in ("face_detector", "face_landmarker"):
        spec = MODEL_REGISTRY[key]
        _stage_file(spec.filename, spec.url)

    # 2. LAION Aesthetic v2 Linear Head (~3 KB)
    try:
        _stage_file("sa_0_4_vit_b_32_linear.pth", LAION_AESTHETIC_WEIGHTS_URL)
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] LAION linear head download skipped (offline?): {exc}")

    # 3. Optional full OpenCLIP + pyiqa offline cache
    if args.with_clip_cache:
        _precache_clip_and_iqa()

    print("\n[DONE] assets/models/ is ready for offline PyInstaller packaging.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
