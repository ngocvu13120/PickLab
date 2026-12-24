"""CLI script to pre-download local offline AI models for PickLab (and for bundling into PyInstaller)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.model_manager import MODEL_REGISTRY, download_model, get_model_path


def main() -> int:
    local_bundle_dir = ROOT / "models"
    local_bundle_dir.mkdir(parents=True, exist_ok=True)

    for key, spec in MODEL_REGISTRY.items():
        if not spec.url:
            print(f"[SKIP] {key}: optional local ONNX model (place '{spec.filename}' in '{local_bundle_dir}' if desired).")
            continue

        existing = get_model_path(key)
        if existing is None:
            print(f"[DOWNLOAD] {spec.filename} (~{spec.approx_mb} MB) ...")

            def _cb(fname: str, done: int, total: int) -> None:
                if total > 0:
                    pct = done / total * 100.0
                    print(f"\r  {fname}: {done / 1024:.0f} / {total / 1024:.0f} KB ({pct:.1f}%)", end="", flush=True)

            existing = download_model(key, progress_cb=_cb)
            print()

        # Also copy into project ./models so PyInstaller bundles it automatically
        bundled_copy = local_bundle_dir / spec.filename
        if existing.resolve() != bundled_copy.resolve():
            shutil.copy2(str(existing), str(bundled_copy))

        print(f"[OK] {spec.filename} -> {bundled_copy}")

    print("\nHoàn tất chuẩn bị model AI offline.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
