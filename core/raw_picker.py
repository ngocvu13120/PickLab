"""
RAW Pick Core Module:
- Scans camera RAW formats from all major manufacturers (strictly excluding .jpg/.jpeg).
- Parses user filename lists (newline-separated or comma-separated, pasted or loaded from TXT).
- Smart Exact & Partial (substring) stem matching with deduplication and unmatched token reporting.
- Fast embedded JPEG preview extraction via rawpy.extract_thumb() (with half-size decode fallback).
- Safe Copy / Cut transfer with collision resolution and progress/ETA reporting.
"""

from __future__ import annotations

import io
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Set, Tuple

from PIL import Image, ImageOps

from core.file_manager import resolve_collision_path
from core.models import FileOperation

try:
    import rawpy

    HAS_RAWPY = True
except Exception:  # noqa: BLE001
    HAS_RAWPY = False

# Comprehensive set of camera RAW extensions (case-insensitive)
# Strictly excludes .jpg / .jpeg and standard non-RAW image formats
RAW_EXTENSIONS: Set[str] = {
    ".arw", ".srf", ".sr2",  # Sony
    ".cr2", ".cr3", ".crw",  # Canon
    ".nef", ".nrw",          # Nikon
    ".raf",                  # Fujifilm
    ".orf",                  # Olympus / OM System
    ".rw2",                  # Panasonic
    ".dng",                  # Leica / Adobe / Phone RAW
    ".pef",                  # Pentax
    ".srw",                  # Samsung
    ".iiq",                  # Phase One
    ".3fr", ".fff",          # Hasselblad
    ".rwl",                  # Leica
    ".x3f",                  # Sigma
    ".gpr",                  # GoPro
    ".erf", ".mef", ".mos", ".kdc", ".dcr",  # Epson / Mamiya / Leaf / Kodak
}

# Extensions to strip when normalizing user-pasted filenames
_STRIPPABLE_EXTS: Set[str] = RAW_EXTENSIONS | {
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".heic", ".heif", ".webp", ".bmp",
}

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


@dataclass
class RawFileEntry:
    path: Path
    size_bytes: int = 0

    @property
    def filename(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem

    @property
    def size_mb(self) -> float:
        return self.size_bytes / (1024.0 * 1024.0)


@dataclass
class RawMatchReport:
    matched_files: List[RawFileEntry] = field(default_factory=list)
    unmatched_tokens: List[str] = field(default_factory=list)
    total_queries: int = 0


def is_raw_file(path: Path) -> bool:
    """Return True iff path is a regular file with a recognized camera RAW extension (NEVER .jpg/.jpeg)."""
    if not path.is_file():
        return False
    ext = path.suffix.lower()
    if ext in {".jpg", ".jpeg"}:
        return False
    return ext in RAW_EXTENSIONS


def scan_raw_files(
    source_dir: Path,
    include_subfolders: bool = False,
    cancel_check: Optional[CancelCheck] = None,
) -> List[RawFileEntry]:
    """Scan a directory for camera RAW files (excluding macOS ._ resource forks and all JPEGs)."""
    source = Path(source_dir)
    if not source.exists() or not source.is_dir():
        return []

    results: List[RawFileEntry] = []
    iterator: Iterable[Path] = source.rglob("*") if include_subfolders else source.iterdir()

    for entry in iterator:
        if cancel_check and cancel_check():
            break
        try:
            if entry.name.startswith("._"):
                continue
            if is_raw_file(entry):
                results.append(RawFileEntry(path=entry, size_bytes=entry.stat().st_size))
        except OSError:
            continue

    results.sort(key=lambda e: e.filename.lower())
    return results


def parse_query_tokens(raw_text: str) -> List[str]:
    """
    Parse user input text into clean filename tokens.
    Supports newline-separated, comma-separated, semicolon-separated, or mixed formats.
    """
    if not raw_text:
        return []
    parts = re.split(r"[\r\n,;]+", raw_text)
    tokens: List[str] = []
    seen: Set[str] = set()
    for p in parts:
        cleaned = p.strip().strip('"').strip("'")
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            tokens.append(cleaned)
    return tokens


def normalize_query_stem(token: str) -> str:
    """
    Strip any image/RAW file extension and path prefix to obtain the lowercase core stem.
    Examples:
      'xx_112233.JPG' -> 'xx_112233'
      '112233.JPG'    -> '112233'
      '112233'        -> '112233'
      'folder/DSC_0042.ARW' -> 'dsc_0042'
    """
    name = Path(token.strip()).name
    p = Path(name)
    if p.suffix.lower() in _STRIPPABLE_EXTS:
        return p.stem.lower()
    return name.lower()


def match_raw_files(
    raw_entries: Sequence[RawFileEntry],
    query_tokens: Sequence[str],
) -> RawMatchReport:
    """
    Match user query tokens against scanned RAW files using Exact OR Partial (substring) stem matching.
    Deduplicates matched files and reports any tokens that matched zero RAW files.
    """
    report = RawMatchReport(total_queries=len(query_tokens))
    if not query_tokens:
        return report

    # Pre-compute lowercase stems for fast scanning
    indexed = [(entry, entry.stem.lower()) for entry in raw_entries]
    exact_map: dict[str, List[RawFileEntry]] = {}
    for entry, stem_lo in indexed:
        exact_map.setdefault(stem_lo, []).append(entry)

    matched_paths: Set[Path] = set()

    for token in query_tokens:
        core = normalize_query_stem(token)
        if not core:
            continue

        hits: List[RawFileEntry] = []
        # 1. Exact stem match first
        if core in exact_map:
            hits.extend(exact_map[core])
        else:
            # 2. Partial (substring) match on stem (e.g. '112233' matches 'xx_112233.ARW')
            for entry, stem_lo in indexed:
                if core in stem_lo:
                    hits.append(entry)

        if not hits:
            report.unmatched_tokens.append(token)
        else:
            for h in hits:
                if h.path not in matched_paths:
                    matched_paths.add(h.path)
                    report.matched_files.append(h)

    return report


def extract_raw_preview_pil(path: Path, max_dim: Optional[int] = None) -> Optional[Image.Image]:
    """
    Extract embedded JPEG/RGB preview from a camera RAW file at high speed using rawpy.extract_thumb().
    Falls back to half-size rawpy postprocessing if no embedded thumbnail exists.
    """
    if not HAS_RAWPY:
        return None
    try:
        with rawpy.imread(str(path)) as raw:
            img: Optional[Image.Image] = None
            try:
                thumb = raw.extract_thumb()
                if thumb.format == rawpy.ThumbFormat.JPEG:
                    img = Image.open(io.BytesIO(thumb.data))
                    img = ImageOps.exif_transpose(img)
                    if img.mode != "RGB":
                        img = img.convert("RGB")
                elif thumb.format == rawpy.ThumbFormat.BITMAP:
                    img = Image.fromarray(thumb.data)
                    if img.mode != "RGB":
                        img = img.convert("RGB")
            except Exception:  # noqa: BLE001
                img = None

            if img is None:
                rgb = raw.postprocess(half_size=True, use_camera_wb=True, no_auto_bright=False)
                img = Image.fromarray(rgb)

            if max_dim and max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
            return img
    except Exception:  # noqa: BLE001
        return None


def transfer_raw_files(
    source_files: Sequence[Path],
    dest_dir: Path,
    operation: FileOperation,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Tuple[List[Path], List[Tuple[Path, str]]]:
    """Copy or Cut (Move) selected RAW files to dest_dir safely without overwriting."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()

    total = len(source_files)
    transferred: List[Path] = []
    errors: List[Tuple[Path, str]] = []

    for idx, src in enumerate(source_files, start=1):
        if cancel_check and cancel_check():
            break
        try:
            src_resolved = src.resolve()
            if src_resolved.parent == dest_resolved:
                transferred.append(src_resolved)
            else:
                target = resolve_collision_path(dest, src.name)
                if operation == FileOperation.COPY:
                    shutil.copy2(str(src), str(target))
                else:
                    shutil.move(str(src), str(target))
                transferred.append(target)
        except Exception as exc:  # noqa: BLE001
            errors.append((src, str(exc)))

        if progress_cb:
            progress_cb(idx, total, src.name)

    return transferred, errors
