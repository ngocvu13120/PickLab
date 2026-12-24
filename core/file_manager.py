"""Cross-platform file scanning, safe Copy/Cut staging, Trash deletion, and TXT logging/export."""

from __future__ import annotations

import datetime
import shutil
import threading
from pathlib import Path
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from send2trash import send2trash

from core.models import FileOperation

JPEG_EXTENSIONS = {".jpg", ".jpeg"}

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


def is_jpeg_file(path: Path) -> bool:
    """Return True if path is a regular file with a .jpg or .jpeg extension (case-insensitive)."""
    return path.is_file() and path.suffix.lower() in JPEG_EXTENSIONS


def scan_jpeg_files(
    source_dir: Path,
    include_subfolders: bool = False,
    cancel_check: Optional[CancelCheck] = None,
) -> List[Path]:
    """Scan a directory for JPEG files (case-insensitive .jpg / .jpeg)."""
    source = Path(source_dir)
    if not source.exists() or not source.is_dir():
        return []

    results: List[Path] = []
    iterator: Iterable[Path] = source.rglob("*") if include_subfolders else source.iterdir()

    for entry in iterator:
        if cancel_check and cancel_check():
            break
        try:
            # Skip hidden macOS resource forks like ._IMG_0001.JPG
            if entry.name.startswith("._"):
                continue
            if is_jpeg_file(entry):
                results.append(entry)
        except OSError:
            continue

    results.sort(key=lambda p: p.name.lower())
    return results


def resolve_collision_path(dest_dir: Path, filename: str) -> Path:
    """Generate a non-colliding destination path inside dest_dir."""
    candidate = dest_dir / filename
    if not candidate.exists():
        return candidate

    stem = Path(filename).stem
    suffix = Path(filename).suffix
    counter = 1
    while True:
        candidate = dest_dir / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def stage_jpeg_files(
    source_files: Sequence[Path],
    dest_dir: Path,
    operation: FileOperation,
    progress_cb: Optional[ProgressCallback] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Tuple[List[Path], List[Tuple[Path, str]]]:
    """
    Copy or Cut (Move) JPEG files to dest_dir safely without overwriting existing files.

    Returns:
        (staged_paths, errors) where errors is a list of (source_path, error_message).
    """
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()

    total = len(source_files)
    staged: List[Path] = []
    errors: List[Tuple[Path, str]] = []

    for idx, src in enumerate(source_files, start=1):
        if cancel_check and cancel_check():
            break

        try:
            src_resolved = src.resolve()
            # If file is already inside the exact destination folder, keep it in place
            if src_resolved.parent == dest_resolved:
                staged.append(src_resolved)
            else:
                target = resolve_collision_path(dest, src.name)
                if operation == FileOperation.COPY:
                    shutil.copy2(str(src), str(target))
                else:
                    shutil.move(str(src), str(target))
                staged.append(target)
        except Exception as exc:  # noqa: BLE001
            errors.append((src, str(exc)))

        if progress_cb:
            progress_cb(idx, total, src.name)

    return staged, errors


class DeletionLogger:
    """Thread-safe logger that appends deleted photo filenames to log_xoa_anh_YYYYMMDD.txt."""

    def __init__(self, working_dir: Path) -> None:
        self.working_dir = Path(working_dir)
        self._lock = threading.Lock()

    @property
    def log_file_path(self) -> Path:
        date_str = datetime.datetime.now().strftime("%Y%m%d")
        return self.working_dir / f"log_xoa_anh_{date_str}.txt"

    def log_deleted(
        self,
        filenames: Sequence[str],
        reasons_map: Optional[dict[str, str]] = None,
    ) -> Path:
        """Append deleted filenames with timestamp to today's deletion log."""
        self.working_dir.mkdir(parents=True, exist_ok=True)
        log_path = self.log_file_path
        now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        with self._lock:
            is_new = not log_path.exists()
            with log_path.open("a", encoding="utf-8") as fh:
                if is_new:
                    fh.write(
                        f"# PickLab - Lịch sử xóa ảnh (Chuyển vào Thùng rác)\n"
                        f"# Thư mục làm việc: {self.working_dir}\n"
                        f"# Định dạng: [Thời gian] Tên_file | Lý do\n"
                        f"{'-' * 72}\n"
                    )
                for name in filenames:
                    reason = (reasons_map or {}).get(name, "")
                    if reason:
                        fh.write(f"[{now_str}] {name} | {reason}\n")
                    else:
                        fh.write(f"[{now_str}] {name}\n")

        return log_path


def trash_photos(
    file_paths: Sequence[Path],
    working_dir: Path,
    reasons_map: Optional[dict[str, str]] = None,
) -> Tuple[List[Path], List[Tuple[Path, str]], Optional[Path]]:
    """
    Safely move files to OS Trash / Recycle Bin via send2trash and log every deleted file.

    NEVER uses os.remove or unlink.
    Returns: (deleted_paths, errors, log_file_path)
    """
    deleted: List[Path] = []
    errors: List[Tuple[Path, str]] = []
    deleted_names: List[str] = []

    for path in file_paths:
        p = Path(path)
        if not p.exists():
            errors.append((p, "File không tồn tại"))
            continue
        try:
            send2trash(str(p))
            deleted.append(p)
            deleted_names.append(p.name)
        except Exception as exc:  # noqa: BLE001
            errors.append((p, str(exc)))

    log_path: Optional[Path] = None
    if deleted_names:
        logger = DeletionLogger(working_dir)
        log_path = logger.log_deleted(deleted_names, reasons_map=reasons_map)

    return deleted, errors, log_path


def export_filenames_txt(
    file_paths: Sequence[Path],
    output_txt_path: Path,
    include_extension: bool = True,
) -> Path:
    """Export selected photo filenames to a UTF-8 TXT file, one filename per line."""
    out = Path(output_txt_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        (Path(p).name if include_extension else Path(p).stem)
        for p in file_paths
    ]
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines))
        if lines:
            fh.write("\n")

    return out
