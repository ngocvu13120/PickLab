"""High-performance EXIF-aware asynchronous thumbnail cache (LRU RAM + Disk)."""

from __future__ import annotations

import hashlib
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Optional, Set

from PIL import Image, ImageOps
from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal
from PySide6.QtGui import QImage, QPixmap

from core.paths import get_user_cache_dir
from core.raw_picker import extract_raw_preview_pil, is_raw_file


def _load_thumbnail_qimage(path: Path, size: int, cache_dir: Path) -> Optional[QImage]:
    """Decode JPEG quickly with EXIF orientation, using disk cache when available."""
    try:
        stat = path.stat()
        key_raw = f"{path.resolve()}|{stat.st_mtime_ns}|{size}".encode("utf-8")
        cache_name = hashlib.blake2b(key_raw, digest_size=16).hexdigest() + ".jpg"
        cache_path = cache_dir / cache_name

        if cache_path.exists():
            qimg = QImage(str(cache_path))
            if not qimg.isNull():
                return qimg

        if is_raw_file(path):
            img = extract_raw_preview_pil(path, max_dim=size)
            if img is None:
                return None
        else:
            with Image.open(path) as opened:
                try:
                    opened.draft("RGB", (size * 2, size * 2))
                except Exception:  # noqa: BLE001
                    pass
                img = ImageOps.exif_transpose(opened)
                if img.mode != "RGB":
                    img = img.convert("RGB")
                img.thumbnail((size, size), Image.Resampling.BILINEAR)

        # Save to disk cache atomically
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp_path = cache_path.with_suffix(".tmp.jpg")
            img.save(tmp_path, format="JPEG", quality=82, optimize=False)
            tmp_path.replace(cache_path)
        except OSError:
            pass

        data = img.tobytes("raw", "RGB")
        w, h = img.size
        qimg = QImage(data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
        return qimg
    except Exception:  # noqa: BLE001
        return None


class _ThumbWorkerSignals(QObject):
    loaded = Signal(str, QImage)


class _ThumbRunnable(QRunnable):
    def __init__(self, path: Path, size: int, cache_dir: Path, signals: _ThumbWorkerSignals) -> None:
        super().__init__()
        self.path = path
        self.size = size
        self.cache_dir = cache_dir
        self.signals = signals
        self.setAutoDelete(True)

    def run(self) -> None:
        qimg = _load_thumbnail_qimage(self.path, self.size, self.cache_dir)
        if qimg is not None and not qimg.isNull():
            self.signals.loaded.emit(str(self.path), qimg)


class ThumbnailCache(QObject):
    """
    Thread-safe two-level thumbnail cache for smooth 60fps virtualized QListView scrolling.

    - L1: In-memory LRU cache of QPixmap (GUI thread only)
    - L2: Disk cache in OS temp directory
    """

    thumbnail_ready = Signal(str)

    def __init__(
        self,
        thumb_size: int = 400,
        max_memory_items: int = 800,
        cache_dir: Optional[Path] = None,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self.thumb_size = thumb_size
        self.max_memory_items = max_memory_items
        self.cache_dir = cache_dir or (get_user_cache_dir() / "thumbs")
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            self.cache_dir = Path(tempfile.gettempdir()) / "picklab_thumbs"
            self.cache_dir.mkdir(parents=True, exist_ok=True)

        self._ram_cache: OrderedDict[str, QPixmap] = OrderedDict()
        self._in_flight: Set[str] = set()
        self._lock = threading.Lock()

        self._pool = QThreadPool.globalInstance()
        self._signals = _ThumbWorkerSignals()
        self._signals.loaded.connect(self._on_image_loaded)

    def get(self, path: Path) -> Optional[QPixmap]:
        """Return cached QPixmap immediately if available, else queue async load and return None."""
        key = str(path)
        pix = self._ram_cache.get(key)
        if pix is not None:
            self._ram_cache.move_to_end(key)
            return pix

        with self._lock:
            if key in self._in_flight:
                return None
            self._in_flight.add(key)

        worker = _ThumbRunnable(path, self.thumb_size, self.cache_dir, self._signals)
        self._pool.start(worker)
        return None

    def _on_image_loaded(self, key: str, qimg: QImage) -> None:
        with self._lock:
            self._in_flight.discard(key)

        pix = QPixmap.fromImage(qimg)
        if pix.isNull():
            return

        self._ram_cache[key] = pix
        self._ram_cache.move_to_end(key)
        while len(self._ram_cache) > self.max_memory_items:
            self._ram_cache.popitem(last=False)

        self.thumbnail_ready.emit(key)

    def clear_memory(self) -> None:
        """Clear L1 RAM cache (disk cache remains intact)."""
        self._ram_cache.clear()
        with self._lock:
            self._in_flight.clear()
