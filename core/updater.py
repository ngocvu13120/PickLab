"""Cross-platform Auto-Updater via GitHub Releases API (Windows Inno Setup & macOS DMG/ZIP)."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

from core.version import APP_VERSION, GITHUB_LATEST_API_URL, GITHUB_RELEASES_URL

DownloadProgressCB = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


@dataclass
class ReleaseInfo:
    version: str
    tag_name: str
    title: str
    release_notes: str
    html_url: str
    asset_name: str = ""
    asset_url: str = ""
    asset_size: int = 0
    is_newer: bool = False


def parse_semver(version_str: str) -> Tuple[int, int, int]:
    """Parse version strings like 'v1.1.0', '1.0.2', 'PickLab_ver1.0.2' into (major, minor, patch)."""
    m = re.search(r"(\d+)\.(\d+)(?:\.(\d+))?", version_str or "")
    if not m:
        return (0, 0, 0)
    return (int(m.group(1)), int(m.group(2)), int(m.group(3) or 0))


def is_newer_version(remote_ver: str, current_ver: str = APP_VERSION) -> bool:
    return parse_semver(remote_ver) > parse_semver(current_ver)


def _pick_os_asset(assets: list) -> Tuple[str, str, int]:
    """Select the best installer asset for the current OS (Windows Setup.exe/.zip, macOS .dmg/.zip)."""
    if not assets:
        return "", "", 0

    def _find(pred) -> Optional[dict]:
        for a in assets:
            name = str(a.get("name", "")).lower()
            if pred(name):
                return a
        return None

    chosen = None
    if sys.platform == "win32":
        chosen = (
            _find(lambda n: "setup" in n and n.endswith(".exe"))
            or _find(lambda n: "windows" in n and "portable" not in n and n.endswith(".zip"))
            or _find(lambda n: "windows" in n and n.endswith(".zip"))
            or _find(lambda n: n.endswith(".exe"))
        )
    elif sys.platform == "darwin":
        chosen = (
            _find(lambda n: n.endswith(".dmg"))
            or _find(lambda n: ("macos" in n or "mac" in n) and n.endswith(".zip"))
        )
    else:
        chosen = _find(lambda n: "linux" in n)

    if not chosen:
        return "", "", 0
    return (
        str(chosen.get("name", "")),
        str(chosen.get("browser_download_url", "")),
        int(chosen.get("size", 0) or 0),
    )


def check_for_updates(timeout: int = 12) -> ReleaseInfo:
    """Query GitHub Releases API for the latest version and compare via SemVer."""
    req = urllib.request.Request(
        GITHUB_LATEST_API_URL,
        headers={
            "User-Agent": f"PickLab-Updater/{APP_VERSION}",
            "Accept": "application/vnd.github+json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            raise RuntimeError("GitHub API tạm giới hạn lượt truy cập (Rate Limit). Hãy thử lại sau ít phút.") from exc
        if exc.code == 404:
            raise RuntimeError("Chưa có bản phát hành (Release) nào trên GitHub.") from exc
        raise RuntimeError(f"Lỗi máy chủ GitHub (HTTP {exc.code}).") from exc
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"Không thể kết nối GitHub để kiểm tra cập nhật: {exc}") from exc

    tag_name = str(data.get("tag_name") or "").strip()
    clean_ver = tag_name.lstrip("vV")
    title = str(data.get("name") or f"PickLab {tag_name}")
    notes = str(data.get("body") or "").strip()
    html_url = str(data.get("html_url") or GITHUB_RELEASES_URL)
    asset_name, asset_url, asset_size = _pick_os_asset(data.get("assets") or [])

    return ReleaseInfo(
        version=clean_ver or tag_name,
        tag_name=tag_name,
        title=title,
        release_notes=notes,
        html_url=html_url,
        asset_name=asset_name,
        asset_url=asset_url,
        asset_size=asset_size,
        is_newer=is_newer_version(clean_ver or tag_name, APP_VERSION),
    )


def download_update_asset(
    release: ReleaseInfo,
    progress_cb: Optional[DownloadProgressCB] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Path:
    """Download the selected OS installer/archive into the OS temp directory with progress & Cancel."""
    if not release.asset_url or not release.asset_name:
        raise ValueError("Bản phát hành không có file cài đặt tương thích với hệ điều hành này.")

    dl_dir = Path(tempfile.gettempdir()) / "picklab_updates"
    dl_dir.mkdir(parents=True, exist_ok=True)
    target = dl_dir / release.asset_name
    tmp = dl_dir / (release.asset_name + ".part")

    req = urllib.request.Request(
        release.asset_url,
        headers={"User-Agent": f"PickLab-Updater/{APP_VERSION}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        total_bytes = int(resp.headers.get("Content-Length") or release.asset_size or 0)
        downloaded = 0
        chunk_size = 128 * 1024

        with tmp.open("wb") as out:
            while True:
                if cancel_check and cancel_check():
                    tmp.unlink(missing_ok=True)
                    raise InterruptedError("Đã hủy tải bản cập nhật.")
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    done_mb = downloaded / (1024 * 1024)
                    tot_mb = total_bytes / (1024 * 1024) if total_bytes > 0 else 0
                    label = (
                        f"{release.asset_name} ({done_mb:.1f} / {tot_mb:.1f} MB)"
                        if tot_mb > 0
                        else f"{release.asset_name} ({done_mb:.1f} MB)"
                    )
                    progress_cb(downloaded // 1024, max(1, total_bytes // 1024), label)

    tmp.replace(target)
    return target


def launch_installer(downloaded_path: Path) -> bool:
    """
    Launch the downloaded installer natively on Windows or macOS.
    Returns True if PickLab should exit immediately so the installer can overwrite cleanly.
    """
    p = Path(downloaded_path)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy file cập nhật: {p}")

    if sys.platform == "win32":
        if p.suffix.lower() == ".exe":
            # Launch Inno Setup installer with /CLOSEAPPLICATIONS (Windows triggers UAC automatically)
            import ctypes

            rc = ctypes.windll.shell32.ShellExecuteW(
                None, "open", str(p), "/CLOSEAPPLICATIONS", str(p.parent), 1
            )
            if rc <= 32:
                subprocess.Popen([str(p), "/CLOSEAPPLICATIONS"], close_fds=True)
            return True
        if p.suffix.lower() == ".zip":
            # Extract ZIP and if it contains *Setup*.exe, launch it automatically
            import zipfile

            extract_dir = p.parent / p.stem
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(extract_dir)
            setup_exes = list(extract_dir.rglob("*Setup*.exe"))
            if setup_exes:
                return launch_installer(setup_exes[0])
            os.startfile(str(extract_dir))  # type: ignore[attr-defined]
            return False
        os.startfile(str(p))  # type: ignore[attr-defined]
        return False

    if sys.platform == "darwin":
        if p.suffix.lower() == ".dmg":
            # Mount DMG and open it cleanly; if /Applications/PickLab.app exists, offer admin overwrite script
            subprocess.Popen(["open", str(p)])
            return False
        if p.suffix.lower() == ".zip":
            subprocess.Popen(["open", str(p)])
            return False
        subprocess.Popen(["open", str(p)])
        return False

    subprocess.Popen(["xdg-open", str(p)])
    return False
