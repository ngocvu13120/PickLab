# -*- mode: python ; coding: utf-8 -*-
"""
PickLab v1.0 — Cross-Platform PyInstaller Spec (Windows .exe & macOS .app)
Uses --onedir mode for instant startup and minimal antivirus false positives.
"""

import sys
from pathlib import Path
from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

block_cipher = None
is_mac = sys.platform == "darwin"
is_win = sys.platform == "win32"

project_root = Path(SPECPATH).resolve()
assets_dir = project_root / "assets"

icon_path = assets_dir / ("icon.icns" if is_mac else "icon.ico")
icon_arg = str(icon_path) if icon_path.exists() else None

# ------------------------------------------------------------------
# 1. Data files (assets/icons, assets/models, open_clip vocab .gz, mediapipe, pyiqa)
# ------------------------------------------------------------------
datas = []
if assets_dir.exists():
    for f in assets_dir.rglob("*"):
        if f.is_file():
            rel_parent = f.parent.relative_to(project_root)
            datas.append((str(f), str(rel_parent)))

for pkg in ("mediapipe", "open_clip", "pyiqa", "onnxruntime", "timm"):
    try:
        datas += collect_data_files(pkg, include_py_files=False)
    except Exception:
        pass

# ------------------------------------------------------------------
# 2. Native dynamic libraries (libraw for rawpy, mediapipe, onnxruntime, cv2)
# ------------------------------------------------------------------
binaries = []
for pkg in ("rawpy", "mediapipe", "onnxruntime", "cv2"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

# ------------------------------------------------------------------
# 3. Hidden imports
# ------------------------------------------------------------------
hiddenimports = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtSvg",
    "PIL",
    "PIL.Image",
    "PIL.ImageOps",
    "cv2",
    "numpy",
    "scipy",
    "scipy.ndimage",
    "scipy.special",
    "mediapipe",
    "mediapipe.tasks",
    "mediapipe.tasks.python",
    "mediapipe.tasks.python.vision",
    "onnxruntime",
    "rawpy",
    "send2trash",
    "platformdirs",
    "torch",
    "torchvision",
    "open_clip",
    "pyiqa",
]

for pkg in ("open_clip", "mediapipe.tasks"):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

# ------------------------------------------------------------------
# 4. Excludes (remove unused dev/LLM/VLM bloat to shrink installer)
# ------------------------------------------------------------------
excludes = [
    "tkinter",
    "_tkinter",
    "matplotlib",
    "pytest",
    "IPython",
    "jupyter",
    "notebook",
    "ollama",
    "google.genai",
    "google.generativeai",
    "gradio",
    "tensorboard",
    "core.vlm_verifier",
]

a = Analysis(
    [str(project_root / "main.py")],
    pathex=[str(project_root)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,  # --onedir mode
    name="PickLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,              # Disable UPX to reduce AV false positives & macOS signing issues
    console=False,          # No black terminal window; friendly Qt crash handler in main.py
    disable_windowed_traceback=False,
    argv_emulation=is_mac,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=icon_arg,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="PickLab",
)

# ------------------------------------------------------------------
# 5. macOS .app Bundle with full Info.plist & TCC permission descriptions
# ------------------------------------------------------------------
if is_mac:
    app = BUNDLE(
        coll,
        name="PickLab.app",
        icon=icon_arg,
        bundle_identifier="com.picklab.desktop",
        info_plist={
            "CFBundleName": "PickLab",
            "CFBundleDisplayName": "PickLab",
            "CFBundleShortVersionString": "1.0.0",
            "CFBundleVersion": "1.0.0",
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "12.0",
            "NSDesktopFolderUsageDescription": "PickLab cần quyền truy cập Desktop để đọc và lọc ảnh JPEG/RAW.",
            "NSDocumentsFolderUsageDescription": "PickLab cần quyền truy cập Documents để đọc và lọc ảnh JPEG/RAW.",
            "NSDownloadsFolderUsageDescription": "PickLab cần quyền truy cập Downloads để đọc và lọc ảnh JPEG/RAW.",
            "NSRemovableVolumesUsageDescription": "PickLab cần quyền truy cập thẻ nhớ và ổ cứng ngoài để nhập ảnh.",
            "NSAppleEventsUsageDescription": "PickLab cần quyền Finder để chuyển ảnh hỏng vào Thùng rác (Trash) an toàn.",
        },
    )
