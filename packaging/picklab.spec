# -*- mode: python ; coding: utf-8 -*-
"""Cross-platform PyInstaller spec for PickLab (.exe on Windows, .app on macOS)."""

import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files

block_cipher = None
project_root = Path(SPECPATH).parent

# Bundle pre-downloaded models (if ./models exists), config.json, and MediaPipe runtime data files
datas = []
models_dir = project_root / "models"
if models_dir.exists():
    for f in models_dir.iterdir():
        if f.is_file():
            datas.append((str(f), "models"))

cfg_file = project_root / "config.json"
if cfg_file.exists():
    datas.append((str(cfg_file), "."))

for pkg in ("mediapipe", "onnxruntime", "open_clip", "pyiqa"):
    try:
        datas += collect_data_files(pkg)
    except Exception:
        pass

a = Analysis(
    [str(project_root / "main.py")],
    pathex=[str(project_root)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "PySide6.QtCore",
        "PySide6.QtGui",
        "PySide6.QtWidgets",
        "cv2",
        "mediapipe",
        "onnxruntime",
        "rawpy",
        "torch",
        "torchvision",
        "open_clip",
        "pyiqa",
        "send2trash",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "pytest"],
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
    exclude_binaries=True,
    name="PickLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=(sys.platform == "darwin"),
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="PickLab",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="PickLab.app",
        icon=None,
        bundle_identifier="com.picklab.photoculling",
        info_plist={
            "CFBundleDisplayName": "PickLab",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
            # macOS TCC permission descriptions for accessing user photo folders & Trash
            "NSDesktopFolderUsageDescription": "PickLab cần quyền truy cập Desktop để đọc và lọc ảnh JPEG.",
            "NSDocumentsFolderUsageDescription": "PickLab cần quyền truy cập Documents để đọc và lọc ảnh JPEG.",
            "NSDownloadsFolderUsageDescription": "PickLab cần quyền truy cập Downloads để đọc và lọc ảnh JPEG.",
            "NSRemovableVolumesUsageDescription": "PickLab cần quyền truy cập thẻ nhớ/ổ cứng ngoài để nhập ảnh JPEG.",
            "NSAppleEventsUsageDescription": "PickLab sử dụng hệ thống Finder để chuyển ảnh vào Thùng rác (Trash) an toàn.",
        },
    )
