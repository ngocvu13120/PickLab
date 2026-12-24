#!/usr/bin/env bash
set -euo pipefail

echo "===================================================================="
echo "  PickLab v1.0 - Automated macOS Standalone Build (.app, .dmg, .zip)"
echo "===================================================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [ ! -x ".venv_build/bin/python3" ]; then
  echo "[1/6] Creating isolated build virtual environment (.venv_build)..."
  python3 -m venv .venv_build
fi

source .venv_build/bin/activate

echo "[2/6] Installing clean production dependencies (requirements_build.txt)..."
python3 -m pip install --upgrade pip
pip install -r requirements_build.txt

echo "[3/6] Generating PickLab icons and preparing offline AI models..."
python3 scripts/generate_icons.py
python3 scripts/prepare_models.py

echo "[4/6] Building standalone macOS PickLab.app with PyInstaller..."
pyinstaller --clean --noconfirm PickLab.spec

echo "[5/6] Applying ad-hoc code signature (required on Apple Silicon M1/M2/M3/M4)..."
codesign --deep --force --sign - "dist/PickLab.app"

mkdir -p release

echo "[6/6] Packaging PickLab_ver1.0.2_macOS.dmg (with Applications shortcut) & .zip..."
DMG_STAGING="build/dmg_staging"
rm -rf "$DMG_STAGING"
mkdir -p "$DMG_STAGING"
cp -R "dist/PickLab.app" "$DMG_STAGING/PickLab.app"
ln -s /Applications "$DMG_STAGING/Applications"

rm -f "release/PickLab_ver1.0.2_macOS.dmg"
hdiutil create \
  -volname "PickLab ver1.0.2" \
  -srcfolder "$DMG_STAGING" \
  -ov \
  -format UDZO \
  "release/PickLab_ver1.0.2_macOS.dmg"

rm -f "release/PickLab_ver1.0.2_macOS.zip"
ditto -c -k --sequesterRsrc --keepParent "dist/PickLab.app" "release/PickLab_ver1.0.2_macOS.zip"

echo ""
echo "===================================================================="
echo "  BUILD SUCCESSFUL! Output files in ./release/"
echo "  - release/PickLab_ver1.0.2_macOS.dmg"
echo "  - release/PickLab_ver1.0.2_macOS.zip"
echo "===================================================================="
