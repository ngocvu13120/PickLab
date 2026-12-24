#!/usr/bin/env bash
set -euo pipefail

python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
python3 scripts/download_models.py
pyinstaller --clean --noconfirm packaging/picklab.spec

# Optional: Package PickLab.app into a distributable .dmg
if command -v hdiutil >/dev/null 2>&1; then
  rm -f dist/PickLab-macOS.dmg
  hdiutil create -volname "PickLab" -srcfolder dist/PickLab.app -ov -format UDZO dist/PickLab-macOS.dmg
  echo "Build macOS hoàn tất: dist/PickLab.app và dist/PickLab-macOS.dmg"
else
  echo "Build macOS hoàn tất: dist/PickLab.app"
fi
