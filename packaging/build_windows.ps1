# Build standalone Windows distribution (dist\PickLab\PickLab.exe) — runs on any Windows PC without Python
$ErrorActionPreference = "Stop"

python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts/download_models.py
pyinstaller --clean --noconfirm packaging/picklab.spec

Write-Host ""
Write-Host "Build Windows hoàn tất! Thư mục chạy độc lập nằm tại: dist\PickLab\PickLab.exe" -ForegroundColor Green
