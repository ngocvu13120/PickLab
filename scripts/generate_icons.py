"""Generate crisp cross-platform PickLab application icons (PNG, Windows ICO, macOS ICNS) using Pillow."""

from __future__ import annotations

import io
import math
import struct
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = ROOT / "assets"


def _draw_picklab_icon(size: int = 1024) -> Image.Image:
    """Render a modern dark photography lens + golden star PickLab icon."""
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    pad = int(size * 0.06)
    radius = int(size * 0.22)
    # Dark slate rounded background
    draw.rounded_rectangle(
        [pad, pad, size - pad, size - pad],
        radius=radius,
        fill=(22, 25, 34, 255),
        outline=(59, 130, 246, 255),
        width=max(2, int(size * 0.02)),
    )

    cx, cy = size // 2, size // 2
    # Outer metallic lens ring
    r_outer = int(size * 0.31)
    draw.ellipse(
        [cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer],
        fill=(32, 38, 52, 255),
        outline=(96, 165, 250, 255),
        width=max(2, int(size * 0.025)),
    )

    # Inner deep glass lens
    r_inner = int(size * 0.21)
    draw.ellipse(
        [cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner],
        fill=(15, 23, 42, 255),
        outline=(56, 189, 248, 220),
        width=max(2, int(size * 0.014)),
    )

    # Subtle lens flare highlight
    r_flare = int(size * 0.055)
    fx, fy = cx - int(size * 0.085), cy - int(size * 0.085)
    draw.ellipse(
        [fx - r_flare, fy - r_flare, fx + r_flare, fy + r_flare],
        fill=(186, 230, 253, 190),
    )

    # Golden 4-point AI spark / pick star in bottom-right corner of lens
    sx, sy = cx + int(size * 0.22), cy + int(size * 0.20)
    r_star = int(size * 0.13)
    r_mid = int(size * 0.042)
    star_pts = []
    for i in range(8):
        ang = math.radians(i * 45 - 90)
        r = r_star if i % 2 == 0 else r_mid
        star_pts.append((sx + r * math.cos(ang), sy + r * math.sin(ang)))
    draw.polygon(star_pts, fill=(250, 204, 21, 255))

    return img


def _write_icns(base_img: Image.Image, out_path: Path) -> None:
    """Write a valid macOS .icns file with PNG-encoded icon blocks (works on both Windows & macOS)."""
    # Standard macOS PNG-based ICNS OSTypes
    specs = [
        (b"ic07", 128),
        (b"ic08", 256),
        (b"ic09", 512),
        (b"ic10", 1024),
    ]
    blocks = bytearray()
    for ostype, px in specs:
        resized = base_img.resize((px, px), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        resized.save(buf, format="PNG")
        png_bytes = buf.getvalue()
        blocks += ostype + struct.pack(">I", 8 + len(png_bytes)) + png_bytes

    total_len = 8 + len(blocks)
    header = b"icns" + struct.pack(">I", total_len)
    out_path.write_bytes(header + bytes(blocks))


def main() -> int:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    base = _draw_picklab_icon(1024)

    png_path = ASSETS_DIR / "icon.png"
    ico_path = ASSETS_DIR / "icon.ico"
    icns_path = ASSETS_DIR / "icon.icns"

    base.save(png_path, format="PNG")
    base.save(
        ico_path,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )
    _write_icns(base, icns_path)

    print(f"[OK] Generated icons:\n  - {png_path}\n  - {ico_path}\n  - {icns_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
