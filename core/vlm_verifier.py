"""
Optional Vision AI (VLM) Shortlist Verifier for PickLab.

Allows the user to optionally double-check the shortlist of top Bad or Best photos using:
- Gemini API (REST API with user's Gemini API key, e.g. gemini-2.5-flash)
- Local Ollama VLM (e.g. qwen2.5vl, llava, gemma3 running on http://localhost:11434)
"""

from __future__ import annotations

import base64
import io
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

from PIL import Image, ImageOps

ProgressCallback = Callable[[int, int, str], None]
CancelCheck = Callable[[], bool]


@dataclass
class VLMVerdict:
    file_path: Path
    is_bad: bool = False
    eye_issue: str = ""
    blur_issue: bool = False
    aesthetic_rating: float = 5.0
    note: str = ""
    error: Optional[str] = None


def _encode_jpeg_b64(path: Path, max_dim: int = 1024) -> str:
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        if max(img.size) > max_dim:
            img.thumbnail((max_dim, max_dim), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return base64.b64encode(buf.getvalue()).decode("ascii")


_VLM_PROMPT = (
    "You are a professional photo culling assistant. Inspect this photograph carefully for:\n"
    "1. Eyes of main subject(s): closed, half-closed/drowsy, sidelong/weird eye roll, or staring wide eyes.\n"
    "2. Focus & Motion Blur: is the main subject's face/eyes out of focus or motion-blurred? (Ignore intentional background bokeh).\n"
    "3. Awkward expression: mid-speech, grimace, crooked mouth.\n"
    "4. Overall artistic & technical quality (0 to 10).\n"
    "Respond ONLY with valid JSON: "
    '{"is_bad": true/false, "eye_issue": "none|closed|sidelong|wide|awkward", '
    '"blur_issue": true/false, "aesthetic_rating": 0-10, "note": "short reason"}'
)


def _parse_json_response(text: str, path: Path) -> VLMVerdict:
    cleaned = text.strip()
    if "```" in cleaned:
        parts = cleaned.split("```")
        for p in parts:
            p = p.strip()
            if p.startswith("json"):
                p = p[4:].strip()
            if p.startswith("{"):
                cleaned = p
                break
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1:
        cleaned = cleaned[start:end + 1]
    data = json.loads(cleaned)
    return VLMVerdict(
        file_path=path,
        is_bad=bool(data.get("is_bad", False)),
        eye_issue=str(data.get("eye_issue", "none")),
        blur_issue=bool(data.get("blur_issue", False)),
        aesthetic_rating=float(data.get("aesthetic_rating", 5.0)),
        note=str(data.get("note", "")),
    )


def verify_with_gemini(path: Path, api_key: str, model: str = "gemini-2.5-flash") -> VLMVerdict:
    b64 = _encode_jpeg_b64(path, max_dim=1024)
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": _VLM_PROMPT},
                    {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                ]
            }
        ],
        "generationConfig": {"temperature": 0.1},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=45) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    text = body["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_json_response(text, path)


def verify_with_ollama(
    path: Path,
    base_url: str = "http://localhost:11434",
    model: str = "qwen2.5vl",
) -> VLMVerdict:
    b64 = _encode_jpeg_b64(path, max_dim=1024)
    url = base_url.rstrip("/") + "/api/generate"
    payload = {
        "model": model,
        "prompt": _VLM_PROMPT,
        "images": [b64],
        "stream": False,
        "format": "json",
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=90) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    text = body.get("response", "{}")
    return _parse_json_response(text, path)


def verify_shortlist(
    paths: Sequence[Path],
    provider: str,
    api_key: str = "",
    ollama_url: str = "http://localhost:11434",
    model_name: str = "",
    progress_cb: Optional[ProgressCallback] = None,
    cancel_check: Optional[CancelCheck] = None,
) -> Dict[Path, VLMVerdict]:
    """Run Vision AI verification sequentially on a shortlist of photos."""
    verdicts: Dict[Path, VLMVerdict] = {}
    total = len(paths)
    for idx, p in enumerate(paths, start=1):
        if cancel_check and cancel_check():
            break
        try:
            if provider == "gemini":
                verdict = verify_with_gemini(p, api_key=api_key, model=model_name or "gemini-2.5-flash")
            else:
                verdict = verify_with_ollama(p, base_url=ollama_url, model=model_name or "qwen2.5vl")
        except Exception as exc:  # noqa: BLE001
            err_str = str(exc)
            verdict = VLMVerdict(file_path=p, error=err_str)
            verdicts[p] = verdict
            if progress_cb:
                progress_cb(idx, total, p.name)
            # Fail fast if service is unreachable, model not found (404), or auth invalid (401/403)
            if idx == 1 and any(
                k in err_str.lower()
                for k in ("refused", "errno", "winerror", "404", "401", "403", "not found")
            ):
                break
            continue
        verdicts[p] = verdict
        if progress_cb:
            progress_cb(idx, total, p.name)
    return verdicts
