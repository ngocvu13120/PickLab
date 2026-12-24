"""
Optional High-Accuracy Local AI Engines for PickLab:
1. OpenCLIP / SigLIP + LAION Aesthetic Predictor v2 + Zero-Shot Prompting
   (Expression check + Photography Aesthetic Semantic Bonus)
2. Perceptual No-Reference IQA (pyiqa MUSIQ / TOPIQ)

All heavy PyTorch models are lazily loaded and gracefully fall back to fast OpenCV/ONNX
if optional packages (`open_clip_torch`, `pyiqa`, `torch`) are not installed.
"""

from __future__ import annotations

import threading
import urllib.request
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image

from core.model_manager import get_models_dir
from core.paths import resource_path

try:
    import torch

    HAS_TORCH = True
except Exception:  # noqa: BLE001
    HAS_TORCH = False

try:
    import open_clip

    HAS_OPENCLIP = True
except Exception:  # noqa: BLE001
    HAS_OPENCLIP = False

try:
    import pyiqa

    HAS_PYIQA = True
except Exception:  # noqa: BLE001
    HAS_PYIQA = False


LAION_AESTHETIC_WEIGHTS_URL = (
    "https://github.com/LAION-AI/aesthetic-predictor/raw/main/sa_0_4_vit_b_32_linear.pth"
)


def _best_torch_device() -> str:
    if not HAS_TORCH:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _clamp(val: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, float(val)))


class ClipAestheticEngine:
    """
    Thread-safe local OpenCLIP (ViT-B-32) + LAION Aesthetic v2 Linear Predictor +
    Zero-Shot Expression & Photography Semantic Scorer.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False
        self._available = False
        self._device = _best_torch_device()
        self._model = None
        self._preprocess = None
        self._laion_head = None
        self._expr_text_feats = None
        self._photo_text_feats = None

    @property
    def is_installed(self) -> bool:
        return HAS_TORCH and HAS_OPENCLIP

    @property
    def is_available(self) -> bool:
        if not self._initialized:
            self._lazy_init()
        return self._available

    def _lazy_init(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            if not (HAS_TORCH and HAS_OPENCLIP):
                return
            try:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    "ViT-B-32", pretrained="laion2b_s34b_b79k", device=self._device
                )
                model.eval()
                tokenizer = open_clip.get_tokenizer("ViT-B-32")

                # Pre-encode Zero-Shot text prompts once
                expr_prompts = [
                    "natural confident facial expression, genuine smile, clear open eyes",
                    "awkward weird facial expression, mid-speech grimace, blinking, eyes half closed",
                ]
                photo_prompts = [
                    "professional photography, sharp focus on subject eyes, emotional moment, cinematic lighting, balanced composition",
                    "amateur snapshot, cluttered background, awkward pose, accidental blurry photo",
                ]

                with torch.no_grad():
                    t_expr = tokenizer(expr_prompts).to(self._device)
                    f_expr = model.encode_text(t_expr)
                    f_expr = f_expr / f_expr.norm(dim=-1, keepdim=True)

                    t_photo = tokenizer(photo_prompts).to(self._device)
                    f_photo = model.encode_text(t_photo)
                    f_photo = f_photo / f_photo.norm(dim=-1, keepdim=True)

                self._model = model
                self._preprocess = preprocess
                self._expr_text_feats = f_expr
                self._photo_text_feats = f_photo

                # Load optional LAION Aesthetic v2 linear head (~3 KB)
                self._load_laion_head()
                self._available = True
            except Exception:  # noqa: BLE001
                self._available = False

    def _load_laion_head(self) -> None:
        try:
            # Prefer pre-bundled offline weight inside assets/models/
            bundled_path = resource_path("assets/models/sa_0_4_vit_b_32_linear.pth")
            if bundled_path.exists() and bundled_path.stat().st_size > 512:
                weights_path = bundled_path
            else:
                models_dir = get_models_dir(create=True)
                weights_path = models_dir / "sa_0_4_vit_b_32_linear.pth"
                if not weights_path.exists():
                    try:
                        req = urllib.request.Request(
                            LAION_AESTHETIC_WEIGHTS_URL,
                            headers={"User-Agent": "PickLab-Desktop/1.0"},
                        )
                        with urllib.request.urlopen(req, timeout=15) as resp:
                            weights_path.write_bytes(resp.read())
                    except Exception:  # noqa: BLE001
                        return

            if weights_path.exists() and weights_path.stat().st_size > 512:
                state = torch.load(str(weights_path), map_location=self._device, weights_only=True)
                head = torch.nn.Linear(512, 1).to(self._device)
                head.load_state_dict(state)
                head.eval()
                self._laion_head = head
        except Exception:  # noqa: BLE001
            self._laion_head = None

    def score_image(self, rgb: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[np.ndarray]]:
        """
        Return (aesthetic_score_0_1, semantic_bonus_0_1, l2_normalized_embedding) for the full photo.
        Returns (None, None, None) if OpenCLIP is unavailable.
        """
        if not self.is_available:
            return None, None, None
        try:
            pil_img = Image.fromarray(rgb)
            tensor = self._preprocess(pil_img).unsqueeze(0).to(self._device)
            with self._lock, torch.no_grad():
                feat = self._model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)

                # Zero-shot photography semantic score (positive vs negative prompt)
                logits = (feat @ self._photo_text_feats.T) * 100.0
                probs = torch.softmax(logits, dim=-1)
                semantic_pos = float(probs[0, 0].item())

                # LAION Aesthetic v2 score (maps ~3.5..7.5 -> 0..1)
                if self._laion_head is not None:
                    raw_aes = float(self._laion_head(feat.float()).item())
                    laion_norm = _clamp((raw_aes - 3.5) / 4.0)
                else:
                    laion_norm = semantic_pos

                emb = feat.squeeze(0).detach().cpu().float().numpy()

            return laion_norm, semantic_pos, emb
        except Exception:  # noqa: BLE001
            return None, None, None

    def score_face_expression(self, face_rgb: np.ndarray) -> Optional[float]:
        """
        Zero-shot awkward expression probability (0.0 = natural/confident, 1.0 = awkward/weird).
        """
        if not self.is_available:
            return None
        try:
            pil_img = Image.fromarray(face_rgb)
            tensor = self._preprocess(pil_img).unsqueeze(0).to(self._device)
            with self._lock, torch.no_grad():
                feat = self._model.encode_image(tensor)
                feat = feat / feat.norm(dim=-1, keepdim=True)
                logits = (feat @ self._expr_text_feats.T) * 100.0
                probs = torch.softmax(logits, dim=-1)
                awkward_prob = float(probs[0, 1].item())
            return _clamp(awkward_prob)
        except Exception:  # noqa: BLE001
            return None


class PerceptualIQAEngine:
    """Thread-safe local No-Reference IQA engine using pyiqa (MUSIQ / TOPIQ) when installed."""

    def __init__(self, metric_name: str = "musiq") -> None:
        self._metric_name = metric_name
        self._lock = threading.Lock()
        self._initialized = False
        self._available = False
        self._device = _best_torch_device()
        self._metric = None

    @property
    def is_installed(self) -> bool:
        return HAS_TORCH and HAS_PYIQA

    @property
    def is_available(self) -> bool:
        if not self._initialized:
            self._lazy_init()
        return self._available

    def _lazy_init(self) -> None:
        with self._lock:
            if self._initialized:
                return
            self._initialized = True
            if not (HAS_TORCH and HAS_PYIQA):
                return
            try:
                self._metric = pyiqa.create_metric(self._metric_name, device=self._device)
                self._available = True
            except Exception:  # noqa: BLE001
                self._available = False

    def score_quality(self, rgb: np.ndarray) -> Optional[float]:
        """Return perceptual quality normalized to [0.0, 1.0]."""
        if not self.is_available:
            return None
        try:
            pil_img = Image.fromarray(rgb)
            if max(pil_img.size) > 512:
                pil_img.thumbnail((512, 512), Image.Resampling.BILINEAR)
            arr = np.asarray(pil_img, dtype=np.float32) / 255.0
            tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self._device)
            with self._lock, torch.no_grad():
                val = float(self._metric(tensor).item())
            # MUSIQ outputs ~20..85; TOPIQ outputs ~0..1
            if val > 1.5:
                return _clamp((val - 25.0) / 55.0)
            return _clamp(val)
        except Exception:  # noqa: BLE001
            return None
