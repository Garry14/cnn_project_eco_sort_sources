"""Inferensi EcoSort di sisi server.

Preprocessing HARUS sama dengan training (sources/training/02_train.py) dan frontend
(space/ecosort.js): koreksi orientasi EXIF, potong persegi dari tengah, resize 224x224
(bilinear, PIL), normalisasi ImageNet.
"""
import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Batas piksel melindungi dari "decompression bomb" (gambar kecil di file, raksasa di memori).
Image.MAX_IMAGE_PIXELS = 50_000_000


class ImageError(ValueError):
    """Berkas tidak bisa dibaca sebagai gambar."""


class Engine:
    def __init__(self, model_dir: Path, threads: int = 2):
        self.model_dir = Path(model_dir)
        self.manifest = json.loads((self.model_dir / "manifest.json").read_text(encoding="utf-8"))
        model_path = self.model_dir / "model.onnx"
        self.session = None
        if model_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            self.session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

    @property
    def ready(self) -> bool:
        return self.session is not None

    def preprocess(self, raw: bytes) -> np.ndarray:
        size = self.manifest["input_size"]
        try:
            img = Image.open(io.BytesIO(raw))
            img = ImageOps.exif_transpose(img).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as e:
            raise ImageError(str(e)) from e
        w, h = img.size
        s = min(w, h)
        # sama dengan torchvision.transforms.functional.center_crop(img, min(w, h))
        left = int(round((w - s) / 2.0))
        top = int(round((h - s) / 2.0))
        img = img.crop((left, top, left + s, top + s)).resize((size, size), Image.BILINEAR)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
        return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)

    def logits(self, x: np.ndarray) -> np.ndarray:
        name = self.session.get_inputs()[0].name
        return self.session.run(None, {name: x})[0][0].astype(np.float32)

    def decide(self, logits: np.ndarray, latency_ms: int = 0) -> dict:
        """Bentuk hasil sama dengan decide() di space/ecosort.js dan kontrak di PRD."""
        mf = self.manifest
        e = np.exp(logits - logits.max())
        probs = e / e.sum()
        order = np.argsort(probs)[::-1]
        top = int(order[0])
        label = mf["classes"][top]
        confidence = float(probs[top])
        uncertain = confidence < mf["threshold"]
        return {
            "label": label,
            "confidence": round(confidence, 4),
            "uncertain": uncertain,
            "bin": None if uncertain else {"id": label, **mf["bins"][label]},
            "top3": [
                {"label": mf["classes"][int(i)], "confidence": round(float(probs[i]), 4)}
                for i in order[:3]
            ],
            "model_version": mf["model_version"],
            "latency_ms": latency_ms,
            "source": "server",
        }

    def predict(self, raw: bytes) -> dict:
        x = self.preprocess(raw)
        t0 = time.perf_counter()
        lg = self.logits(x)
        return self.decide(lg, int((time.perf_counter() - t0) * 1000))
