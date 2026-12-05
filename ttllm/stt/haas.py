"""Haas Japanese ASR using the isolated ROCm-compatible FLA runtime."""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from .audio import decode_to_16k_mono
from .base import STTBackend

ROOT = Path(__file__).resolve().parents[2]
MODEL = os.getenv("HAAS_MODEL", str(ROOT / "bench/models/haas-ja/Haas-ja-v1.0.nemo"))
DEVICE = os.getenv("HAAS_DEVICE", "cuda")
SOURCE = Path(os.getenv("HAAS_SOURCE", str(ROOT / "bench/haas-rocm/src")))
DEPS = Path(os.getenv("HAAS_DEPS", str(ROOT / "bench/haas-deps")))


class HaasBackend(STTBackend):
    name = "haas"

    def __init__(self):
        self._model = None
        self._lock = threading.RLock()

    def load(self):
        with self._lock:
            if self._model is not None:
                return
            for path in (SOURCE, DEPS):
                if not path.is_dir():
                    raise RuntimeError(f"Haas dependency directory not found: {path}")
                if str(path) not in sys.path:
                    sys.path.insert(0, str(path))
            import haas_asr
            import numpy as np

            self._model = haas_asr.load_model(MODEL, device=DEVICE)
            try:
                self._infer(np.zeros(16000, dtype=np.float32))
            except Exception:
                self._model = None
                raise

    def _infer(self, audio):
        with self._lock:
            result = self._model.transcribe([audio], batch_size=1, verbose=False)
            return result[0].text.strip()

    def transcribe_path(self, path):
        self.load()
        audio = decode_to_16k_mono(path, pad_tail=False)
        return self._infer(audio) if len(audio) else ""

    def info(self):
        return {"model": MODEL, "language": "ja", "device": DEVICE,
                "loaded": self._model is not None, "supports_streaming": False}
