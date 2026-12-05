"""Japanese Parakeet TDT speech recognition using the existing NeMo runtime."""
from __future__ import annotations

import os
from pathlib import Path
import threading

from .audio import decode_to_16k_mono
from .base import STTBackend
from .nemo import _hyp_text

MODEL = os.getenv("PARAKEET_MODEL", str(Path(__file__).resolve().parents[2] / "bench/models/parakeet-ja-dialogue/parakeet-tdt_ctc-0.6b-ja-dialogue.nemo"))
DEVICE = os.getenv("PARAKEET_DEVICE", "cuda")


class ParakeetBackend(STTBackend):
    name = "parakeet"

    def __init__(self):
        self._model = None
        self._lock = threading.RLock()

    def load(self):
        with self._lock:
            if self._model is not None:
                return
            import nemo.collections.asr as nemo_asr
            import numpy as np

            model = nemo_asr.models.ASRModel.restore_from(MODEL, map_location=DEVICE)
            model.eval()
            self._model = model
            try:
                self._infer(np.zeros(16000, dtype=np.float32))
            except Exception:
                self._model = None
                raise

    def _infer(self, audio):
        import torch

        with self._lock, torch.inference_mode():
            signal = torch.from_numpy(audio).unsqueeze(0).to(DEVICE)
            length = torch.tensor([len(audio)], dtype=torch.long, device=DEVICE)
            encoded, encoded_len = self._model.forward(input_signal=signal, input_signal_length=length)
            return _hyp_text(self._model.decoding.rnnt_decoder_predictions_tensor(encoded, encoded_len))

    def transcribe_path(self, path):
        self.load()
        audio = decode_to_16k_mono(path, pad_tail=False)
        return self._infer(audio) if len(audio) else ""

    def info(self):
        return {"model": MODEL, "language": "ja", "device": DEVICE,
                "loaded": self._model is not None, "supports_streaming": False}
