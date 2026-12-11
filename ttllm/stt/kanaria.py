"""Kanaria v1.0 inference using the official ONNX transducer exports."""

from __future__ import annotations

import os
from pathlib import Path
from threading import Lock

import numpy as np

from .audio import SAMPLE_RATE, decode_to_16k_mono
from .base import STTBackend, logger
from .kanaria_gpu import MAX_FRAMES, KanariaGpuEncoder

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "bench/models/kanaria/onnx/v1_0"


class KanariaBackend(STTBackend):
    name = "kanaria"

    def __init__(self):
        self._model_dir = Path(os.getenv("KANARIA_MODEL_DIR", str(MODEL_DIR)))
        self._model = None
        self._gpu_encoder = None
        self._device = os.getenv("KANARIA_DEVICE", "gpu").lower()
        if self._device not in ("gpu", "cpu"):
            raise ValueError("KANARIA_DEVICE must be gpu or cpu")
        self._gpu_error = None
        self._load_lock = Lock()

    def load(self):
        with self._load_lock:
            if self._model is not None:
                return

            import kaldi_native_fbank as knf
            import onnxruntime as ort

            options = knf.FbankOptions()
            options.frame_opts.samp_freq = SAMPLE_RATE
            options.frame_opts.frame_length_ms = 25
            options.frame_opts.frame_shift_ms = 10
            options.frame_opts.dither = 0
            options.frame_opts.snip_edges = False
            options.frame_opts.window_type = "povey"
            options.frame_opts.preemph_coeff = 0.97
            options.mel_opts.num_bins = 80
            options.mel_opts.low_freq = 20
            options.mel_opts.high_freq = 7600

            model_files = ("encoder.q8.onnx", "decoder.onnx", "joiner.onnx", "tokens.txt")
            for file in model_files:
                if not (self._model_dir / file).is_file():
                    raise FileNotFoundError(f"Kanaria model file missing: {self._model_dir / file}")

            sessions = []
            for file, threads in zip(model_files[:3], (4, 1, 1)):
                session_options = ort.SessionOptions()
                session_options.intra_op_num_threads = threads
                sessions.append(ort.InferenceSession(
                    str(self._model_dir / file), session_options, providers=["CPUExecutionProvider"]
                ))

            tokens = {}
            for line in (self._model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines():
                token, index = line.rsplit(" ", 1)
                tokens[int(index)] = token

            if self._device == "gpu":
                try:
                    self._gpu_encoder = KanariaGpuEncoder(self._model_dir)
                except Exception as exc:
                    self._gpu_error = str(exc)
                    logger.warning("Kanaria GPU unavailable, using CPU: %s", exc)

            self._model = (*sessions, tokens, options)

    def transcribe_path(self, path: str) -> str:
        self.load()
        audio = decode_to_16k_mono(path, pad_tail=False)
        if (len(audio) + 80) // 160 < 9:
            return ""

        # The official export accepts at most 60 seconds per utterance.
        max_samples = 60 * SAMPLE_RATE
        num_segments = (len(audio) + max_samples - 1) // max_samples
        return "".join(self._recognize(segment) for segment in np.array_split(audio, num_segments))

    def _recognize(self, audio: np.ndarray) -> str:
        import kaldi_native_fbank as knf

        encoder, decoder, joiner, tokens, options = self._model
        fbank = knf.OnlineFbank(options)
        fbank.accept_waveform(SAMPLE_RATE, audio.tolist())
        fbank.input_finished()
        features = np.asarray(
            [fbank.get_frame(i) for i in range(fbank.num_frames_ready)], dtype=np.float32
        )

        gpu_encoder = self._gpu_encoder
        if gpu_encoder is not None and len(features) <= MAX_FRAMES:
            try:
                frames, lengths = gpu_encoder.run(features)
            except Exception as exc:
                self._gpu_error = str(exc)
                self._gpu_encoder = None
                gpu_encoder = None
                logger.warning("Kanaria GPU inference failed, using CPU: %s", exc)
        if gpu_encoder is None or len(features) > MAX_FRAMES:
            frames, lengths = encoder.run(
                ["encoder_out", "encoder_out_lens"],
                {"x": features[None], "x_lens": np.array([len(features)], dtype=np.int64)},
            )
        # The official Kanaria decoder uses -1 for padding and 0 for blank.
        context = np.array([[-1, 0]], dtype=np.int64)
        decoder_out = decoder.run(["decoder_out"], {"y": context})[0]
        transcript = []
        for frame in frames[0, :int(lengths[0])]:
            logits = joiner.run(
                ["logit"], {"encoder_out": frame[None], "decoder_out": decoder_out}
            )[0]
            token = int(logits.argmax())
            if token:
                transcript.append(tokens[token])
                context[0] = [context[0, 1], token]
                decoder_out = decoder.run(["decoder_out"], {"y": context})[0]

        return "".join(transcript).replace("▁", " ").strip()

    def info(self) -> dict:
        return {
            "model": "Parakeet-Inc/kanaria@v1.0",
            "language": "ja",
            "device": "gpu" if self._gpu_encoder is not None else "cpu",
            "requested_device": self._device,
            "gpu_max_frames": MAX_FRAMES,
            "gpu_error": self._gpu_error,
            "loaded": self._model is not None,
            "supports_streaming": self.supports_streaming,
        }
