"""Smoke-test the local Japanese Parakeet model using NeMo on ROCm."""
import os
import time

os.environ.setdefault("GPU_MAX_HW_QUEUES", "1")

import nemo.collections.asr as nemo_asr
import torch

MODEL = "bench/models/parakeet-ja/parakeet-tdt_ctc-0.6b-ja.nemo"
FILES = ["bench/audio/human_river.wav", "bench/audio/long3.wav"]

if not torch.cuda.is_available():
    raise SystemExit("ROCm GPU is unavailable")
print("GPU:", torch.cuda.get_device_name(0), flush=True)
start = time.perf_counter()
model = nemo_asr.models.ASRModel.restore_from(MODEL, map_location="cuda")
model.eval()
print(f"Model load: {time.perf_counter() - start:.2f}s", flush=True)
for path in FILES:
    start = time.perf_counter()
    result = model.transcribe([path], batch_size=1, num_workers=0)
    torch.cuda.synchronize()
    print(f"{path}: {time.perf_counter() - start:.3f}s: {result[0].text}", flush=True)
