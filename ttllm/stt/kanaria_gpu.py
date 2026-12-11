"""Compile and run the Kanaria FP32 encoder with system MIGraphX."""

from __future__ import annotations

import fcntl
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import numpy as np

from .base import logger

MAX_FRAMES = 600


def _expand_attention_bias(source: Path, destination: Path) -> None:
    import onnx
    from onnx import TensorProto, helper

    model = onnx.load(source)
    nodes = []
    for node in model.graph.node:
        if node.domain == "com.microsoft" and node.op_type == "MultiHeadAttention":
            if len(node.input) > 5 and node.input[5]:
                # ORT broadcasts the singleton head dimension. MIGraphX
                # requires the bias to have one entry per attention head.
                heads = next(attr.i for attr in node.attribute if attr.name == "num_heads")
                repeats = f"{node.name}_migraphx_repeats"
                expanded = f"{node.name}_migraphx_bias"
                model.graph.initializer.append(
                    helper.make_tensor(repeats, TensorProto.INT64, [4], [1, heads, 1, 1])
                )
                nodes.append(helper.make_node("Tile", [node.input[5], repeats], [expanded]))
                node.input[5] = expanded
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.save_model(model, destination)


class KanariaGpuEncoder:
    def __init__(self, model_dir: Path):
        import migraphx

        self._lock = Lock()
        source = model_dir / "encoder.onnx"
        stat = source.stat()
        machine_id = Path("/etc/machine-id").read_text().strip()
        identity = f"fp32-v1:{MAX_FRAMES}:{machine_id}:{migraphx.__version__}:{stat.st_size}:{stat.st_mtime_ns}"
        key = sha256(identity.encode()).hexdigest()[:16]
        cache = model_dir / f"encoder-migraphx-{key}.mxr"

        with (model_dir / ".migraphx.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cache.is_file():
                try:
                    self._program = migraphx.load(str(cache))
                    self._check()
                    return
                except Exception as exc:
                    logger.warning("Kanaria GPU cache could not be loaded: %s", exc)
            logger.info("Compiling Kanaria FP32 encoder for MIGraphX")
            with TemporaryDirectory(prefix=".kanaria-gpu-", dir=model_dir) as directory:
                patched = Path(directory) / "encoder.onnx"
                _expand_attention_bias(source, patched)
                self._program = migraphx.parse_onnx(
                    str(patched), map_input_dims={"x": [1, MAX_FRAMES, 80], "x_lens": [1]}
                )
                self._program.compile(
                    migraphx.get_target("gpu"), offload_copy=True,
                    compile_mode=migraphx.compile_modes.eager,
                )
                self._check()
                compiled = Path(directory) / "encoder.mxr"
                migraphx.save(self._program, str(compiled))
                compiled.replace(cache)
            logger.info("Kanaria FP32 GPU encoder ready")

    def _check(self) -> None:
        self.run(np.zeros((MAX_FRAMES, 80), dtype=np.float32))

    def run(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        length = len(features)
        padded = np.zeros((1, MAX_FRAMES, 80), dtype=np.float32)
        padded[0, :length] = features
        with self._lock:
            frames, lengths = (
                np.array(output) for output in self._program.run(
                    {"x": padded, "x_lens": np.array([length], dtype=np.int64)}
                )
            )
        if not 0 <= int(lengths[0]) <= frames.shape[1] or not np.isfinite(frames).all():
            raise RuntimeError("Kanaria GPU encoder returned invalid features or length")
        return frames, lengths
