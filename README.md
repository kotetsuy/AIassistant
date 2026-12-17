# AIassistant — A Voice-Driven AI Pipeline for Talking with Koteko

> Voice: VOICEVOX:Zundamon

A fully local stack that runs **Voice → STT → LLM → TTS → VRM Lip Sync** end-to-end
on Ubuntu + AMD Ryzen AI Max+ 395 (ROCm). Press the 🎤 button in your browser and
Koteko replies in her own voice.

By default, **Kanaria v1.0** transcribes the Japanese utterance when recording ends. **Qwen4-35B-A3B + DFlash2** generates the reply, and VOICEVOX synthesizes each sentence as it arrives.

<img width="1219" height="1140" alt="https---qiita-image-store s3 ap-northeast-1 amazonaws com-0-263486-86fd1211-a196-4c6d-bf7b-e4ff53d8c5ba" src="https://github.com/user-attachments/assets/4292a4f1-5239-4a83-8c9e-3c3d4610fed2" />


```
Browser (three-vrm)
  └─ Mic capture (MediaRecorder webm/opus)
         ↓ POST /voice_chat_speak_stream
    three-vrm server (port 8000)
         ↓ POST /voice_chat_stream
       ttllm bridge (port 8001)
         ├─ STT: Kanaria v1.0 (default), Japanese Parakeet dialogue, NeMo or WhisperX-ROCm
         └─ llama-server (Qwen4-35B-A3B MoE + DFlash2, port 9931)
         ↓ Token stream over SSE
    three-vrm: split at sentence boundaries → VOICEVOX (port 50021) → push over WS
         ↓ WS (audio + visemes)
 Browser: AudioContext continuous playback + VRM lip sync + background + idle motion
```

> **The technical details (latency optimization, the MTP-vs-MoE decision, endpoint
> specifications, VRM effects, known limitations, troubleshooting) are collected in
> [`TECHNICAL.md`](./TECHNICAL.md).** This document is the step-by-step guide from
> `git clone` to Koteko speaking via `./start_all.sh`.

## Components

| Path | Role | Port |
|---|---|---|
| `voicevox/` | VOICEVOX Engine (Docker, CPU inference) | 50021 |
| `~/llama.cpp/build/bin/llama-server` | Qwen4 inference (MoE, ~3B active) | 9931 |
| `~/qwen4/Qwen4-35B-A3B-Q4_K-*-of-00003.gguf` | LLM model (Q4_K, three shards) | — |
| `~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` | DFlash2 draft model | — |
| `ttllm/` | FastAPI bridge (STT + llama.cpp), shared venv at `ttllm/.venv` | 8001 |
| `ttllm/stt/` | STT backends: `kanaria.py` (default), `nemo.py`, `whisperx.py` (fallback), `streaming.py` | — |
| `three-vrm/` | aiohttp server + VRM viewer (HTML/three-vrm) | 8000 |
| `vtt/` | CLI PTT mic (optional) | — |
| `bench/` | STT latency / accuracy benchmarks (see `docs/STT移植_PHASE3.md`) | — |
| `images/` | VRM viewer backgrounds (rotated every 5 minutes) | — |
| `vroid/koteko.vrm` | Koteko VRM 1.0 model | — |
| `Speech/` | NeMo Speech, ROCm branch (symlink to `~/Speech`, branch `rocm-inference`) | — |
| `whisperX-rocm/` | ROCm fork of WhisperX (symlink to `~/whisperx/whisperX-rocm`) | — |

> :pencil: The default LLM on all CPUs is **Qwen4-35B-A3B (MoE) + DFlash2**.
> Mean TTFT was **331.8 ms** across 20 Japanese questions. See [benchmark details](TECHNICAL.md#qwen4--dflash2-ttft).
> On Ryzen AI Max+ 395, use `LLAMA_BACKEND=nemotron ./start_all.sh` to select
> Nemotron 3.5 Bolt 74B-A9B. Place the model at
> `~/nemotron-3-5-bolt-74b-a9b-24gb/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`.
> Nemotron runs with an 8K context, one slot, and `--reasoning off`.
> Run `./start_all.sh` (or `LLAMA_BACKEND=qwen ./start_all.sh`) to return to Qwen.
>
> We previously used a dense
> Qwen3.6-27B with MTP speculative decoding, but switched because the MoE model is faster on
> bandwidth-limited iGPUs. See [`TECHNICAL.md`](./TECHNICAL.md) for the rationale and
> measurements.
>
> **Qwen3.8-27B was evaluated on 2026-08-16 and deferred.** It is dense, not MoE, so it runs
> at 11 tok/s here and pushes time-to-first-audio over a second in 14 of 30 runs (the MoE:
> 0 of 30). We will revisit it when a MoE build in this size class ships. Numbers are in
> [`TECHNICAL.md`](./TECHNICAL.md).

## STT backends

Speech recognition defaults to **Kanaria v1.0** with a FP32 GPU encoder via MIGraphX. Utterances longer than the six-second GPU input window and requests after a GPU failure use the INT8 CPU encoder. NeMo and WhisperX remain available; `auto` selects NeMo and falls back to WhisperX on failure, reporting the switch in logs and `/health`.

| `STT_BACKEND` | Behaviour |
|---|---|
| `kanaria` (default) | Kanaria v1.0, FP32 GPU encoder with CPU fallback |
| `parakeet` | Japanese Parakeet dialogue, batch inference |
| `haas` | Japanese Haas, batch inference |
| `auto` | NeMo, falling back to WhisperX on failure |
| `nemo` | NeMo only; a failure is a failure |
| `whisperx` | WhisperX only (the pre-migration behaviour) |

```bash
STT_BACKEND=whisperx ./ttllm/run.sh     # force the old backend
curl -s localhost:8001/health | jq .stt # which one is actually serving
```

On short conversational utterances NeMo and WhisperX transcribe identically, and NeMo is 2-3x
faster. WhisperX is more accurate on long, proper-noun-heavy speech. Numbers are in
[`docs/STT移植_PHASE3.md`](./docs/STT移植_PHASE3.md).

### Streaming STT (opt-in)

NeMo also supports cache-aware streaming: the browser sends raw PCM over a WebSocket while
you are still speaking, so the transcript is finalised **50-100ms after you stop, regardless
of how long you spoke** (the one-shot path takes 250-550ms and grows with utterance length).

It is **off by default**. Enable it per-session with `?stt=stream` on the viewer URL, or
persist it with `localStorage.sttStreaming = "1"`:

```
http://localhost:8000/zundamon.html?stt=stream
```

The one-shot path is untouched and still used whenever streaming is off or unavailable
(e.g. while the WhisperX backend is active).

### Prerequisites

- **OS** : Ubuntu 26.04 (resolute)
- **GPU** : AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151, 48GB VRAM)
- **ROCm** : 10.2.0 (`/opt/rocm`). On Ubuntu 26.04 it can be installed natively via apt
  (`amdrocm-core-sdk10.2-gfx1151` from `stable.repo.amd.com/rocm/core/packages/ubuntu2604`).
  The in-tree amdgpu kernel driver already supports gfx1151, so DKMS / `amdgpu-install` are not needed.
- **Python** : system 3.14 / each venv is 3.12 (pinned via `.python-version`)
- **Docker** : 29.x (for VOICEVOX)
- **Browser** : Google Chrome (Firefox also works since it uses `AudioContext`)
- **tmux / curl / uv / huggingface_hub (hf CLI)** : used by the startup script

For detailed setup, refer to the `READMEJ.md` in each subdirectory:
`ttllm/READMEJ.md` / `vtt/READMEJ.md` / `three-vrm/READMEJ.md` / `voicevox/READMEJ.md` /
`whisperX-rocm/READMEJ.md`.

## From `git clone` to Koteko speaking via `./start_all.sh`

## 1. Fetch the repository and dependencies

The main repository references `whisperX-rocm` / `Speech` / `llama.cpp` via
symlinks, so first place the main repo and its dependencies **directly under your home
directory**.

```bash
cd ~
git clone https://github.com/kotetsuy/AIassistant.git
git clone https://github.com/ggml-org/llama.cpp.git

# NeMo Speech — an STT backend. The rocm-inference branch carries the
# ROCm fix; without it the model will not load on an AMD GPU.
git clone -b rocm-inference https://github.com/kotetsuy/Speech.git
```

You also need the ROCm forks of WhisperX and CTranslate2, which back the fallback STT:

```bash
mkdir -p ~/whisperx && cd ~/whisperx
git clone https://github.com/<your_whisperx_rocm_fork>/whisperX-rocm.git
git clone https://github.com/<your_ctranslate2_rocm_fork>/ctranslate2-rocm.git
```

> :pencil: `whisperX-rocm` is placed at `~/whisperx/whisperX-rocm` (the `whisperX-rocm` entry
> inside AIassistant is a symlink to it). ttllm's `run.sh` / `install.sh` default to this path
> as well. It previously lived at `~/AIzunda/whisperX-rocm`, but after the OS upgrade
> (Ubuntu 26.04 / system python 3.14) the old venv's interpreter broke, so we consolidated on
> `~/whisperx`. To change the target, update `ln -sfn <path> whisperX-rocm`.

Refer to this URL also:

https://qiita.com/kotetsu_yama/items/449e0d0527ab3a233fb8

---

ROCm 10 migration and verification: [docs/ROCM10.md](docs/ROCM10.md). Keep the
PyTorch/torchaudio 2.8 wheels below; system ROCm and bundled runtimes are independent.

## 2. Build CTranslate2-ROCm from source

Build the CTranslate2 backend that `faster-whisper` calls, with ROCm/HIP support.

```bash
cd ~/whisperx/ctranslate2-rocm
mkdir -p build && cd build

export AMDGPU_TARGETS=gfx1151

cmake .. -DWITH_HIP=ON -DWITH_MKL=OFF -DWITH_OPENBLAS=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_BUILD_TYPE=Release \
  -DOPENMP_RUNTIME=COMP -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_CXX_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_C_COMPILER=/opt/rocm/lib/llvm/bin/clang \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DBUILD_CLI=OFF
make -j$(nproc) && sudo make install && sudo ldconfig
```

If `/usr/local/lib/libctranslate2.so` is installed, the build succeeded.

> :warning: With CMake 4.x the bundled `third_party/cpu_features` declares a
> `cmake_minimum_required` that is too old and configure fails. The
> `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` above is required.

---

## 3. Create the standalone WhisperX-ROCm venv (optional)

> :pencil: This venv is only for using the whisperX CLI on its own. The pipeline itself
> uses the shared `ttllm/.venv` built in step 7, which contains both STT backends. Skip this
> if you never run whisperX standalone.


```bash
cd ~/whisperx/whisperX-rocm
uv venv && uv pip install -e .   # venv is 3.12 via .python-version

# `uv pip install -e .` pulls the NVIDIA CUDA build of torch by default, so
# replace it with the gfx1151-specific ROCm wheels (see the warning below)
uv pip uninstall torch torchaudio
uv pip install \
  --index-url https://repo.amd.com/rocm/whl/gfx1151/ \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match --prerelease allow \
  torch==2.8.0+rocm7.12.0 torchaudio==2.8.0a0+rocm7.12.0

# Reinstall the Python bindings of the ROCm build of ctranslate2
rm -rf .venv/lib/python3.12/site-packages/ctranslate2*
export CTRANSLATE2_ROOT=/usr/local
uv pip install --reinstall --no-deps pybind11 ~/whisperx/ctranslate2-rocm/python
```

> :warning: **Use the gfx1151-specific index for PyTorch (ROCm).** The generic
> `whl-multi-arch` build fails at runtime with `hipErrorInvalidImage`
> (`kpack_load_code_object failed`) on every GPU op. Also pin **torchaudio to < 2.9**
> (pyannote uses `torchaudio.info` / `AudioMetaData`, removed in 2.9). These wheels have no
> cp310, so the venv must be Python 3.11+.

> :warning: **Do not set `HSA_OVERRIDE_GFX_VERSION`.** Everything here (the gfx1151
> PyTorch wheels, CTranslate2-ROCm, llama.cpp) is built natively for gfx1151, so
> overriding the arch breaks it. `start_all.sh` and `ttllm/run.sh` explicitly `unset`
> it in case it is exported from your shell profile.

Verify:

```bash
.venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available())"
# → CUDA: True  (ROCm's HIP layer translates the CUDA API)
.venv/bin/python -c "import torch; import ctranslate2; print(ctranslate2.__version__)"
```

---

## 4. Build llama.cpp with ROCm support

The Qwen4-35B-A3B GGUF requires a llama.cpp build with `qwen4exp` and `draft-dflash2` support.

```bash
cd ~/llama.cpp
git pull --ff-only origin master

mkdir -p build && cd build
export AMDGPU_TARGETS=gfx1151

cmake .. -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx1151 \
  -DCMAKE_HIP_COMPILER=/opt/rocm/lib/llvm/bin/clang++ \
  -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

Post-build check:

```bash
./bin/llama-server --version
./bin/llama-server --help 2>&1 | grep draft-dflash2
```

The default configuration uses `--spec-type draft-dflash2`. The tested build is `b13407-26c4f74c7`.

---

## 5. Set up Qwen4 and DFlash2

Place all three Q4_K shards in `~/qwen4/` and the Q8_0 draft in `~/qwen4/MTP/`.
`start_all.sh` passes the first shard via `-m` and the draft via `-md`.
The draft filename starts with `dflash-` and its speculative decoding type is `draft-dflash2`.

```bash
ls -lh ~/qwen4/Qwen4-35B-A3B-Q4_K-0000{1,2,3}-of-00003.gguf
ls -lh ~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf
```

---

## 6. Create the symlinks inside AIassistant

Make `llama.cpp` / `whisperX-rocm` / `Speech` reachable from `~/AIassistant` via
relative paths.

```bash
cd ~/AIassistant
ln -sf ../llama.cpp llama.cpp
ln -sf ../whisperx/whisperX-rocm whisperX-rocm
ln -sf ../Speech Speech

ls -la
# llama.cpp -> ../llama.cpp
# Speech -> ../Speech
# whisperX-rocm -> ../whisperx/whisperX-rocm
```

`Speech` must be on the **`rocm-inference`** branch — the ROCm fix for NeMo lives only
there, and without it the model fails to load. `start_all.sh` checks the symlink exists and
`ttllm/install.sh` warns about the branch.

```bash
git -C ~/Speech branch --show-current   # rocm-inference
```

---

## 7. Build the shared venv

```bash
cd ~/AIassistant/ttllm
./install.sh
```

This creates **`ttllm/.venv`**, which hosts *both* STT backends plus the bridge and the
three-vrm server:

- `torch==2.8.0+rocm7.12.0` from the gfx1151 wheel index (pinned to 2.8.x because WhisperX
  needs `torchaudio<2.9`; NeMo only needs `>=2.6`)
- `whisperx` and the locally built ROCm `ctranslate2`
- `nemo-toolkit[asr]` via the `Speech` symlink
- `fastapi` / `uvicorn` / `httpx` / `python-multipart` / `pydantic` / `aiohttp`

`ttllm/install.sh` downloads Kanaria v1.0 ONNX files into `bench/models/kanaria/onnx/v1_0/` and caches NeMo. On the first `/warmup`, MIGraphX may take several minutes to compile the GPU encoder.

Override the location with `TTLLM_VENV` if needed. The standalone WhisperX venv at
`~/whisperx/whisperX-rocm/.venv` is left alone — this is a separate, additional venv.

> :pencil: **three-vrm also runs with the same venv's python.** System python (3.14 on Ubuntu
> 26.04) has no `aiohttp`, so `start_all.sh` launches three-vrm as
> `$TTLLM_VENV/bin/python server.py`. `install.sh` already puts `aiohttp` in there; if you
> built the venv some other way:
>
> ```bash
> VIRTUAL_ENV=~/AIassistant/ttllm/.venv uv pip install aiohttp
> ```
>
> When starting it by hand, use the venv python rather than `python3 server.py`.

---

## 8. Place the VRM model (Koteko)

Drop a VRM 1.0 model built with VRoid Studio or similar:

```bash
mkdir -p ~/AIassistant/vroid
cp /path/to/your_avatar.vrm ~/AIassistant/vroid/koteko.vrm
```

If you change the filename, update these two locations to match:

```python
# three-vrm/server.py
VRM_DIR = os.path.expanduser("~/AIassistant/vroid")
```
```html
<!-- three-vrm/TalkingHead/zundamon.html -->
const VRM_URL = "http://localhost:8000/vrm/koteko.vrm";
```

I made a sample VRM model. Feel free to use it.

https://hub.vroid.com/characters/2782544841139509367

---

## 9. Pull the VOICEVOX Docker image

```bash
docker pull voicevox/voicevox_engine:cpu-ubuntu20.04-latest
# start_all.sh handles the launch, so a plain pull is enough here
```

The CPU inference build is used. The GPU is occupied by the LLM and STT, so leaving TTS on CPU is the safe choice.

---

## 10. Launch everything at once

```bash
cd ~/AIassistant
./start_all.sh
```

The following services come up serially, with HTTP health checks gating each step:

1. VOICEVOX (Docker, port 50021)
2. llama-server (Qwen4-35B-A3B MoE + DFlash2, port 9931)
3. ttllm bridge (port 8001)
4. STT warmup (POSTs to `/warmup` to load the model and run one throwaway inference)
5. three-vrm server (port 8000)
6. Chrome auto-opens `http://localhost:8000/zundamon.html`
7. vtt (CLI PTT, optional)

All windows live inside the tmux session `aiassistant`, so:

```bash
tmux attach -t aiassistant   # view logs
~/AIassistant/stop_all.sh    # stop everything
```

is enough to operate the stack.

---

## 11. Verify operation

Once the browser opens, **click the screen once** to enable AudioContext (Chrome's
user-gesture requirement). Flow for the 🎤 button at the bottom right:

- **Long press (≥ 250 ms)**: records only while pressed, auto-submits on release
- **Short click**: starts recording → click again to submit

User utterances appear as light-blue subtitles, Koteko's replies as white subtitles.
If the first audio comes back in roughly 1 second, you're good.

### Verify Kanaria and DFlash2

After startup, complete one voice turn and run these checks.

```bash
curl -fsS http://127.0.0.1:8001/health | python3 -m json.tool
tmux capture-pane -p -J -t aiassistant:llama -S -2000 | grep -E 'draft-dflash2|draft acceptance' | tail -5
```

With the GPU encoder active, expect `stt.backend=kanaria`, `stt.device=gpu` and `stt.loaded=true`.
Batch recognition reports `stt.supports_streaming=false`. The `accepted` count in `draft acceptance` shows how many draft tokens Qwen4 accepted.

## Start / stop everything

```bash
~/AIassistant/start_all.sh   # full stack startup + health check + STT warmup + Chrome open
~/AIassistant/stop_all.sh    # stop the tmux session and VOICEVOX
~/AIassistant/stop_all.sh --keep-voicevox   # leave the VOICEVOX container running
```

`start_all.sh` creates the tmux session `aiassistant` and runs each service in its own window.

| window | command |
|---|---|
| 0 voicevox | `docker logs -f voicevox_engine` |
| 1 llama | `llama-server -m ~/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf -md ~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf -ngl 999 -ngld 999 -fa on -c 32768 -np 1 --spec-type draft-dflash2 --spec-draft-n-max 3 --host 127.0.0.1 --port 9931` |
| 2 ttllm | `ttllm/run.sh` (uvicorn) |
| 3 three-vrm | `python3 three-vrm/server.py` |
| 4 vtt | `vtt/run.sh --device USB` (CLI PTT, optional) |

View logs: `tmux attach -t aiassistant`  
Stop everything: `~/AIassistant/stop_all.sh`

Services start concurrently, overlapping LLM loading with STT loading and warmup.
Chrome opens after all HTTP health checks and STT warmup succeed. Startup logs show
elapsed seconds and total readiness time; STT warmup failure fails the launch.
Right after ttllm comes up, `/warmup` loads the selected STT model and runs an initial
inference. Warmup time depends on the model and whether GPU kernels are already cached.

## Using the browser UI

1. `start_all.sh` auto-opens Chrome at `http://localhost:8000/zundamon.html`
2. Click the screen once to enable AudioContext (browser user-gesture requirement)
3. The **🎤 button** at the bottom right
   - **Long press (≥ 250ms)**: records only while held, sends on release
   - **Short click**: starts recording → click again to send
4. User speech appears as light-blue subtitles, Koteko's replies as white subtitles

## What to read next

- **Technical guide / tuning**: [`TECHNICAL.md`](./TECHNICAL.md)
  (latency optimization, the MTP-vs-MoE decision, endpoint specifications, VRM effects,
  known limitations, troubleshooting, summary)
- Per-component details: `ttllm/READMEJ.md` / `three-vrm/READMEJ.md` /
  `voicevox/READMEJ.md` / `vtt/READMEJ.md` / `qwen3.6/READMEJ.md`
</content>
