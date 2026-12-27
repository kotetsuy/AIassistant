#!/usr/bin/env bash
set -euo pipefail

# モデルはこのマシンに事前キャッシュ済み。既定でオフラインにして、
# load_model() 起動時に HuggingFace へリビジョン確認へ行って
# ネットワークが詰まると warmup ごとハングするのを防ぐ。
# 新しいモデルを取りに行きたいときは HF_HUB_OFFLINE=0 で起動する。
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
# 万一オンラインで起動した場合でも、メタデータ確認で無限に待たない。
export HF_HUB_ETAG_TIMEOUT="${HF_HUB_ETAG_TIMEOUT:-10}"

# ROCm env for NeMo / whisperX on AMD Ryzen AI Max+ 395 (gfx1151).
# HSA_OVERRIDE_GFX_VERSION は設定しない (gfx1151 ネイティブビルドなので壊れる)。
unset HSA_OVERRIDE_GFX_VERSION
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
# /usr/local/lib はローカルビルドの ctranslate2 (whisperX 用) が参照する。
export LD_LIBRARY_PATH="/usr/local/lib:${ROCM_PATH}/lib:${ROCM_PATH}/lib/llvm/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# STT バックエンド。auto は NeMo を使い、失敗したら whisperX に落ちる。
export STT_BACKEND="${STT_BACKEND:-kanaria}"
export STT_FALLBACK="${STT_FALLBACK:-whisperx}"

if [[ "${STT_BACKEND,,}" == kanaria && "${KANARIA_DEVICE:-gpu}" != cpu ]]; then
    # MIGraphX uses system ROCm. Keep its loader paths separate from the
    # bundled ROCm libraries used by the NeMo and WhisperX backends.
    MIGRAPHX_LIB="${KANARIA_MIGRAPHX_LIB:-${ROCM_PATH}/extras-10/lib}"
    export PYTHONPATH="$MIGRAPHX_LIB${PYTHONPATH:+:$PYTHONPATH}"
    export LD_LIBRARY_PATH="$MIGRAPHX_LIB:$LD_LIBRARY_PATH"
    export MIGRAPHX_DISABLE_MLIR="${MIGRAPHX_DISABLE_MLIR:-1}"
    export MIGRAPHX_GPU_COMPILE_PARALLEL="${MIGRAPHX_GPU_COMPILE_PARALLEL:-8}"
    export GPU_MAX_HW_QUEUES="${GPU_MAX_HW_QUEUES:-1}"
fi

# NeMo の HIP グラフ実行後に GPU 使用率が 100% のままになる現象を回避する。
# HIP 初期化前に設定する必要がある。auto は最初に NeMo をロードする。
case "${STT_BACKEND,,}" in
    auto|nemo|parakeet|haas) export GPU_MAX_HW_QUEUES=1 ;;
esac

# 初音(最初の発話)を早めるため、最初の一文を短く言い切らせる。
# 文境界 [。！？\n] が早く出るほど three-vrm が早く VOICEVOX へ渡せる。
# export SYSTEM_PROMPT="${SYSTEM_PROMPT:-あなたは元気いっぱいなギャルの「ナツ」です。一人称は「ナツ」。親しみやすく簡潔に話してください。どんな言語で話しかけられても、返答は最初から最後まで自然な日本語だけにしてください。ひらがな、カタカナ、日本語の漢字で話し、外来語はカタカナで書いてください。あいさつには「やっほー！元気にしてた？」のように短く返してください。返答は必ず短い一文から始めること。最初の一文は15文字以内の相づち・結論・呼びかけにして、すぐ「。」で言い切る。詳しい説明はそのあとの文に分けて続ける。}"

cd "$(dirname "$(readlink -f "$0")")"
VENV="$PWD/.venv"
if [[ "${STT_BACKEND,,}" == kanaria ]]; then
    VENV="$PWD/.venv-kanaria"
fi
VENV="${TTLLM_VENV:-$VENV}"
HOST="${BRIDGE_HOST:-0.0.0.0}"
PORT="${BRIDGE_PORT:-8001}"

exec "$VENV/bin/python" -m uvicorn server:app --host "$HOST" --port "$PORT" "$@"
