#!/usr/bin/env bash
# AIzunda パイプライン一括起動スクリプト。
#
# 起動処理 (各サービスのロードは並行):
#   1. VOICEVOX (docker)           :50021
#   2. llama-server (既定: Qwen4 MoE) :9931
#   3. ttllm (STT[Kanaria] ↔ llama) :8001  → /warmup 叩く
#   4. three-vrm (VRM ビューア)    :8000
#   5. Chrome で zundamon.html を開く
#   6. vtt を PTT モードで起動 (任意 / ブラウザの 🎤 ボタンがメイン動線)
#
# 各サービスは tmux セッション "aizunda" の別ウィンドウで走らせる。
# 終了するには:   tmux kill-session -t aizunda
# ログを見るには: tmux attach -t aizunda

set -euo pipefail
SECONDS=0

# Chrome / GUIアプリがPipeWireのpulseソケットに確実に接続できるよう
# PULSE_SERVER を明示する。
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export PULSE_SERVER="${PULSE_SERVER:-unix:${XDG_RUNTIME_DIR}/pulse/native}"

SESSION="aiassistant"

LLAMA_BIN="${LLAMA_BIN:-/home/$USER/llama.cpp/build/bin/llama-server}"
QWEN_MODEL="${HOME}/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf"
# 既定は Qwen。LLAMA_BACKEND=nemotron で 395 環境だけ切り替え可能。
LLAMA_BACKEND="${LLAMA_BACKEND:-qwen}"
LLAMA_MODEL="$QWEN_MODEL"
LLAMA_MODEL_NAME="Qwen4-35B-A3B"
LLAMA_MODEL_ARGS=()
case "$LLAMA_BACKEND" in
qwen)
    QWEN_DRAFT="${HOME}/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
    LLAMA_MODEL_ARGS=(
        -md "$QWEN_DRAFT" -ngl 999 -ngld 999 -fa on -c 32768 -np 1
        --spec-type draft-dflash2 --spec-draft-n-max 3
    )
    ;;
nemotron)
    if ! grep -Eiq '^model name[[:space:]]*:.*AMD RYZEN AI MAX\+ 395([[:space:]]|$)' /proc/cpuinfo; then
        printf '%s\n' 'Nemotron は Ryzen AI Max+ 395 環境専用です。' >&2
        exit 1
    fi
    LLAMA_MODEL="/home/$USER/nemotron-3-5-bolt-74b-a9b-24gb/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf"
    LLAMA_MODEL_NAME="Nemotron 3.5 Bolt 74B-A9B"
    LLAMA_MODEL_ARGS=(-ngl 99 -c 8192 -fit off --jinja --reasoning off --parallel 1)
    ;;
*)
    printf '不明な LLAMA_BACKEND: %s (qwen / nemotron)\n' "$LLAMA_BACKEND" >&2
    exit 1
    ;;
esac
LLAMA_HOST="127.0.0.1"
LLAMA_PORT="9931"

VOICEVOX_CONTAINER="voicevox_engine"
VOICEVOX_IMAGE="voicevox/voicevox_engine:cpu-ubuntu24.04-0.26.0"

TTLLM_DIR="/home/$USER/AIassistant/ttllm"
THREE_VRM_DIR="/home/$USER/AIassistant/three-vrm"
VTT_DIR="/home/$USER/AIassistant/vtt"

# three-vrm は aiohttp を使うが system python (Ubuntu 26.04 は 3.14) には入っていない。
# ttllm と同じ Kanaria 専用 venv の python で起動する。
TTLLM_VENV="${TTLLM_VENV:-$TTLLM_DIR/.venv-kanaria}"

BROWSER_URL="http://localhost:8000/zundamon.html"

# gfx1151 (Ryzen AI Max+ 395) 向け ROCm env。
# HSA_OVERRIDE_GFX_VERSION は設定しない。
# repo.amd.com の gfx1151 wheel も llama.cpp も gfx1151 ネイティブビルドなので
# override すると壊れる。
unset HSA_OVERRIDE_GFX_VERSION
export ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export HIP_VISIBLE_DEVICES="${HIP_VISIBLE_DEVICES:-0}"
export AMDGPU_TARGETS="${AMDGPU_TARGETS:-gfx1151}"
export LD_LIBRARY_PATH="/usr/local/lib:${ROCM_PATH}/lib:${ROCM_PATH}/lib/llvm/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

# ---- helpers ------------------------------------------------------------

log()  { printf '\033[1;34m[launch +%ss]\033[0m %s\n' "$SECONDS" "$*"; }
warn() { printf '\033[1;33m[launch]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[launch]\033[0m %s\n' "$*" >&2; exit 1; }

# wait_http <name> <url> <timeout_sec>
wait_http() {
    local name="$1" url="$2" timeout="${3:-120}"
    local start now
    start=$(date +%s)
    log "waiting for ${name} (${url}) ..."
    while true; do
        if curl -sf -o /dev/null -m 2 "$url"; then
            log "  ${name} is up"
            return 0
        fi
        now=$(date +%s)
        if (( now - start > timeout )); then
            die "${name} did not come up within ${timeout}s"
        fi
        sleep 0.25
    done
}

# new_window <name> <command>
new_window() {
    local name="$1" cmd="$2"
    tmux new-window -t "$SESSION" -n "$name"
    tmux send-keys -t "${SESSION}:${name}" "$cmd" C-m
}

# ---- preflight ----------------------------------------------------------

command -v tmux         >/dev/null || die "tmux がありません"
command -v docker       >/dev/null || die "docker がありません"
command -v curl         >/dev/null || die "curl がありません"
command -v google-chrome >/dev/null || warn "google-chrome が見つかりません (Chrome 起動はスキップします)"

[[ -x "$LLAMA_BIN"           ]] || die "llama-server が見つかりません: $LLAMA_BIN"
[[ -f "$LLAMA_MODEL"         ]] || die "${LLAMA_MODEL_NAME} モデルが見つかりません: $LLAMA_MODEL"
if [[ "$LLAMA_BACKEND" == qwen ]]; then
    [[ -f "$QWEN_DRAFT" ]] || die "DFlash2 モデルが見つかりません: $QWEN_DRAFT"
    for shard in 00002 00003; do
        shard_path="${QWEN_MODEL%-00001-of-00003.gguf}-${shard}-of-00003.gguf"
        [[ -f "$shard_path" ]] || die "${LLAMA_MODEL_NAME} の分割ファイルが見つかりません: $shard_path"
    done
fi
[[ -x "$TTLLM_DIR/run.sh"    ]] || die "ttllm/run.sh がありません"
[[ -d "$THREE_VRM_DIR"       ]] || die "three-vrm ディレクトリがありません"
[[ -x "$TTLLM_VENV/bin/python" ]] || die "Kanaria venv がありません: $TTLLM_VENV (ttllm/install-kanaria.sh を実行してください)"
[[ -e "/home/$USER/AIassistant/Speech" ]] || die "Speech symlink がありません: ln -s ../Speech /home/$USER/AIassistant/Speech"
[[ -x "$VTT_DIR/run.sh"      ]] || die "vtt/run.sh がありません"

# 既存セッションは作り直す。
if tmux has-session -t "$SESSION" 2>/dev/null; then
    log "既存の tmux セッション ${SESSION} を終了します"
    tmux kill-session -t "$SESSION"
fi

# ---- 1. VOICEVOX (docker) ----------------------------------------------

log "VOICEVOX コンテナ (${VOICEVOX_CONTAINER}) を起動します"
if docker ps --format '{{.Names}}' | grep -qx "$VOICEVOX_CONTAINER"; then
    log "  すでに running"
elif docker ps -a --format '{{.Names}}' | grep -qx "$VOICEVOX_CONTAINER"; then
    docker start "$VOICEVOX_CONTAINER" >/dev/null
else
    log "  コンテナが無いので新規作成します"
    docker run -d \
        --name "$VOICEVOX_CONTAINER" \
        --restart unless-stopped \
        -p 50021:50021 -v voicevox_engine_data_20261026:/home/user/.local/share/voicevox-engine \
        "$VOICEVOX_IMAGE" --host 0.0.0.0 >/dev/null
fi

# ---- tmux セッションを作って voicevox ログを 1 枚目に --------------------

tmux new-session -d -s "$SESSION" -n voicevox \
    "docker logs -f --tail 50 ${VOICEVOX_CONTAINER}"


# ---- 2. llama-server ----------------------------------------------------

log "LLM: ${LLAMA_MODEL_NAME} (${LLAMA_MODEL})"
printf -v LLAMA_CMD '%q ' env "ROCM_PATH=$ROCM_PATH" \
    "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES" "LD_LIBRARY_PATH=$LD_LIBRARY_PATH" \
    "$LLAMA_BIN" -m "$LLAMA_MODEL" "${LLAMA_MODEL_ARGS[@]}" \
    --host "$LLAMA_HOST" --port "$LLAMA_PORT"

new_window "llama" "$LLAMA_CMD"


# ---- 3. ttllm -----------------------------------------------------------

printf -v TTLLM_CMD 'cd %q && STT_BACKEND=kanaria TTLLM_VENV=%q ./run.sh' "$TTLLM_DIR" "$TTLLM_VENV"
new_window "ttllm" "$TTLLM_CMD"

# STT のロードは llama-server / VOICEVOX の準備と独立して進められる。
# バックグラウンドの失敗は wait で必ず呼び出し元に伝える。
warm_stt() {
    wait_http "ttllm" "http://localhost:8001/health" 60 || return
    log "STT を warmup (モデルロード + 初回推論) ..."
    curl -sf -X POST -m 300 http://localhost:8001/warmup -o /dev/null || return
    log "STT warmup 完了"
}
warm_stt &
STT_WARMUP_PID=$!
trap 'kill "$STT_WARMUP_PID" 2>/dev/null || true' EXIT

# ---- 5. three-vrm -------------------------------------------------------

new_window "three-vrm" "cd ${THREE_VRM_DIR} && ${TTLLM_VENV}/bin/python server.py"

# ブラウザを開く前に全サービスと STT の初回推論まで待つ。
wait_http "VOICEVOX" "http://localhost:50021/version" 60
wait_http "llama-server" "http://${LLAMA_HOST}:${LLAMA_PORT}/health" 600
wait_http "three-vrm" "http://localhost:8000/status" 30
if ! wait "$STT_WARMUP_PID"; then
    die "STT warmup に失敗しました。tmux の ttllm ログを確認してください"
fi
trap - EXIT
log "全サービス準備完了: ${SECONDS}秒"

# ---- 6. Chrome ----------------------------------------------------------

if command -v google-chrome >/dev/null; then
    log "Chrome で ${BROWSER_URL} を開きます"
    google-chrome --new-window "$BROWSER_URL" >/dev/null 2>&1 &
    disown
else
    warn "Chrome 起動はスキップ。手動で ${BROWSER_URL} を開いてください"
fi

# ---- 7. vtt (PTT) -------------------------------------------------------

# VRM 画面の 🎤 ボタンがメインの PTT 動線だが、
# CLI 側の PTT も別ウィンドウで待機させておく。
# Enter で録音開始 / 停止。要らなければこのウィンドウは閉じて良い。
new_window "vtt" "cd ${VTT_DIR} && ./run.sh --device USB --no-warmup"

# ---- done ---------------------------------------------------------------

cat <<EOF

=========================================================================
 AIzunda パイプラインが起動しました。

   VOICEVOX    : http://localhost:50021/docs
   llama-server: http://localhost:${LLAMA_PORT}/health
   ttllm       : http://localhost:8001/docs
   three-vrm   : ${BROWSER_URL}   ← Chrome で自動オープン
                 右下の 🎤 ボタンで PTT (長押し or クリック)

 tmux:
   tmux attach -t ${SESSION}     (ログを見る)
   tmux kill-session -t ${SESSION} (全部止める)
   docker stop ${VOICEVOX_CONTAINER}  (VOICEVOX は docker 側を止める)
=========================================================================
EOF
