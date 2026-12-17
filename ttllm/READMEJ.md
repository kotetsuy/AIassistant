# ttllm — 音声認識と llama.cpp のブリッジ

音声認識と llama.cpp（`llama-server`）を繋ぐ FastAPI ブリッジです。音声の文字起こしと LLM 応答をまとめて返します。既定の音声認識は Kanaria v1.0（FP32 GPU エンコーダー、一括認識）です。

## 構成

```
ttllm/
├── server.py    # FastAPI アプリ本体
├── stt/         # Kanaria などの音声認識バックエンド
├── install-kanaria.sh  # Kanaria
├── install.sh   # 共用 venv の作成とモデルの取得
├── run.sh       # ROCm 環境変数を設定して uvicorn を起動
└── READMEJ.md   # このファイル
```

NeMo と WhisperX は `ttllm/.venv` に同居します（`TTLLM_VENV` で変更可能）。
WhisperX 単体の venv とは別です。ROCm 10 の確認は [移行手順](../docs/ROCM10.md) を参照。

## 前提

- システム ROCm 10.0 と gfx1151 GPU。共用 venv は torch 2.8.0+rocm7.12.0 / torchaudio 2.8.0a0+rocm7.12.0 を使用
- NeMo・WhisperX 用のみ `Speech`（rocm-inference ブランチ）と `whisperX-rocm` のリンク、ビルド済み CTranslate2-ROCm
- `qwen4exp` と `--spec-type draft-dflash2` に対応した `~/llama.cpp/build/bin/llama-server`
- Qwen4 本体の全 3 ファイル `~/qwen4/Qwen4-35B-A3B-Q4_K-*-of-00003.gguf`
- DFlash2 ドラフト `~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`

## セットアップ

AIassistant と EarthTourGuide は、音声認識と three-vrm に `~/AIassistant/ttllm/.venv-kanaria` を使用します。PyTorch は不要です。モデルは `~/AIassistant/bench/models/kanaria/` で共有します。

```bash
cd ~/AIassistant/ttllm
./install-kanaria.sh
```

NeMo・WhisperX のみ、従来の `./install.sh` と `.venv` を使用します。

## 起動

**1. llama-server を立ち上げる**（別ターミナル）

```bash
cd ~/llama.cpp/build/bin
./llama-server \
    -m ~/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf \
    -md ~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
    --host 127.0.0.1 --port 9931 \
    -ngl 999 -ngld 999 -fa on -c 32768 -np 1 \
    --spec-type draft-dflash2 --spec-draft-n-max 3
```

**2. ブリッジを立ち上げる**

```bash
cd ~/AIassistant/ttllm
./run.sh
```

デフォルトで `http://0.0.0.0:8001` で待ち受けます。`http://localhost:8001/docs` で Swagger UI が見られます。

## エンドポイント

| メソッド | パス            | 用途 |
| -------- | --------------- | ---- |
| GET      | `/health`       | STT バックエンドの状態と llama-server の到達状況 |
| POST     | `/warmup`       | 選択中の STT モデルを読み込む |
| POST     | `/transcribe`   | 音声 → テキスト（LLM を経由しない） |
| POST     | `/chat`         | テキスト → LLM 応答 |
| POST     | `/voice_chat`   | 音声 → 文字起こし + LLM 応答をまとめて返す |

### `/voice_chat`（multipart/form-data）

| フィールド    | 型                       | 既定値  | 説明 |
| ------------- | ------------------------ | ------- | ---- |
| `audio`       | file                     | —       | wav / mp3 / m4a 等 |
| `system`      | str                      | コテコ persona | システムプロンプト上書き |
| `history`     | str (JSON list)          | `[]`    | `[{"role":"user","content":"..."}]` 形式 |
| `temperature` | float                    | `0.7`   | |
| `max_tokens`  | int                      | `512`   | |

レスポンス:

```json
{ "transcript": "こんにちは", "reply": "こんにちはアルヨ！" }
```

### `/chat`（application/json）

```json
{
  "text": "自己紹介して",
  "history": [],
  "system": null,
  "temperature": 0.7,
  "max_tokens": 512
}
```

### 使用例

```bash
# 音声ファイルから一気に応答まで
curl -X POST http://localhost:8001/voice_chat \
    -F "audio=@sample.wav"

# テキストだけで LLM に聞く
curl -X POST http://localhost:8001/chat \
    -H 'Content-Type: application/json' \
    -d '{"text":"自己紹介してアルヨ"}'

# モデル先読み（初回の体感遅延を消す）
curl -X POST http://localhost:8001/warmup
```

## 環境変数

### STT バックエンドの選択

| 変数                    | 既定値      | 説明 |
| ----------------------- | ----------- | ---- |
| `KANARIA_MODEL_DIR` | `bench/models/kanaria/onnx/v1_0` | Kanaria の ONNX ファイルと語彙の配置先 |
| `KANARIA_DEVICE` | `gpu` | `gpu` はシステムの MIGraphX 2.19 で FP32 エンコーダーを実行。明示的に CPU を使う場合は `cpu` |
| `STT_BACKEND`           | `kanaria`   | `kanaria` / `nemo` / `parakeet` / `haas` / `whisperx` / `auto`。`auto` は NeMo を使い、失敗したら `STT_FALLBACK` へ切り替えて以後そのまま |
| `STT_FALLBACK`          | `whisperx`  | `auto` 時のフォールバック先。`none` で無効化 |
| `STT_EAGER_FALLBACK`    | `1`         | warmup でフォールバック先も先読みする。`0` にすると初回フォールバック時にロード待ちが発生する |

`run.sh` は `STT_BACKEND=auto` / `nemo` / `parakeet` / `haas` の場合、HIP 初期化前に
`GPU_MAX_HW_QUEUES=1` を設定します（既存の値も上書き）。本機で NeMo の GPU グラフ実行後に
GPU 使用率が待機中も 100% に張り付く現象を回避するためです。`whisperx` 指定時はこの変数を変更しません。
`auto` で WhisperX にフォールバックした場合も、同じプロセスでは値は `1` のままです。

フォールバックが発動したときは **WARNING ログ**が出て、`/health` の
`stt.fallback_active` と `stt.last_error` に反映されます。無言で別モデルに変わることはありません。

```bash
curl -s localhost:8001/health | jq .stt
```

### NeMo

| 変数                    | 既定値                                        | 説明 |
| ----------------------- | --------------------------------------------- | ---- |
| `NEMO_MODEL`            | `nvidia/nemotron-3.5-asr-streaming-0.6b`      | |
| `NEMO_LANGUAGE`         | `ja-JP`                                       | **`ja` 単体は不可**。`prompt_dictionary` のキー |
| `NEMO_DEVICE`           | `cuda`                                        | ROCm も `cuda` と名乗る |
| `NEMO_ATT_CONTEXT_SIZE` | `[56,13]`                                     | ストリーミングのチャンク長。`[左,右]` は 80ms フレーム単位で、チャンク長 = (右+1)×80ms。`[56,13]`=1120ms / `[56,1]`=160ms |

### 日本語 Parakeet

既定では日本語会話版を使います。通常の一括音声認識に対応し、ストリーミングには対応していません。自動フォールバックしません。

| 変数 | 既定値 | 説明 |
| --- | --- | --- |
| `PARAKEET_MODEL` | `bench/models/parakeet-ja-dialogue/parakeet-tdt_ctc-0.6b-ja-dialogue.nemo` | モデルファイルの絶対パス。既定値はリポジトリを基準に解決 |
| `PARAKEET_DEVICE` | `cuda` | ROCm GPU を使用。CPU の場合は `cpu` |

### Kanaria の GPU 実行

`run.sh` はシステムの MIGraphX を `/opt/rocm/extras-10/lib` から読み込みます。配置が異なる場合は `KANARIA_MIGRAPHX_LIB` を指定できます。初回のウォームアップでエンコーダーをコンパイルし、モデルディレクトリにキャッシュします。この機種での初回コンパイルは約3分です。

GPUは600特徴量フレーム（約6秒）までのエンコーダーを担当します。デコーダーとジョイナーはCPUで動きます。上限を超える発話はCPUのINT8エンコーダーで処理します。GPUの初期化や推論が失敗した場合もCPUへ切り替わり、`/health` の `stt.gpu_error` に理由が表示されます。

### Haas 日本語音声認識

`STT_BACKEND=haas ./ttllm/run.sh` で選択します。一括認識のみ対応し、明示選択時は自動フォールバックしません。既定では `bench/models/haas-ja/Haas-ja-v1.0.nemo`、`bench/haas-rocm/src` の公式推論コード、`bench/haas-deps` の flash-linear-attention 0.5.2 と fla-core 0.5.2 を使用します。それぞれ `HAAS_MODEL`、`HAAS_SOURCE`、`HAAS_DEPS` で変更できます。`HAAS_DEVICE` の既定値は `cuda`（ROCm）です。

本機では Haas-ASR `acc614f68769dcbfae9dba96b48439c4a66295af` と既存の ROCm PyTorch/Triton を使用して確認しました。公式実装は CUDA を要件としていますが、本機では FLA の ROCm カーネルで推論できました。初回は Triton カーネルのコンパイルに時間がかかります。検証結果は [比較記録](../bench/qwen4-comparison/haas-results.md) を参照してください。

Haas は共用環境を変更せず、以下のようにモデルと依存ライブラリを別ディレクトリに用意できます。実行前に `./install.sh` で共用 venv を作成してください。

```bash
cd ~/AIassistant
git clone https://github.com/third-intelligence/Haas-ASR.git bench/haas-rocm
git -C bench/haas-rocm checkout acc614f68769dcbfae9dba96b48439c4a66295af
uv pip install --python ttllm/.venv/bin/python --target bench/haas-deps --no-deps \
  flash-linear-attention==0.5.2 fla-core==0.5.2
ttllm/.venv/bin/hf download third-intelligence/Haas-ja-v1.0 Haas-ja-v1.0.nemo \
  --local-dir bench/models/haas-ja
STT_BACKEND=haas ./ttllm/run.sh
```

重みのライセンスは [Haas のモデルカード](https://huggingface.co/third-intelligence/Haas-ja-v1.0)を参照してください。Parakeet 会話版は [CC BY 4.0](https://huggingface.co/dena-ai/parakeet-tdt_ctc-0.6b-ja-dialogue) です。

### whisperX (フォールバック)

| 変数                    | 既定値                         | 説明 |
| ----------------------- | ------------------------------ | ---- |
| `WHISPER_MODEL`         | `large-v3-turbo`               | WhisperX モデル名 |
| `WHISPER_LANGUAGE`      | `ja`                           | 認識言語 |
| `WHISPER_COMPUTE_TYPE`  | `float16`                      | `float16` / `int8_float16` など |
| `WHISPER_DEVICE`        | `cuda`                         | ROCm の HIP レイヤー経由で GPU が使われる |
| `WHISPER_BATCH_SIZE`    | `8`                            | |
| `WHISPER_VAD_METHOD`    | `silero`                       | `silero` / `pyannote` |
| `LLAMA_SERVER_URL`      | `http://localhost:9931`        | llama-server の URL |
| `LLAMA_TIMEOUT`         | `120`                          | 秒 |
| `SYSTEM_PROMPT`         | コテコ persona (アルヨ調)      | 既定システムプロンプト |
| `BRIDGE_HOST`           | `0.0.0.0`                      | |
| `BRIDGE_PORT`           | `8001`                         | |
| `TTLLM_VENV` | `.venv-kanaria` / `.venv` | Kanaria / その他のバックエンド |

## フロントからの呼び出し

CORS は全許可で立ち上がるので、`three-vrm` などのブラウザ側から直接 `fetch` できます。例:

```javascript
const fd = new FormData();
fd.append("audio", blob, "utterance.wav");
const res = await fetch("http://localhost:8001/voice_chat", {
  method: "POST",
  body: fd,
});
const { transcript, reply } = await res.json();
```

## 既知の注意点

- 60 秒を超える音声は ROCm 側の既知問題でメモリフォールトを起こすことがあります（`~/CLAUDE.md` 参照）。長尺はクライアント側で分割してください。
- `/chat` と `/voice_chat` はステートレスです。会話履歴は呼び出し側で保持し、`history` に詰めて渡してください。
- TTS（VOICEVOX）への橋渡しはこのブリッジの責務外です。`reply` を受け取った側で別途合成してください。
