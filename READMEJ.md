# AIassistant — コテコと声で会話できる AI パイプライン

> 音声: VOICEVOX:ずんだもん

Ubuntu + AMD Ryzen AI Max+ 395 (ROCm) 上で、**音声 → STT → LLM → TTS → VRM リップシンク** を
一気通貫で動かすローカルスタック。ブラウザの 🎤 ボタンを押すとコテコが声で返します。

既定では **Kanaria v1.0** が録音終了後に日本語を一括認識します。**Qwen4-35B-A3B + DFlash2** が回答を生成し、文ができるたびに VOICEVOX が音声を合成します。

<img width="1219" height="1140" alt="https---qiita-image-store s3 ap-northeast-1 amazonaws com-0-263486-86fd1211-a196-4c6d-bf7b-e4ff53d8c5ba" src="https://github.com/user-attachments/assets/4292a4f1-5239-4a83-8c9e-3c3d4610fed2" />


```
ブラウザ (three-vrm)
  └─ マイク録音 (MediaRecorder webm/opus)
         ↓ POST /voice_chat_speak_stream
    three-vrm サーバ (port 8000)
         ↓ POST /voice_chat_stream
       ttllm ブリッジ (port 8001)
         ├─ STT: Kanaria v1.0 (既定) / 日本語 Parakeet 会話版 / NeMo / WhisperX-ROCm
         └─ llama-server (Qwen4-35B-A3B MoE + DFlash2, port 9931)
         ↓ SSE で token ストリーム
    three-vrm: 文境界で分割 → VOICEVOX (port 50021) → WS 配信
         ↓ WS (audio + visemes)
 ブラウザ: AudioContext 連続再生 + VRM リップシンク + 背景 + idle motion
```

> **技術的な詳細（レイテンシ最適化、MTP と MoE の選択、エンドポイント仕様、VRM 演出、
> 既知の制約、トラブルシュート）は [`TECHNICALJ.md`](./TECHNICALJ.md) にまとめています。**
> こちらは「git clone から `./start_all.sh` でコテコが喋るまで」の手順書です。

## 構成

| パス | 役割 | ポート |
|---|---|---|
| `voicevox/` | VOICEVOX Engine (Docker, CPU 推論) | 50021 |
| `~/llama.cpp/build/bin/llama-server` | Qwen4 推論 (MoE, アクティブ約 3B) | 9931 |
| `~/qwen4/Qwen4-35B-A3B-Q4_K-*-of-00003.gguf` | LLM モデル（Q4_K、3 分割） | — |
| `~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` | DFlash2 ドラフトモデル | — |
| `ttllm/` | FastAPI ブリッジ (STT + llama.cpp)、共用 venv は `ttllm/.venv` | 8001 |
| `ttllm/stt/` | STT バックエンド: `kanaria.py` (既定) / `nemo.py` / `whisperx.py` (フォールバック) / `streaming.py` | — |
| `three-vrm/` | aiohttp サーバ + VRM ビューア (HTML/three-vrm) | 8000 |
| `vtt/` | CLI PTT マイク (任意) | — |
| `bench/` | STT の速度・精度ベンチマーク (`docs/STT移植_PHASE3.md` 参照) | — |
| `images/` | VRM ビューア背景 (5 分ごとにローテーション) | — |
| `vroid/koteko.vrm` | コテコ VRM 1.0 モデル | — |
| `Speech/` | NeMo Speech の ROCm ブランチ (`~/Speech` へのシンボリックリンク、`rocm-inference`) | — |
| `whisperX-rocm/` | WhisperX の ROCm フォーク (`~/whisperx/whisperX-rocm` へのシンボリックリンク) | — |

> :pencil: 既定 LLM は全環境で **Qwen4-35B-A3B (MoE) + DFlash2** です。
> 日本語20問での平均 TTFT は **331.8 ms** でした（[測定条件と結果](TECHNICALJ.md#qwen4--dflash2-の-ttft)）。
> Ryzen AI Max+ 395 では `LLAMA_BACKEND=nemotron ./start_all.sh` で
> Nemotron 3.5 Bolt 74B-A9B に切り替えられます。モデルは
> `~/nemotron-3-5-bolt-74b-a9b-24gb/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB.gguf`
> に配置してください。Nemotron は 8K・1 スロット・`--reasoning off` で起動します。
> Qwen に戻すには `./start_all.sh`（または `LLAMA_BACKEND=qwen ./start_all.sh`）を実行します。
>
> 以前は dense な
> Qwen3.6-27B + MTP 投機デコードを使っていましたが、帯域が細い iGPU では MoE の方が
> 速いため切り替えました。経緯と実測は [`TECHNICALJ.md`](./TECHNICALJ.md) を参照。
>
> **Qwen3.8-27B は 2026-08-16 に評価し、採用を見送りました。** MoE ではなく dense なので
> 本機では 11 tok/s に留まり、初音までの時間が 30 回中 14 回 1 秒を超えます (MoE は 0 回)。
> このクラスで MoE 版が出た時点で再評価します。実測値は
> [`TECHNICALJ.md`](./TECHNICALJ.md) に記載。

### 前提

- **OS** : Ubuntu 26.04 (resolute)
- **GPU** : AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151、48GB VRAM)
- **ROCm** : 10.2.0 (`/opt/rocm`)。Ubuntu 26.04 では apt でネイティブ導入できます
  (`amdrocm-core-sdk10.2-gfx1151` を `stable.repo.amd.com/rocm/core/packages/ubuntu2604` から)。
  カーネル同梱 amdgpu が gfx1151 対応済みなので DKMS / `amdgpu-install` は不要。
- **Python** : system 3.14 / 各 venv は 3.12 (`.python-version` で固定)
- **Docker** : 29.x (VOICEVOX 用)
- **ブラウザ** : Google Chrome (`AudioContext` を使うため Firefox でも可)
- **tmux / curl / uv / huggingface_hub (hf CLI)** : 起動スクリプトで使用

## STT バックエンド

音声認識は既定で **Kanaria v1.0** を使い、エンコーダーを MIGraphX で FP32 GPU 実行します。6秒相当を超える発話やGPU経路のエラー時はCPUのINT8版で一括認識します。従来の NeMo と WhisperX も選択できます。`auto` 指定時は NeMo の失敗時に WhisperX へ切り替え、WARNING ログと `/health` に記録します。

| `STT_BACKEND` | 挙動 |
|---|---|
| `kanaria` (既定) | Kanaria v1.0。FP32 GPU エンコーダー、CPU フォールバック |
| `parakeet` | 日本語 Parakeet 会話版。一括認識 |
| `haas` | Haas 日本語モデル。一括認識 |
| `auto` | NeMo を使い、失敗したら WhisperX へフォールバック |
| `nemo` | NeMo のみ。失敗は失敗として扱う |
| `whisperx` | WhisperX のみ(移植前と同じ挙動) |

```bash
STT_BACKEND=whisperx ./ttllm/run.sh     # 旧バックエンドを強制
curl -s localhost:8001/health | jq .stt # どちらが実際に使われているか
```

旧構成の NeMo と WhisperX の比較では、短い会話文なら**両者の転写は一致**し、NeMo が 2〜3 倍速い一方、**長く固有名詞の多い発話では
WhisperX の方が正確**です。実測値は [`docs/STT移植_PHASE3.md`](./docs/STT移植_PHASE3.md)。

### ストリーミング STT(任意)

`STT_BACKEND=nemo` または `auto` の NeMo は cache-aware ストリーミングにも対応しています。発話中からブラウザが生 PCM を
WebSocket で送るので、**発話の長さによらず、話し終えてから 50〜100ms で転写が確定**します
(一括経路は 250〜550ms で、発話が長いほど伸びます)。

**既定は off** です。ビューアの URL に `?stt=stream` を付けるか、
`localStorage.sttStreaming = "1"` で永続化します:

```
http://localhost:8000/zundamon.html?stt=stream
```

一括経路は一切変更していないので、off のときや使えないとき(WhisperX バックエンド稼働中など)は
従来どおり動きます。

詳細なセットアップは各サブディレクトリの `READMEJ.md` を参照:
`ttllm/READMEJ.md` / `vtt/READMEJ.md` / `three-vrm/READMEJ.md` / `voicevox/READMEJ.md` /
`whisperX-rocm/READMEJ.md`。

## git clone から ./start_all.sh でコテコが喋るまでの手順

## 1. リポジトリと依存物の取得

本体リポジトリには `whisperX-rocm` / `Speech` / `llama.cpp` をシンボリックリンクで参照する構造になっているので、まず本体と依存物を **ホームディレクトリ直下** に並べて配置します。

```bash
cd ~
git clone https://github.com/kotetsuy/AIassistant.git
git clone https://github.com/ggml-org/llama.cpp.git

# NeMo Speech — STT バックエンドの一つ。ROCm 対応差分は rocm-inference
# ブランチにしか入っていないので、必ずこのブランチを取得すること。
git clone -b rocm-inference https://github.com/kotetsuy/Speech.git
```

フォールバック STT 用に、WhisperX の ROCm フォークと CTranslate2 の ROCm フォークも別途必要です:

```bash
mkdir -p ~/whisperx && cd ~/whisperx
git clone https://github.com/<your_whisperx_rocm_fork>/whisperX-rocm.git
git clone https://github.com/<your_ctranslate2_rocm_fork>/ctranslate2-rocm.git
```

> :pencil: `whisperX-rocm` は `~/whisperx/whisperX-rocm` に置きます (AIassistant 側の
> `whisperX-rocm` はそこへのシンボリックリンク)。ttllm の `run.sh` / `install.sh` もこのパスを
> 既定にしています。以前は `~/AIzunda/whisperX-rocm` に置いていましたが、OS 更新 (Ubuntu
> 26.04 / system python 3.14) で旧 venv が壊れたため `~/whisperx` 側に統一しました。
> リンク先を変える場合は `ln -sfn <path> whisperX-rocm` を変更してください。

こちらも参照してください

https://qiita.com/kotetsu_yama/items/449e0d0527ab3a233fb8

---

ROCm 10 の移行・検証は [docs/ROCM10.md](docs/ROCM10.md) を参照してください。
音声互換性のため、以下の PyTorch / torchaudio 2.8 固定は維持します。

## 2. CTranslate2-ROCm をソースビルド

`faster-whisper` が呼ぶ CTranslate2 を ROCm/HIP 対応でビルドします。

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

`/usr/local/lib/libctranslate2.so` が入れば成功です。

> :warning: CMake 4.x では同梱 `third_party/cpu_features` の `cmake_minimum_required`
> が古すぎて configure が失敗します。上記の `-DCMAKE_POLICY_VERSION_MINIMUM=3.5` が必須です。

---

## 3. WhisperX-ROCm 用の venv を作る

```bash
cd ~/whisperx/whisperX-rocm
uv venv && uv pip install -e .   # venv は .python-version により 3.12

# uv pip install -e . は既定で NVIDIA CUDA 版 torch を入れてしまうので、
# gfx1151 専用の ROCm ホイールに差し替える (下の「PyTorch (ROCm)」参照)
uv pip uninstall torch torchaudio
uv pip install \
  --index-url https://repo.amd.com/rocm/whl/gfx1151/ \
  --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match --prerelease allow \
  torch==2.8.0+rocm7.12.0 torchaudio==2.8.0a0+rocm7.12.0

# ROCm 版 ctranslate2 の Python バインディングを再インストール
rm -rf .venv/lib/python3.12/site-packages/ctranslate2*
export CTRANSLATE2_ROOT=/usr/local
uv pip install --reinstall --no-deps pybind11 ~/whisperx/ctranslate2-rocm/python
```

> :warning: **PyTorch (ROCm) は gfx1151 専用インデックスを使うこと。**
> 汎用の `whl-multi-arch` 版は実行時に `hipErrorInvalidImage`
> (`kpack_load_code_object failed`) で全 GPU 操作が落ちます。また **torchaudio は 2.9 未満**
> に固定します (pyannote が `torchaudio.info` / `AudioMetaData` を使うが 2.9 で削除された)。
> これらのホイールは cp310 が無いため venv は Python 3.11+ が必須です。

> :warning: **`HSA_OVERRIDE_GFX_VERSION` は設定しないこと。**
> gfx1151 版 PyTorch ホイール・CTranslate2-ROCm・llama.cpp のいずれも gfx1151
> ネイティブビルドなので、arch を override すると壊れます。シェルの profile などから
> export されている場合に備えて `start_all.sh` と `ttllm/run.sh` で明示的に `unset` しています。

確認:

```bash
.venv/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available())"
# → CUDA: True  (ROCm の HIP レイヤーが CUDA API を翻訳している)
.venv/bin/python -c "import torch; import ctranslate2; print(ctranslate2.__version__)"
```

---

## 4. llama.cpp を ROCm 対応でビルド

Qwen4-35B-A3B の GGUF を読み込むには、`qwen4exp` と `draft-dflash2` に対応した llama.cpp が必要です。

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

ビルド後の確認:

```bash
./bin/llama-server --version
./bin/llama-server --help 2>&1 | grep draft-dflash2
```

既定の投機デコードには `--spec-type draft-dflash2` を使います。動作確認したビルドは `b13407-26c4f74c7` です。

---

## 5. Qwen4 と DFlash2 のモデルを配置

本体の Q4_K 3 分割ファイルを `~/qwen4/` に、ドラフトの Q8_0 を `~/qwen4/MTP/` に置きます。
`start_all.sh` は本体の先頭ファイルを `-m`、ドラフトを `-md` に指定します。
ファイル名は `dflash-` で始まりますが、このモデルの方式は `draft-dflash2` です。

```bash
ls -lh ~/qwen4/Qwen4-35B-A3B-Q4_K-0000{1,2,3}-of-00003.gguf
ls -lh ~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf
```

---

## 6. AIassistant 内のシンボリックリンクを張る

`~/AIassistant` 配下から `llama.cpp` / `whisperX-rocm` / `Speech` を相対パスで
参照できるようにします。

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

`Speech` は **`rocm-inference` ブランチ**である必要があります。NeMo の ROCm 対応差分は
このブランチにしか無く、無いとモデルのロードに失敗します。`start_all.sh` はシンボリック
リンクの存在を、`ttllm/install.sh` はブランチを確認します。

```bash
git -C ~/Speech branch --show-current   # rocm-inference
```

---

## 7. 共用 venv を構築

```bash
cd ~/AIassistant/ttllm
./install.sh
```

**`ttllm/.venv`** が作られ、**2 つの STT バックエンドとブリッジと three-vrm** がすべてここに入ります:

- `torch==2.8.0+rocm7.12.0`(gfx1151 専用 wheel インデックス)
  — WhisperX が `torchaudio<2.9` を要求するため 2.8 系に固定。NeMo は `>=2.6` なので問題ない
- `whisperx` とローカルビルドの ROCm 版 `ctranslate2`
- `nemo-toolkit[asr]`(`Speech` シンボリックリンク経由)
- `fastapi` / `uvicorn` / `httpx` / `python-multipart` / `pydantic` / `aiohttp`

`ttllm/install.sh` は Kanaria v1.0 の ONNX ファイルを `bench/models/kanaria/onnx/v1_0/` に取得し、NeMo も事前にキャッシュします。初回の `/warmup` では MIGraphX が GPU 用エンコーダーをコンパイルするため、数分かかることがあります。

場所を変えたい場合は `TTLLM_VENV` で上書きできます。`~/whisperx/whisperX-rocm/.venv` の
単体 venv はそのまま残ります(これは別に作られる追加の venv です)。

> :pencil: **three-vrm も同じ venv の python で起動します。** system python (Ubuntu 26.04 は
> 3.14) には `aiohttp` が無いため、`start_all.sh` は `$TTLLM_VENV/bin/python server.py`
> で three-vrm を起動します。`install.sh` が `aiohttp` も入れますが、別の方法で venv を
> 作った場合は:
>
> ```bash
> VIRTUAL_ENV=~/AIassistant/ttllm/.venv uv pip install aiohttp
> ```
>
> 手で起動する場合も `python3 server.py` ではなく venv の python を使ってください。

---

## 8. VRM モデル (コテコ) を配置

VRoid Studio などで作った VRM 1.0 モデルを置きます:

```bash
mkdir -p ~/AIassistant/vroid
cp /path/to/your_avatar.vrm ~/AIassistant/vroid/koteko.vrm
```

ファイル名を変える場合は以下 2 箇所を合わせて書き換えてください:

```python
# three-vrm/server.py
VRM_DIR = os.path.expanduser("~/AIassistant/vroid")
```
```html
<!-- three-vrm/TalkingHead/zundamon.html -->
const VRM_URL = "http://localhost:8000/vrm/koteko.vrm";
```

サンプルを作りました。自由にお使いください。

https://hub.vroid.com/characters/2782544841139509367

---

## 9. VOICEVOX Docker を取得

```bash
docker pull voicevox/voicevox_engine:cpu-ubuntu20.04-latest
# 起動は start_all.sh が面倒を見るのでここでは pull だけで OK
```

CPU 推論版を使います。GPU は LLM + STT で埋めるので、TTS は CPU が無難。

---

## 10. 一括起動

```bash
cd ~/AIassistant
./start_all.sh
```

VOICEVOX・LLM・ttllm・three-vrm を並行起動し、HTTP health check と STT ウォームアップの完了を待ってからブラウザを開きます:

1. VOICEVOX (Docker, port 50021)
2. llama-server (Qwen4-35B-A3B MoE + DFlash2, port 9931)
3. ttllm ブリッジ (port 8001)
4. STT warmup (`POST /warmup` を叩いて初回のモデルロードを済ませる)
5. three-vrm サーバ (port 8000)
6. Chrome で `http://localhost:8000/zundamon.html` を自動オープン
7. vtt (CLI PTT、任意)

全ウィンドウは tmux セッション `aiassistant` に入っているので、

```bash
tmux attach -t aiassistant   # ログを見る
~/AIassistant/stop_all.sh    # 全部止める
```

で操作できます。

---

## 11. 動作確認

ブラウザが開いたら **画面を一度クリック** して AudioContext を有効化 (Chrome の user-gesture 要件)。右下の 🎤 ボタンの動線:

- **長押し (≥ 250 ms)**: 押している間だけ録音、離すと自動で送信
- **短クリック**: 録音開始 → もう一度クリックで送信

ユーザー発話は薄青、コテコの返答は白の字幕として出ます。初音まで体感 1 秒前後で返ってくれば成功です。

### Kanaria と DFlash2 の動作確認

起動後に一度会話してから、次のコマンドを実行します。

```bash
curl -fsS http://127.0.0.1:8001/health | python3 -m json.tool
tmux capture-pane -p -J -t aiassistant:llama -S -2000 | grep -E 'draft-dflash2|draft acceptance' | tail -5
```

GPU 利用時は `stt.backend` が `kanaria`、`stt.device` が `gpu`、`stt.loaded` が `true` です。
`stt.supports_streaming=false` は一括認識では正常です。`draft acceptance` の `accepted` は、Qwen4 が採用したドラフトトークン数です。

## 一括起動 / 停止

```bash
~/AIassistant/start_all.sh   # 全段起動 + health check + STT warmup + Chrome オープン
~/AIassistant/stop_all.sh    # tmux セッション + VOICEVOX を停止
~/AIassistant/stop_all.sh --keep-voicevox   # VOICEVOX コンテナは残す
```

`start_all.sh` は tmux セッション `aiassistant` を作り、各サービスを別ウィンドウで走らせます。

| window | コマンド |
|---|---|
| 0 voicevox | `docker logs -f voicevox_engine` |
| 1 llama | `llama-server -m ~/qwen4/Qwen4-35B-A3B-Q4_K-00001-of-00003.gguf -md ~/qwen4/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf -ngl 999 -ngld 999 -fa on -c 32768 -np 1 --spec-type draft-dflash2 --spec-draft-n-max 3 --host 127.0.0.1 --port 9931` |
| 2 ttllm | `ttllm/run.sh` (uvicorn) |
| 3 three-vrm | `python3 three-vrm/server.py` |
| 4 vtt | `vtt/run.sh --device USB` (CLI PTT, 任意) |

ログを見る: `tmux attach -t aiassistant`  
全部落とす: `~/AIassistant/stop_all.sh`

LLM のモデルロードと STT のロード・初回推論を並行して実行します。
全サービスの HTTP health check と `/warmup` の成功後に Chrome を開きます。
起動ログには経過秒数と全サービスの準備完了時間が表示されます。
STT ウォームアップに失敗した場合は起動失敗として通知します。

## ブラウザでの使い方

1. `start_all.sh` が自動で Chrome を開く (`http://localhost:8000/zundamon.html`)
2. 画面を一度クリックして AudioContext を有効化 (ブラウザの user-gesture 要件)
3. 右下の **🎤 ボタン**
   - **長押し (≥ 250ms)** : 押している間だけ録音、離すと送信
   - **短クリック** : 録音開始 → もう一度クリックで送信
4. ユーザー発話は薄青の字幕、コテコの返答は白の字幕として表示

## 次に読むもの

- **技術解説 / チューニング**: [`TECHNICALJ.md`](./TECHNICALJ.md)
  (レイテンシ最適化、MTP と MoE の選択、エンドポイント仕様、VRM 演出、既知の制約、トラブルシュート、まとめ)
- 各コンポーネントの詳細: `ttllm/READMEJ.md` / `three-vrm/READMEJ.md` /
  `voicevox/READMEJ.md` / `vtt/READMEJ.md` / `qwen3.6/READMEJ.md`
</content>
</invoke>
