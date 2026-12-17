#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
venv="$PWD/.venv-kanaria"
model="$PWD/../bench/models/kanaria"
if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.12 "$venv"
fi
uv pip install --python "$venv/bin/python" -r requirements-kanaria.txt
uv pip check --python "$venv/bin/python"
files=(onnx/v1_0/{encoder.onnx,encoder.q8.onnx,decoder.onnx,joiner.onnx,tokens.txt})
for file in "${files[@]}"; do
    if [[ ! -s "$model/$file" ]]; then
        uvx --from huggingface-hub hf download Parakeet-Inc/kanaria --revision v1.0 \
            "${files[@]}" --local-dir "$model"
        break
    fi
done
