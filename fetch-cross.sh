#!/bin/bash
set -eu
mkdir -p data/cross
base=https://huggingface.co/Xenova/ms-marco-MiniLM-L-6-v2/resolve/a09144355adeed5f58c8ed011d209bf8ee5a1fec
for f in tokenizer.json onnx/model_quantized.onnx; do
    curl -fsSL --retry 3 "$base/$f" -o "data/cross/${f##*/}"
done
sha256sum -c cross.sha256
