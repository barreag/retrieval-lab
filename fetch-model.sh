#!/bin/bash
set -eu
mkdir -p data
base=https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/751bff37182d3f1213fa05d7196b954e230abad9
for f in tokenizer.json onnx/model_quantized.onnx; do
    curl -fsSL --retry 3 "$base/$f" -o "data/${f##*/}"
done
sha256sum -c model.sha256
