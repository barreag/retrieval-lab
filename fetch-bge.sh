#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p data
staging=$(mktemp -d data/.bge.XXXXXX)
trap 'rm -rf -- "$staging"' EXIT
base=https://huggingface.co/Xenova/bge-reranker-base/resolve/280bcc27a84e0b898c251e06fddb25171bd9b101
for file in tokenizer.json onnx/model_quantized.onnx; do
    curl -fsSL --retry 3 "$base/$file" -o "$staging/${file##*/}"
done
(cd "$staging" && sha256sum -c ../../bge.sha256)
mkdir -p data/bge
mv "$staging/model_quantized.onnx" "$staging/tokenizer.json" data/bge/
