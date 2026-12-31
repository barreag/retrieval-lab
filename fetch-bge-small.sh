#!/bin/bash
set -eu
cd "$(dirname "$0")"
mkdir -p data
staging=$(mktemp -d data/.bge-small.XXXXXX)
trap 'rm -rf -- "$staging"' EXIT
base=https://huggingface.co/Xenova/bge-small-en-v1.5/resolve/ea104dacec62c0de699686887e3f920caeb4f3e3
for file in tokenizer.json onnx/model_quantized.onnx; do
    curl -fsSL --retry 3 "$base/$file" -o "$staging/${file##*/}"
done
(cd "$staging" && sha256sum -c ../../bge-small.sha256)
mkdir -p data/bge-small
mv "$staging/model_quantized.onnx" "$staging/tokenizer.json" data/bge-small/
