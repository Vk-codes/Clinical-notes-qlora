#!/usr/bin/env bash
# Merged HF model -> f16 GGUF -> Q4_K_M GGUF, with a pinned llama.cpp release.
# LLAMA_BUILD=ubuntu-x64 (CPU) works anywhere; ubuntu-vulkan-x64 etc. for GPU.
set -euo pipefail
TAG=b13642
BUILD=${LLAMA_BUILD:-ubuntu-x64}

mkdir -p llama.cpp
if [ ! -d llama.cpp/bin ]; then
  curl -fL "https://github.com/ggml-org/llama.cpp/releases/download/$TAG/llama-$TAG-bin-$BUILD.tar.gz" -o llama.cpp/bin.tar.gz
  mkdir llama.cpp/bin && tar -xzf llama.cpp/bin.tar.gz -C llama.cpp/bin --strip-components=1
fi
# The convert script is not in the binary release, so take it from the same tag.
[ -d llama.cpp/src ] || git clone --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp llama.cpp/src

python 04_export.py
python llama.cpp/src/convert_hf_to_gguf.py outputs/merged --outtype f16 --outfile outputs/notes-f16.gguf
llama.cpp/bin/llama-quantize outputs/notes-f16.gguf outputs/notes-Q4_K_M.gguf Q4_K_M
rm outputs/notes-f16.gguf
ls -lh outputs/*.gguf
