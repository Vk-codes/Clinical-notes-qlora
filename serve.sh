#!/usr/bin/env bash
# OpenAI-compatible server on localhost:8080. 4 slots x 8192 tokens of context each.
exec llama.cpp/bin/llama-server -m outputs/notes-Q4_K_M.gguf -c 32768 -np 4 --host 127.0.0.1 --port 8080 "$@"
