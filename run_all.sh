#!/usr/bin/env bash
# Everything, top to bottom. Needs an NVIDIA GPU with 8 GB, on Linux or WSL2.
set -euo pipefail
BASE=unsloth/Qwen2.5-1.5B-Instruct

python 01_prepare_data.py
python 02_train.py

# Decoding setting, chosen on validation only: 1.1 has the best ROUGE-L.
for rp in 1.0 1.05 1.1; do
  python 03_evaluate.py --name "val_finetuned_rp$rp" --split val --model outputs/adapter --repetition-penalty "$rp" --batch-size 10
done

# Held-out test set.
python 03_evaluate.py --name base      --model "$BASE"         --repetition-penalty 1.1
python 03_evaluate.py --name finetuned --model outputs/adapter --repetition-penalty 1.1
python 06_find_inventions.py > results/invention_candidates.txt

bash export_gguf.sh
bash serve.sh > outputs/server.log 2>&1 &
trap "kill $!" EXIT
until curl -sf http://127.0.0.1:8080/health > /dev/null; do sleep 1; done
python 05_example_request.py
# Slow on CPU (over an hour). I ran this step with the CUDA build of llama.cpp and -ngl 99.
python 03_evaluate.py --name gguf_q4 --server http://127.0.0.1:8080 --repetition-penalty 1.1
