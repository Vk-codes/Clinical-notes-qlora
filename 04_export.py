"""Merge the LoRA adapter into the 16-bit base weights (on CPU, about 4 GB of RAM).
export_gguf.sh then turns the result into GGUF."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

# Merge into the 16-bit weights, not the 4-bit ones used in training: merging into
# already-quantised weights would lose precision twice (here and in the Q4_K_M step).
base = AutoModelForCausalLM.from_pretrained("unsloth/Qwen2.5-1.5B-Instruct", dtype=torch.float16)
model = PeftModel.from_pretrained(base, "outputs/adapter").merge_and_unload()
model.save_pretrained("outputs/merged")
AutoTokenizer.from_pretrained("outputs/adapter").save_pretrained("outputs/merged")
