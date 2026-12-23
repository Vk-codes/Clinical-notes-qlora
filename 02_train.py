"""QLoRA fine-tune with Unsloth. Writes the adapter and results/train_stats.json."""
import json
import time

import unsloth  # noqa: F401  (must be imported before trl/transformers so its patches apply)
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only

from common import build_messages, read_jsonl

BASE_MODEL = "unsloth/Qwen2.5-1.5B-Instruct"
MAX_SEQ_LEN = 6144
LORA_RANK = 16
LEARNING_RATE = 2e-4
EPOCHS = 4
SEED = 42

model, tokenizer = FastLanguageModel.from_pretrained(BASE_MODEL, max_seq_length=MAX_SEQ_LEN, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_RANK,
    lora_alpha=LORA_RANK,
    lora_dropout=0,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth",
    random_state=SEED,
)


def load(split):
    texts = [tokenizer.apply_chat_template(build_messages(r["dialogue"], r["note"]), tokenize=False)
             for r in read_jsonl(f"data/{split}.jsonl")]
    # Drop, never truncate: a truncated example would teach the model to emit broken JSON.
    kept = [t for t in texts if len(tokenizer(t).input_ids) <= MAX_SEQ_LEN]
    print(f"{split}: {len(kept)}/{len(texts)} examples fit in {MAX_SEQ_LEN} tokens")
    return Dataset.from_dict({"text": kept})


train_ds, val_ds = load("train"), load("val")

trainer = SFTTrainer(
    model=model,
    processing_class=tokenizer,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    args=SFTConfig(
        output_dir="outputs/checkpoints",
        dataset_text_field="text",
        max_length=MAX_SEQ_LEN,
        packing=False,  # Unsloth packs by default and then changes the batch settings below
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=EPOCHS,
        learning_rate=LEARNING_RATE,
        warmup_steps=5,
        lr_scheduler_type="cosine",
        weight_decay=0.01,
        optim="adamw_8bit",
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=EPOCHS,
        load_best_model_at_end=True,  # keep the epoch with the lowest validation loss
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=SEED,
        report_to="none",
    ),
)
# Compute the loss on the JSON note only, not on the prompt and conversation.
trainer = train_on_responses_only(
    trainer, instruction_part="<|im_start|>user\n", response_part="<|im_start|>assistant\n")

torch.cuda.reset_peak_memory_stats()
start = time.time()
trainer.train()
minutes = (time.time() - start) / 60

model.save_pretrained("outputs/adapter")
tokenizer.save_pretrained("outputs/adapter")

evals = [{"epoch": h["epoch"], "eval_loss": h["eval_loss"]} for h in trainer.state.log_history if "eval_loss" in h]
stats = {
    "base_model": BASE_MODEL, "lora_rank": LORA_RANK, "lora_alpha": LORA_RANK,
    "learning_rate": LEARNING_RATE, "epochs": EPOCHS, "batch_size": 1, "grad_accumulation": trainer.args.gradient_accumulation_steps,
    "max_seq_len": MAX_SEQ_LEN, "train_examples": len(train_ds), "val_examples": len(val_ds),
    "steps": trainer.state.global_step,
    "training_minutes": round(minutes, 1),
    "peak_vram_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2),
    "peak_vram_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024**3, 2),
    "gpu": torch.cuda.get_device_name(0),
    "val_loss_by_epoch": evals,
    "best_checkpoint": trainer.state.best_model_checkpoint,
    "log_history": trainer.state.log_history,
}
with open("results/train_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
print(json.dumps({k: v for k, v in stats.items() if k != "log_history"}, indent=2))
