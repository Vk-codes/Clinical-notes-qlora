"""Generate notes for the held-out test set and score them.

  python 03_evaluate.py --name base      --model unsloth/Qwen2.5-1.5B-Instruct
  python 03_evaluate.py --name finetuned --model outputs/adapter
  python 03_evaluate.py --name gguf_q4   --server http://127.0.0.1:8080   # llama-server
  python 03_evaluate.py --name base --score-only                          # re-score saved outputs
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean

from rouge_score import rouge_scorer

from common import AGE_RE, FIELDS, NAME_RE, build_messages, numbers, parse_note, parse_note_lenient, read_jsonl, write_jsonl
from drugs import find_drugs

MAX_NEW_TOKENS = 1536


def generate_local(rows, model_path, batch_size, repetition_penalty):
    import torch
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(model_path, max_seq_length=8192, load_in_4bit=True)
    FastLanguageModel.for_inference(model)
    tokenizer.padding_side = "left"
    # Batch conversations of similar length together, to waste less padding.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["dialogue"]))
    outputs = [None] * len(rows)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        prompts = [tokenizer.apply_chat_template(build_messages(rows[i]["dialogue"]), tokenize=False,
                                                 add_generation_prompt=True) for i in idx]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 repetition_penalty=repetition_penalty)
        texts = tokenizer.batch_decode(out[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        for i, text in zip(idx, texts):
            outputs[i] = text
        print(f"{min(start + batch_size, len(rows))}/{len(rows)}", flush=True)
    return outputs


def generate_server(rows, url, repetition_penalty):
    """Same prompts through llama-server's OpenAI-compatible endpoint."""
    def one(row):
        body = {"messages": build_messages(row["dialogue"]), "temperature": 0, "max_tokens": MAX_NEW_TOKENS,
                "repeat_penalty": repetition_penalty, "repeat_last_n": 8192}
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as resp:
            return json.load(resp)["choices"][0]["message"]["content"]

    outputs = []
    with ThreadPoolExecutor(4) as pool:
        for i, text in enumerate(pool.map(one, rows), 1):
            outputs.append(text)
            print(f"{i}/{len(rows)}", flush=True)
    return outputs


def score(rows):
    """rows: id, dialogue, note (reference), output (raw model text)."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge = lambda ref, pred: scorer.score(ref, pred)["rougeL"].fmeasure
    joined = lambda note: "\n".join(note[f] for f in FIELDS)

    overall, by_field = [], {f: [] for f in FIELDS}
    ages = invented_ages = surnames = invented_surnames = 0
    said = recalled = unsupported = mentioned = notes_with_unsupported = 0
    for r in rows:
        pred = parse_note_lenient(r["output"])
        # Unparseable output is still scored as raw text, so the headline ROUGE-L
        # measures content and the JSON columns measure format.
        overall.append(rouge(joined(r["note"]), joined(pred) if pred else r["output"]))
        for f in FIELDS:
            if r["note"][f]:  # skip fields the reference note does not have
                by_field[f].append(rouge(r["note"][f], pred[f]) if pred else 0.0)

        if age := AGE_RE.search(r["output"]):
            ages += 1
            invented_ages += age.group(1) not in numbers(r["dialogue"])
        if name := NAME_RE.search(r["output"]):
            surnames += 1
            invented_surnames += name.group(1).lower() not in r["dialogue"].lower()

        in_dialogue = find_drugs(r["dialogue"])
        in_output = find_drugs(r["output"])
        expected = find_drugs(r["note"]["medications"]) & in_dialogue
        said += len(expected)
        recalled += len(expected & find_drugs(pred["medications"] if pred else ""))
        mentioned += len(in_output)
        unsupported += len(in_output - in_dialogue)
        notes_with_unsupported += bool(in_output - in_dialogue)

    n = len(rows)
    return {
        "n": n,
        "valid_json_strict": round(sum(parse_note(r["output"]) is not None for r in rows) / n, 3),
        "valid_json_lenient": round(sum(parse_note_lenient(r["output"]) is not None for r in rows) / n, 3),
        "rougeL_f1": round(mean(overall), 3),
        "rougeL_f1_by_field": {f: round(mean(v), 3) for f, v in by_field.items()},
        "medication_recall": round(recalled / said, 3),
        "drug_mentions": mentioned,
        "drug_mentions_not_in_dialogue": unsupported,
        "notes_with_unsupported_drug": notes_with_unsupported,
        "notes_stating_age": ages,
        "ages_not_in_dialogue": invented_ages,
        "notes_stating_surname": surnames,
        "surnames_not_in_dialogue": invented_surnames,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--model")
    p.add_argument("--server")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, help="smoke test: only the first N examples, nothing is saved")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()

    pred_path = Path(f"results/predictions_{args.name}.jsonl")
    test = read_jsonl(f"data/{args.split}.jsonl")[: args.limit]
    if args.score_only:
        outputs = [r["output"] for r in read_jsonl(pred_path)]
    else:
        start = time.time()
        outputs = (generate_server(test, args.server, args.repetition_penalty) if args.server else
                   generate_local(test, args.model, args.batch_size, args.repetition_penalty))
        print(f"generated in {(time.time() - start) / 60:.1f} min")
        if args.limit:
            print("\n---\n".join(outputs))
            return
        write_jsonl(pred_path, [{"id": r["id"], "output": o} for r, o in zip(test, outputs)])

    metrics = score([{**r, "output": o} for r, o in zip(test, outputs, strict=True)])
    Path(f"results/metrics_{args.name}.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
