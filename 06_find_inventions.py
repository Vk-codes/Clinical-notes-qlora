"""List candidate invented facts in the fine-tuned outputs, for manual review.

This only narrows the search: it flags drugs, numbers and capitalised names that are in an
output but not in the conversation. The five examples in the README were then picked by
reading the conversations.
"""
import re

from common import FIELDS, numbers, parse_note_lenient, read_jsonl
from drugs import find_drugs

def names(text):
    """Capitalised words that do not start a sentence."""
    return {m.lower() for m in re.findall(r"(?<=[a-z,] )([A-Z][a-z]{3,})", text)}


if __name__ == "__main__":
    dialogues = {r["id"]: r["dialogue"] for r in read_jsonl("data/test.jsonl")}
    for row in read_jsonl("results/predictions_finetuned.jsonl"):
        dialogue = dialogues[row["id"]]
        note = parse_note_lenient(row["output"])
        text = " ".join(note[f] for f in FIELDS) if note else row["output"]
        flags = {
            "drugs": find_drugs(text) - find_drugs(dialogue),
            "numbers": numbers(text) - numbers(dialogue),
            "names": {n for n in names(text) if n not in dialogue.lower()},
        }
        if any(flags.values()):
            print(row["id"], {k: sorted(v) for k, v in flags.items() if v})
