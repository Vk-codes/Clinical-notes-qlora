"""Shared pieces: the output schema, the prompt, and JSON validation."""
import json
import re

FIELDS = ["chief_complaint", "history", "medications", "assessment", "plan"]

SYSTEM_PROMPT = """You are a clinical documentation assistant. Read the doctor-patient conversation and write a clinical note.

Reply with one JSON object and nothing else. It must have exactly these five string fields:
- "chief_complaint": the main reason for the visit, in a few words
- "history": history of present illness, plus relevant medical, surgical, family and social history and allergies
- "medications": medications the patient takes or is prescribed, separated by "; "
- "assessment": the doctor's diagnoses and clinical reasoning
- "plan": treatment, tests, referrals, follow-up and patient instructions

Use only facts stated in the conversation. If something is not mentioned, use an empty string."""


def build_messages(dialogue, note=None):
    """Chat messages for one encounter. `note` (a dict) is added only for training."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Conversation:\n{dialogue}"},
    ]
    if note is not None:
        messages.append({"role": "assistant", "content": json.dumps(note, ensure_ascii=False)})
    return messages


def parse_note(text):
    """Strict check: the whole reply must be a JSON object with exactly the five
    fields, all strings. Returns the dict, or None if it fails."""
    try:
        note = json.loads(text.strip())
    except json.JSONDecodeError:
        return None
    if not isinstance(note, dict) or set(note) != set(FIELDS):
        return None
    return note if all(isinstance(v, str) for v in note.values()) else None


def parse_note_lenient(text):
    """Forgiving version: strips code fences / surrounding prose, accepts lists or
    nested values and flattens them to text. Used so the base model's ROUGE is not
    zeroed by formatting alone. Returns the dict, or None."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        note = json.loads(text[start : end + 1], strict=False)
    except json.JSONDecodeError:
        return None
    if not isinstance(note, dict) or not set(FIELDS) <= set(note):
        return None
    return {f: flatten(note[f]) for f in FIELDS}


def flatten(value):
    if value is None:
        return ""
    if isinstance(value, dict):
        return "; ".join(f"{k}: {flatten(v)}" for k, v in value.items())
    if isinstance(value, list):
        return "; ".join(flatten(v) for v in value)
    return str(value)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


UNITS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split())}
TENS = {w: 10 * i for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split(), 2)}


def numbers(text):
    """Numbers in the text, as digit strings. Spoken numbers ('twenty five', 'one twenty') are
    expanded generously, because a missed match here would be a false alarm."""
    found = {n.rstrip(".").replace(",", "") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}
    words = re.findall(r"[a-z]+", text.lower())
    for i, w in enumerate(words):
        nxt = words[i + 1] if i + 1 < len(words) else ""
        value = UNITS.get(w, TENS.get(w))
        if value is None:
            continue
        found.add(str(value))
        if w in TENS and UNITS.get(nxt, 99) < 10:
            value += UNITS[nxt]
            found.add(str(value))
        if nxt in ("hundred", "thousand"):
            found.add(str(value * (100 if nxt == "hundred" else 1000)))
        if w in UNITS and nxt in TENS:  # "one twenty" = 120, "one twenty five" = 125
            after = words[i + 2] if i + 2 < len(words) else ""
            base = UNITS[w] * 100 + TENS[nxt]
            found |= {str(base), str(base + UNITS[after]) if UNITS.get(after, 99) < 10 else str(base)}
    return found


# A stated patient age, and "First Last is/presents/returns" (group 1: age / surname).
AGE_RE = re.compile(r"\b(\d{1,3})[- ](?:years?[- ]old|y\.?o\.?)(?= |,)")
NAME_RE = re.compile(r"\b(?:(?:Mr|Mrs|Ms|Miss|Dr)\.? )?[A-Z][a-z]+ ([A-Z][a-z]+)(?= (?:is|presents|returns)\b)")
