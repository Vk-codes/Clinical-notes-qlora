"""Download ACI-Bench and map each reference note to the five-field JSON schema.

The mapping is rule-based (section headers), so no LLM-written text enters the labels.
"""
import csv
import io
import re
import urllib.request
from pathlib import Path

from common import AGE_RE, FIELDS, NAME_RE, numbers, write_jsonl
from drugs import extract_medications

# Pinned commit, so the data cannot change under us. License: CC BY 4.0.
BASE_URL = ("https://raw.githubusercontent.com/wyim/aci-bench/"
            "b909b2bb9cf1d19de08df15cddde7bd0179665e4/data/challenge_data/")
SPLITS = {
    "train": ["train", "clef_taskC_test3"],
    "val": ["valid"],
    "test": ["clinicalnlp_taskB_test1", "clinicalnlp_taskC_test2"],  # held out
}

HEADER_RE = re.compile(r"^(?=.*[A-Z]{2})[A-Z][A-Z &/,()'-]+:?$")
LABELS = (r"(Medical Reasoning|Medical Treatment|Additional Testing|Specialist Referrals?"
          r"|Patient Education and Counseling|Patient Agreements|Follow up):")
LABEL_RE = re.compile(LABELS + r"\s*(.*)$", re.I)


def clean(line):
    line = line.replace("\u202f", " ").replace("\xa0", " ").replace("\u200b", "").replace("’", "'")
    line = line.replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", line).strip(" •\t")


def split_sections(note):
    """[(HEADER, [lines])] - headers are the all-caps lines."""
    sections = []
    for raw in note.splitlines():
        line = clean(raw)
        if not line:
            continue
        if HEADER_RE.match(line):
            sections.append((line.rstrip(":"), []))
        elif sections:
            sections[-1][1].append(line)
    return sections


def join(lines):
    """Join lines into one paragraph, making sure each line ends like a sentence."""
    return " ".join(l if l[-1] in ".:;!?," else l + "." for l in lines)


def split_assessment_plan(lines, default):
    """Route the per-problem labels used inside assessment/plan sections:
    'Medical Reasoning' -> assessment, the action labels -> plan. Unlabelled
    lines go to `default`, the field the section header points to."""
    out, problem = {"assessment": [], "plan": []}, ""
    # A few notes put two labels on one line; start a new line at each label.
    lines = [p for l in lines for p in re.sub(r"\s*-?\s*(?=" + LABELS + ")", "\n", l, flags=re.I).split("\n") if p]
    for line in lines:
        m = LABEL_RE.match(line)
        if not m:
            line = re.sub(r"^\d+\.\s*", "", line)
            out[default].append(line)
            problem = line.strip(".") if len(line.split()) <= 8 else ""
            continue
        label, text = m.group(1).lower(), m.group(2)
        if not text or label == "patient agreements":  # boilerplate: "patient understands and agrees"
            continue
        if label == "medical reasoning":
            out["assessment"].append(text)
        else:
            out["plan"].append(f"{problem}: {text}" if problem and default != "plan" else text)
            problem = ""  # name the problem once, on its first plan item
    return out


def to_fields(note):
    out = {f: [] for f in FIELDS}
    sections = split_sections(note)
    hpi_headers = ("HISTORY OF PRESENT ILLNESS", "HPI", "SUBJECTIVE")
    has_hpi = any(h in hpi_headers for h, _ in sections)
    for header, lines in sections:
        if not lines:
            continue
        if header in ("CHIEF COMPLAINT", "CC"):
            out["chief_complaint"] += lines
        elif header in hpi_headers:
            out["history"] += lines
        elif header.startswith("REVIEW OF S") and not has_hpi:
            # Notes without an HPI section keep the symptom story here.
            out["history"].append(join(lines))
        elif "HISTORY" in header or header == "ALLERGIES":
            out["history"].append(f"{header.capitalize()}: {join(lines)}")
        elif "MEDICATIONS" in header:
            out["medications"] += [l.rstrip(".") for l in lines]
        elif header in ("ASSESSMENT AND PLAN", "ASSESSMENT", "IMPRESSION", "PLAN", "INSTRUCTIONS"):
            default = "plan" if header in ("PLAN", "INSTRUCTIONS") else "assessment"
            for field, items in split_assessment_plan(lines, default).items():
                out[field] += items
        # Exam, vitals and results have no field in the schema: dropped.
    fields = {f: join(out[f]) for f in FIELDS if f != "medications"}
    meds = "; ".join(out["medications"]) or extract_medications(note)
    return {f: meds if f == "medications" else fields[f] for f in FIELDS}


def remove_unsupported_identity(note, dialogue):
    """Remove the patient's age and name from a note when the conversation never states them.

    The ACI-Bench note writers had chart data the model does not see: 43% of the ages and 73%
    of the surnames in our training notes are not in the conversation. Left in, they teach the
    model to invent demographics."""
    spoken_numbers, spoken = numbers(dialogue), dialogue.lower()
    surnames = {m.group(1) for text in note.values() for m in NAME_RE.finditer(text)}
    unsaid = [s for s in surnames if s.lower() not in spoken]

    def fix(text):
        text = AGE_RE.sub(lambda m: m.group(0) if m.group(1) in spoken_numbers else "", text)
        for surname in unsaid:
            text = re.sub(r"(?:(?:Mr|Mrs|Ms|Miss|Dr)\.? )?(?:[A-Z][a-z]+ )?\b" + surname + r"\b", "the patient", text)
        text = re.sub(r"  +", " ", text)
        text = re.sub(r"\ban (?=male|female|pleasant)", "a ", text)  # "an 80-year-old male" -> "a male"
        return re.sub(r"(^|[.!?] )the patient", r"\1The patient", text)

    return {f: fix(t) for f, t in note.items()}


def main():
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    for split, names in SPLITS.items():
        rows, dropped = [], []
        for name in names:
            path = Path(f"data/raw/{name}.csv")
            if not path.exists():
                urllib.request.urlretrieve(BASE_URL + name + ".csv", path)
            for r in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8-sig"))):
                note = to_fields(r["note"])
                # Without these the reference is unusable. A missing chief complaint is
                # tolerated in test (that field is skipped when scoring) but not in
                # training, where it would teach the model to leave the field blank.
                required = ["history", "assessment", "plan"] + (["chief_complaint"] if split != "test" else [])
                if not all(note[f] for f in required):
                    dropped.append(r["encounter_id"])
                    continue
                dialogue = "\n".join(clean(l) for l in r["dialogue"].splitlines() if l.strip())
                if split != "test":  # the test references stay exactly as written
                    note = remove_unsupported_identity(note, dialogue)
                rows.append({"id": r["encounter_id"], "source": r["dataset"], "dialogue": dialogue, "note": note})
        write_jsonl(f"data/{split}.jsonl", rows)
        empty = {f: sum(not r["note"][f] for r in rows) for f in FIELDS}
        print(f"{split}: {len(rows)} kept, dropped {dropped}, empty fields {empty}")


if __name__ == "__main__":
    main()
