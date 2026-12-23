# Clinical notes from conversations: QLoRA on Qwen2.5-1.5B

Fine-tunes a 1.5B model to turn a doctor-patient conversation into a JSON note with `chief_complaint`, `history`, `medications`, `assessment` and `plan`, then serves it as a 941 MB GGUF with llama.cpp.

- **Adapter:** https://huggingface.co/Vk-codes/clinical-notes-qlora-adapter
- **Hours spent:** to be added

**This is a research demo, not safe for clinical use.** The fine-tuned model still invents facts, including a 100x medication dose error (see [Error analysis](#error-analysis)).

## Results

79 held-out encounters, same prompt for every model. Decoding is greedy with repetition penalty 1.1, except the first column. That column is there because the penalty helps the base model on most scores but hurts its medication scores.

| | Base, no penalty | Base | **Fine-tuned (v2)** | Fine-tuned, Q4_K_M GGUF |
|---|---|---|---|---|
| Valid five-field JSON, strict | 0.0% | 0.0% | **86.1%** | 97.5% |
| Valid five-field JSON, lenient | 53.2% | 97.5% | 86.1% | 97.5% |
| **ROUGE-L F1, whole note** | 0.152 | 0.182 | **0.313** | 0.307 |
| ROUGE-L, chief complaint | 0.269 | 0.527 | 0.643 | 0.694 |
| ROUGE-L, history | 0.103 | 0.121 | 0.275 | 0.283 |
| ROUGE-L, medications | 0.200 | 0.070 | 0.316 | 0.271 |
| ROUGE-L, assessment | 0.088 | 0.153 | 0.306 | 0.347 |
| ROUGE-L, plan | 0.115 | 0.178 | 0.265 | 0.299 |
| Medication recall | 31.3% | 16.0% | 45.8% | 41.2% |
| Drugs not in the conversation / all drug mentions | 1 / 91 | 7 / 128 | 7 / 148 | 3 / 132 |

How to read it:

- **Strict** means the whole reply parses as JSON with exactly the five string fields. **Lenient** also accepts code fences and extra or non-string fields. The base model wraps its JSON in code fences, so its strict score is 0.
- **ROUGE-L** compares the text of all five fields with the reference note. A reply that cannot be parsed is scored as raw text, so the base model is not penalised twice for formatting.
- **Medication recall** is the share of drugs that are in both the conversation and the reference `medications` field and that the model also lists there.
- **Drugs not in the conversation** uses the word list in `drugs.py`. It misses drugs that are not on the list, and it counts a fair paraphrase ("cortisone" for "steroid injection") as unsupported.

What the numbers say:

- Fine-tuning raises ROUGE-L from 0.182 to 0.313 and improves every field. It also makes the raw reply usable as JSON without clean-up.
- It is not better at everything. With code fences stripped, the base model's JSON parses more often (97.5% vs 86.1%).
- Medication recall is below 50%, which is far too low for clinical use.
- Fine-tuning did not reduce unsupported drug mentions (7 of 128 for the base model, 7 of 148 after).
- Quantizing to Q4_K_M costs little: ROUGE-L 0.307 vs 0.313. The GGUF's higher JSON rate is probably not a benefit of quantization, because llama.cpp and Transformers may apply the repetition penalty differently.
- With 79 examples and one training seed, differences of a few points are noise.

## Two problems I found on the way

**1. The training labels taught the model to invent patient details.** The ACI-Bench note writers had chart data that the conversation does not contain: 30 of the 70 ages and 45 of the 62 patient surnames in my training notes are never said. My first model (v1) copied the habit. I removed unsupported ages and names from the training and validation notes and retrained (v2). The test references were not changed.

| Test set, same decoding | v1 (original labels) | v2 (cleaned labels) |
|---|---|---|
| Stated ages that are not in the conversation | **24 of 53** | **0 of 34** |
| Stated patient surnames that are not in the conversation | **34 of 47** | **0 of 10** |
| ROUGE-L | 0.308 | 0.313 |
| Valid JSON | 93.7% | 86.1% |

ROUGE-L barely moves even though v1 made up an age in 24 of 79 notes, so ROUGE alone would have hidden this. To reproduce v1, skip the `remove_unsupported_identity` call in `01_prepare_data.py`.

**2. With plain greedy decoding, the model gets stuck repeating sentences.** v1 produced only 35% valid JSON on the test set because most replies looped until the token limit. Cleaning the labels did not fix this. I picked a repetition penalty on the 19 validation encounters, by ROUGE-L:

| Repetition penalty (v2, validation) | Valid JSON | ROUGE-L |
|---|---|---|
| 1.0 (none) | 26.3% | 0.204 |
| 1.05 | 63.2% | 0.267 |
| **1.1** | **94.7%** | **0.339** |

1.1 is the highest value I tried, so a slightly higher one might do better. I had already seen v1's greedy test results when I decided to run this sweep, but the value itself was chosen on validation only.

## Error analysis

Five invented facts in the fine-tuned model's test outputs. `06_find_inventions.py` lists candidates (drugs, numbers and names that are not in the conversation), and these were then checked against the conversations.

| Encounter | Conversation | Model wrote | Note |
|---|---|---|---|
| D2N122 | "i think it's **seven and a half milligrams** every week" | "Methotrexate **750 mg** weekly" | A 100x dose error on a drug where overdose can be fatal. The spoken number was turned into digits wrongly. This is the most dangerous error I found. |
| D2N139 | Allergies are never mentioned | "Patient reports allergic reactions to **penicillin**" | The same invented allergy is in D2N109, D2N142 and D2N144. Only one training note mentions penicillin, so this probably comes from the base model's idea of what a note contains. |
| D2N107 | "put some ice on it and i **tried two advils** and it did n't help" | "He **denies taking Advil** or iced his area" | The fact is reversed. Every word is on topic, so word-overlap metrics barely notice. |
| D2N157 | A1c: "i thought it was **close to sixty**" / "that's really high" | "His most recent hemoglobin A1c was **6.2%**" | The model replaced an odd value with a plausible one, which hides a result the doctor called really high. |
| D2N108 | "i take **my medication** but i don't check my sugar all the time" | "Patient reports taking **insulin**" | A vague statement became a specific drug, probably because insulin is common in diabetes notes. |

These errors read fluently, and four of the five notes are valid JSON (D2N122 is not), so neither ROUGE nor the JSON check reliably catches them. Omissions are also common, as the medication recall above shows.

## Setup and reproduction

Needs an NVIDIA GPU with 8 GB, on Linux or WSL2, with Python 3.12 and gcc. I ran it on an **RTX 4060 Laptop GPU (8 GB)** under WSL2. I have not tested it on a Colab or Kaggle T4.

```bash
uv venv --managed-python --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
bash run_all.sh
```

(`--managed-python` matters on Ubuntu: Triton needs `Python.h`, which the system Python may not include.)

| Step | File |
|---|---|
| Download ACI-Bench and map notes to JSON | `01_prepare_data.py` |
| QLoRA training | `02_train.py` |
| Generate and score (`--score-only` re-scores saved outputs without a GPU) | `03_evaluate.py` |
| Merge, convert to GGUF, quantize | `04_export.py`, `export_gguf.sh` |
| Serve, send the example request | `serve.sh`, `05_example_request.py` |
| List candidate invented facts | `06_find_inventions.py` |
| Shared prompt and JSON checks, drug list | `common.py`, `drugs.py` |

All raw model outputs are in `results/`.

## Data

[ACI-Bench](https://github.com/wyim/aci-bench) (Yim et al., 2023, CC BY 4.0): 207 role-played visits with full notes, pinned to one commit. I chose it over MTS-Dialog because each MTS-Dialog item covers only one note section, while an ACI-Bench note covers all five fields.

- **Split:** test is the official test1 + test2 (79 kept). Training is the official train + test3 (101 kept). Validation is the official valid set (19 kept). Eight encounters are dropped because a required field is missing.
- **Mapping is rule-based**, from section headers, so no LLM wrote any labels. Combined "assessment and plan" sections are split by their "Medical Reasoning" / "Medical Treatment" labels.
- **Known label noise:** when a note has no medications section, the field is filled by a drug-name and dose search over the note. When it has no history section, the review of systems is used instead. Exam findings, vitals and results have no field in the schema and are dropped.

## Training

| | |
|---|---|
| Base model | `unsloth/Qwen2.5-1.5B-Instruct` |
| Method | QLoRA, 4-bit, Unsloth |
| LoRA rank / alpha / dropout | 16 / 16 / 0 |
| Learning rate | 2e-4, cosine, 5 warmup steps |
| Epochs | 4; epoch 3 kept (lowest validation loss) |
| Batch size | 1 x 4 gradient accumulation, packing off |
| Max sequence length | 6144 tokens, nothing truncated |
| Training time | 9.4 minutes, 104 steps |
| Peak VRAM | 4.2 GB allocated by tensors, 7.9 GB reserved. Unsloth uses free VRAM to cache activations, so the reserved figure depends on the card |
| Validation loss by epoch | 1.101, 1.025, **1.009**, 1.016 |

I chose the 1.5B model over the 3B for its smaller memory footprint, which matters on glasses, and its Apache 2.0 license. Qwen2.5-3B has a non-commercial research license.

## Serving

`export_gguf.sh` merges the adapter into the 16-bit weights, converts to GGUF and quantizes to Q4_K_M with a pinned llama.cpp release (b13642). The model runs locally, so no conversation has to leave the device.

```bash
bash serve.sh                  # llama-server on 127.0.0.1:8080
python 05_example_request.py
```

Example conversation (written for this demo; full request and response in `results/example_request_response.json`):

> **Patient:** i've had this cough for about ten days now, and it's keeping me up at night. [...] no fever. i'm not short of breath, it's just annoying. a bit of yellow phlegm. [...] i have high blood pressure, i take lisinopril ten milligrams every day. and i'm allergic to penicillin.
> **Doctor:** [...] i think this is acute bronchitis, most likely viral, so antibiotics won't help. [...] if you're not better in two weeks, or you get a fever, come back and we'll do a chest x-ray.

Response:

```json
{
  "chief_complaint": "Cough.",
  "history": "Medical history: Patient reports he has hypertension which he takes lisinopril 10 mg daily. He denies smoking. Social history: Patient reports he does not smoke. Allergies: Patient reports he is allergic to penicillin.",
  "medications": "lisinopril 10 mg daily",
  "assessment": "Acute bronchitis, most likely viral.",
  "plan": "I discussed the nature of his symptoms with the patient today. I explained that antibiotics will not be helpful given his symptoms. We discussed that drinking plenty of fluids would be beneficial as well as using honey for the cough. The patient was advised to continue taking lisinopril for now. If his symptoms don't improve within 2 weeks or he develops a fever, he should return to clinic."
}
```

That request took 7.3 s on a laptop CPU (i7-12650H, 6 threads, 31 tokens/s) with 1.9 GB of RAM at peak and an 8192-token context. The note is valid, but it assumes the patient is male and leaves out the ten-day duration, the yellow phlegm and the chest X-ray.

## With a week and a larger GPU

I would spend most of the week on labels, because the biggest gain here came from removing facts the conversation does not support, and I only did that for ages and names. I would check every sentence of every training note against its conversation, and add MTS-Dialog and more synthetic visits, since 101 examples is very few. With a larger GPU I would compare 3B to 8B models and distil the best one back to 1.5B for the glasses. I would replace ROUGE as the main metric with a clinician-reviewed check of each stated fact, scoring invented and missing facts separately. For deployment I would constrain the output to the JSON schema and block any dose or drug that cannot be traced back to the transcript.

## Tools used

- **Claude Code** (AI coding assistant) wrote most of the code and this README, ran the experiments, and selected the five error examples.
- Unsloth, Transformers, TRL, PEFT, bitsandbytes, rouge-score, llama.cpp, and their documentation.
