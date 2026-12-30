# Finetune Studio — Data Files Catalog

All datasets included in `data/` are **100% synthetic** and contain **zero real personal information (PII)**, verified by Finetune Studio's automated PII disclosure scanner (`tune/privacy.py`).

## Featured Demo Dataset

| File | Task | Rows | Columns | Verified Metrics (Performance Sweep) |
| --- | --- | ---: | --- | --- |
| `customer-activity-demo.csv` | Tabular Classification | 120 | `monthly_usage` (numeric), `plan` (`basic`/`plus`/`pro`), `target` (`active`/`inactive`) | **94.4% accuracy**, **0.940 Macro F1** vs. 66.7% / 0.400 majority baseline (`84 train / 18 val / 18 test`, seed 42) |

## Task Sample Datasets (All 9 Supported AI Tasks)

| Directory | Task | Format | Rows / Files | Canonical Fields | Starting Model |
| --- | --- | --- | --- | --- | --- |
| `tabular-classification/` | Tabular Classification | CSV | 16 rows | `monthly_usage`, `plan`, `target` | scikit-learn Logistic Regression |
| `tabular-regression/` | Tabular Regression | CSV | 16 rows | `distance_km`, `zone`, `target` | scikit-learn Ridge Regression |
| `text-classification/` | Text Classification | CSV | 16 rows | `text`, `target` | DistilBERT classification head |
| `text-regression/` | Text Regression | CSV | 12 rows | `text`, `target` | DistilBERT regression head |
| `question-answering/` | Extractive QA | JSONL | 12 rows | `context`, `question`, `answer`, `answer_start` | DistilBERT span head |
| `translation/` | Translation (EN→DE) | CSV | 12 rows | `source`, `target` | T5 Small |
| `summarization/` | Summarization | CSV | 12 rows | `document`, `summary` | T5 Small |
| `image-classification/` | Image Classification | JSONL + PNG | 12 rows + 12 RGB 48×48 PNGs | `image_id`, `label` | MobileNetV3 Small |
| `llm/` | LLM Fine-Tuning (LoRA) | JSONL | 12 rows | `prompt`, `response` | Qwen2.5-0.5B-Instruct + LoRA |

## Upload Templates

`data/templates/` contains 1-row upload templates (`<task>-template.csv` or `<task>-template.jsonl`) matching the exact schema exported by `GET /v1/tasks/{task}/template`.

## Privacy & Splitting Guarantees

- Deterministic grouped splits (`seed = 42`) ensure identical inputs (including shared QA passages or LLM prompts) never leak across train/validation/test partitions.
- Uploaded images are decoded under pixel limits and re-encoded to strip EXIF/metadata before training (`tune/images.py`).
- Before training on custom uploads, Finetune Studio records explicit user consent (`POST /v1/datasets/{id}/consent`) and scans preview rows (`POST /v1/privacy/scan`) to warn if accidental emails, phone numbers, SSNs, credit cards, or IPv4 addresses are present.
