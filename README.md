# Keyword Duplicate Classifier

A fine-tuned GPT-4.1-mini inference script that detects whether two retail search keywords are semantic duplicates — i.e., they share the same user intent and should resolve to the same category landing page.

## What it does

Given a CSV of `(keyword, potential_dupe)` pairs, the script runs parallel inference against a fine-tuned model and outputs a `predicted_score` of `1` (duplicate) or `0` (distinct) for each pair.

**Example:**
| keyword | potential_dupe | predicted_score |
|---|---|---|
| mens running shoes | men's running shoes | 1 |
| mens running shoes | mens trail shoes | 0 |

## Fine-tuning

The model was fine-tuned on labeled historical keyword pairs from fashion/retail datasets using OpenAI's fine-tuning API. Training used RLHF-aligned annotations to achieve ~90% agreement with human ground truth.

## Setup

```bash
pip install openai pandas
```

Set your OpenAI API key:
```bash
export OPENAI_API_KEY="sk-..."
```

Update `FINETUNED_MODEL_NAME` in `inference.py` with your fine-tuned model ID.

## Usage

Prepare an `input.csv` with columns `keyword` and `potential dupe`, then:

```bash
python inference.py
```

Results are saved to `inference-results.csv`.

## Tech

- Python, OpenAI API (fine-tuned GPT-4.1-mini)
- `ThreadPoolExecutor` for parallel inference (50 concurrent workers)
- Handles column normalization, error recovery, and ordered output merging
