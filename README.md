# LLM Surgical Prediction

This repository contains the public code for large language model based prediction of perioperative outcomes from structured clinical records. The current workflow focuses on three targets:

1. surgery duration in minutes
2. anesthesia duration in minutes
3. length of hospital stay in days

The code supports prompt-based inference, feature-aware prompting, few-shot prompting, OpenAI fine-tuning data conversion, fine-tuning job submission, and evaluation.

## Repository Structure

```text
.
|-- agent_test.py              # Runs prompt-based model inference and saves prediction results
|-- alpaca_en_demo.json        # Minimal instruction-tuning data example
|-- detect_feature.py          # Data cleaning, cohort analysis, and feature ranking utilities
|-- feature_clean.py           # Lightweight CSV loading helper
|-- gpt_fine_tuning.py         # End-to-end OpenAI fine-tuning and evaluation script
|-- input_json_generation.py   # Builds instruction/input/output JSON datasets
|-- prompt.py                  # Prompt construction for 0-shot, XGB-enhanced, few-shot, and combined prompts
|-- fine_tuning_json/          # Expected location for fine-tuning JSON files
|-- .env.example               # Environment variable template
`-- .gitignore
```
