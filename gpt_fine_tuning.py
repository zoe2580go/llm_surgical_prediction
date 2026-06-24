"""
End-to-end: (1) convert train/test JSON (instruction/input/output) -> JSONL(messages)
            (2) fine-tune on train.jsonl
            (3) evaluate on test.json (batch inference + MAE/RMSE/Acc@10%)

Usage:
  export OPENAI_API_KEY=<your-openai-api-key>
  python finetune_and_eval.py

Files expected:
  - fine_tuning_basic_info_forall.json   (train, JSON array with instruction/input/output)
  - test_basic_info_forall.json          (test,  JSON array with instruction/input/output)

Outputs:
  - train.jsonl
  - test_prompts.jsonl (optional, for inspection)
  - eval_results_preview.json (first few predictions)
  - prints metrics to console
"""

import os
import time
import json
import re
import math
from typing import List, Tuple, Optional, Dict, Any
from openai import OpenAI
from dotenv import load_dotenv
# =========================
# Config
# =========================
RAW_TRAIN_JSON_PATH = "fine_tuning_json/fine_tuning_basic_info_forall.json"
RAW_TEST_JSON_PATH = "test_json/test_basic_info_forall.json"

TRAIN_JSONL_PATH = "train.jsonl"
TEST_PROMPTS_JSONL_PATH = "test_prompts.jsonl"  # optional: save test prompts as messages JSONL (no assistant)

BASE_MODEL = "gpt-4o-2024-08-06"  # change if needed
TEMPERATURE = 0

# For quick dry-run evaluation without spending too much:
MAX_TEST_SAMPLES = None  # e.g. 200, or None for all

SYSTEM_PROMPT = (
    "You are a medical data analysis expert skilled at predicting surgical duration, anesthesia duration, and length of hospital stay from structured clinical information."
)

# client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
load_dotenv()

# OpenAI API setup
openai_api_data = dict(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)

# Initialize clients
client = OpenAI(
    api_key=openai_api_data['api_key'],
    base_url=openai_api_data['base_url'] if openai_api_data['base_url'] else None
)

# =========================
# Utilities
# =========================
def clean_text(text: str) -> str:
    """Remove markdown ** and excessive blank/indented lines."""
    text = text.replace("**", "")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return "\n".join(lines)

def parse_three_ints(s: str) -> Optional[Tuple[int, int, int]]:
    """Parse strictly 'num, num, num'."""
    s = s.strip()
    m = re.match(r"^\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*$", s)
    if not m:
        return None
    return int(m.group(1)), int(m.group(2)), int(m.group(3))

def mae(y_true: List[float], y_pred: List[float]) -> float:
    return sum(abs(a - b) for a, b in zip(y_true, y_pred)) / max(1, len(y_true))

def rmse(y_true: List[float], y_pred: List[float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(y_true, y_pred)) / max(1, len(y_true)))

def acc_within_pct(y_true: List[float], y_pred: List[float], pct: float = 0.10) -> float:
    ok = 0
    for t, p in zip(y_true, y_pred):
        denom = abs(t) if t != 0 else 1.0
        if abs(p - t) / denom <= pct:
            ok += 1
    return ok / max(1, len(y_true))

# =========================
# Step A: Convert train JSON -> train.jsonl (messages)
# =========================
def convert_train_to_jsonl(input_path: str, output_path: str) -> int:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    with open(output_path, "w", encoding="utf-8") as w:
        for idx, item in enumerate(data):
            user_content = clean_text(item["instruction"]) + "\n\n" + clean_text(item["input"])
            assistant_content = item["output"].strip()

            # Enforce strict output format
            if not re.match(r"^\d+,\s*\d+,\s*\d+$", assistant_content):
                # raise ValueError(f"[TRAIN #{idx}] Invalid label format: {assistant_content!r}")
                print(f"[TRAIN #{idx}] Invalid label format: {assistant_content!r}")
                continue


            row = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": assistant_content},
                ]
            }
            w.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ Train conversion done: {len(data)} samples -> {output_path}")
    return len(data)

# =========================
# Step B: Convert test JSON -> prompts.jsonl (messages without assistant) [optional]
# =========================
def convert_test_to_prompts_jsonl(input_path: str, output_path: str, max_samples: Optional[int] = None) -> int:
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if max_samples is not None:
        data = data[:max_samples]

    with open(output_path, "w", encoding="utf-8") as w:
        for idx, item in enumerate(data):
            user_content = clean_text(item["instruction"]) + "\n\n" + clean_text(item["input"])
            row = {
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                ]
            }
            w.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"✅ Test prompt conversion done: {len(data)} samples -> {output_path}")
    return len(data)

# =========================
# Step C: Fine-tune
# =========================
def upload_training_file(path: str) -> str:
    with open(path, "rb") as f:
        uploaded = client.files.create(file=f, purpose="fine-tune")
    return uploaded.id

def create_finetune_job(training_file_id: str, base_model: str) -> str:
    job = client.fine_tuning.jobs.create(training_file=training_file_id, model=base_model)
    return job.id

def wait_for_job(job_id: str, poll_seconds: int = 20):
    last_event_ids = set()
    while True:
        job = client.fine_tuning.jobs.retrieve(job_id)
        status = job.status
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] job={job_id} status={status}")

        if status in ("succeeded", "failed", "cancelled"):
            return job

        # Print a few recent events (deduped best-effort)
        try:
            events = client.fine_tuning.jobs.list_events(job_id, limit=10)
            for e in reversed(events.data):
                # event id naming can vary; use repr fallback
                eid = getattr(e, "id", repr(e))
                if eid in last_event_ids:
                    continue
                last_event_ids.add(eid)
                msg = getattr(e, "message", None)
                if msg:
                    print("  -", msg)
        except Exception:
            pass

        time.sleep(poll_seconds)

# =========================
# Step D: Evaluate
# =========================
def infer_one(model_name: str, instruction: str, input_text: str) -> str:
    user_content = clean_text(instruction) + "\n\n" + clean_text(input_text)
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=TEMPERATURE,
    )
    return resp.choices[0].message.content

def evaluate(model_name: str, test_json_path: str, max_samples: Optional[int] = None) -> Dict[str, Any]:
    with open(test_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if max_samples is not None:
        data = data[:max_samples]

    y_true_surg, y_true_anes, y_true_los = [], [], []
    y_pred_surg, y_pred_anes, y_pred_los = [], [], []
    bad_format = 0

    preview = []

    for i, item in enumerate(data):
        gt = parse_three_ints(item["output"])
        if gt is None:
            raise ValueError(f"[TEST #{i}] Invalid ground-truth format: {item['output']!r}")
        gt_s, gt_a, gt_l = gt

        pred_text = infer_one(model_name, item["instruction"], item["input"])
        pred = parse_three_ints(pred_text)

        if pred is None:
            bad_format += 1
            print(f"[WARN] TEST #{i} output not parseable: {pred_text!r}")
            continue

        pr_s, pr_a, pr_l = pred

        y_true_surg.append(gt_s); y_true_anes.append(gt_a); y_true_los.append(gt_l)
        y_pred_surg.append(pr_s); y_pred_anes.append(pr_a); y_pred_los.append(pr_l)

        if len(preview) < 10:
            preview.append({
                "idx": i,
                "gt": [gt_s, gt_a, gt_l],
                "pred": [pr_s, pr_a, pr_l],
                "raw_pred_text": pred_text
            })

        if (i + 1) % 20 == 0:
            print(f"Eval processed {i+1}/{len(data)} (parsed_ok={len(y_true_surg)}, bad_format={bad_format})")

    n = len(y_true_surg)

    metrics: Dict[str, Any] = {
        "total_test_samples": len(data),
        "parsed_ok": n,
        "bad_format_outputs": bad_format,
        "surgery_mae": None,
        "surgery_rmse": None,
        "surgery_acc10": None,
        "anesthesia_mae": None,
        "anesthesia_rmse": None,
        "anesthesia_acc10": None,
        "los_mae": None,
        "los_rmse": None,
        "los_acc10": None,
        "macro_mae": None,
        "macro_rmse": None,
        "macro_acc10": None,
        "preview": preview,
    }

    if n == 0:
        return metrics

    metrics["surgery_mae"] = mae(y_true_surg, y_pred_surg)
    metrics["surgery_rmse"] = rmse(y_true_surg, y_pred_surg)
    metrics["surgery_acc10"] = acc_within_pct(y_true_surg, y_pred_surg, 0.10)

    metrics["anesthesia_mae"] = mae(y_true_anes, y_pred_anes)
    metrics["anesthesia_rmse"] = rmse(y_true_anes, y_pred_anes)
    metrics["anesthesia_acc10"] = acc_within_pct(y_true_anes, y_pred_anes, 0.10)

    metrics["los_mae"] = mae(y_true_los, y_pred_los)
    metrics["los_rmse"] = rmse(y_true_los, y_pred_los)
    metrics["los_acc10"] = acc_within_pct(y_true_los, y_pred_los, 0.10)

    metrics["macro_mae"] = (metrics["surgery_mae"] + metrics["anesthesia_mae"] + metrics["los_mae"]) / 3
    metrics["macro_rmse"] = (metrics["surgery_rmse"] + metrics["anesthesia_rmse"] + metrics["los_rmse"]) / 3
    metrics["macro_acc10"] = (metrics["surgery_acc10"] + metrics["anesthesia_acc10"] + metrics["los_acc10"]) / 3

    return metrics

# =========================
# Main
# =========================
def main():
    # 0) Convert train/test
    convert_train_to_jsonl(RAW_TRAIN_JSON_PATH, TRAIN_JSONL_PATH)
    convert_test_to_prompts_jsonl(RAW_TEST_JSON_PATH, TEST_PROMPTS_JSONL_PATH, MAX_TEST_SAMPLES)

    # 1) Upload training file
    file_id = upload_training_file(TRAIN_JSONL_PATH)
    print("Uploaded training file:", file_id)

    # 2) Create fine-tune job
    job_id = create_finetune_job(file_id, BASE_MODEL)
    print("Created fine-tune job:", job_id)

    # 3) Wait
    final_job = wait_for_job(job_id)
    print("\nFinal status:", final_job.status)

    if final_job.status != "succeeded":
        print("❌ Fine-tuning did not succeed. Check logs/events in console/dashboard.")
        return

    ft_model = getattr(final_job, "fine_tuned_model", None)
    print("✅ Fine-tuned model:", ft_model)
    if not ft_model:
        print("❌ fine_tuned_model not found on job object.")
        return

    # 4) Evaluate
    metrics = evaluate(ft_model, RAW_TEST_JSON_PATH, MAX_TEST_SAMPLES)

    print("\n=========================")
    print("=== Evaluation Metrics ===")
    for k, v in metrics.items():
        if k == "preview":
            continue
        if isinstance(v, float):
            print(f"{k:18s}: {v:.4f}")
        else:
            print(f"{k:18s}: {v}")

    # 5) Save preview
    with open("eval_results_preview.json", "w", encoding="utf-8") as w:
        json.dump(metrics["preview"], w, ensure_ascii=False, indent=2)
    print("\nSaved: eval_results_preview.json (first 10 predictions)")

    if metrics["parsed_ok"] == 0:
        print("\n⚠️ No parseable outputs. Consider tightening prompt or cleaning training outputs.")
    elif metrics["bad_format_outputs"] > 0:
        print("\n⚠️ Some outputs were not parseable. Consider adding stricter instruction and cleaning training set outputs.")

if __name__ == "__main__":
    main()


