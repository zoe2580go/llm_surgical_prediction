import pandas as pd
import chardet

def safe_read_csv(path):
    for enc in ["utf-8-sig", "utf-8", "gb18030", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise ValueError(f"❌ Unable to read file with common encodings：{path}")

def get_top10_features_by_dept_per_target(csv_path, patient_dept, targets=("surgery_duration_min","anesthesia_duration_min","length_of_stay_days"), top_n=5):
    """
    Extract TopN parent features for each target variable of the specified department from feature_rank_aggregated_summary.csv
    Return: {target_variable: [parent_feature1, parent_feature2, ...]}
    """
    df = safe_read_csv(csv_path)
    out = {}
    for tgt in targets:
        sub = df[(df["department"] == patient_dept) & (df["target_variable"] == tgt)]
        if sub.empty:
            out[tgt] = []
        else:
            out[tgt] = (
                sub.sort_values("Score", ascending=False)
                .head(top_n)[["parent_feature", "Score"]]  # 👈 Use a list when selecting multiple columns
                .apply(lambda r: (r["parent_feature"],  round(float(r["Score"]), 1)), axis=1)
                .tolist()
            )
            #out[tgt] = sub.sort_values("Score", ascending=False).head(top_n)["parent_feature","Score"].tolist()
    return out


def get_patient_info_from_df(input_df, apply_id):
    """Extract non-empty field text and the row record for one APPLY_ID"""
    row = input_df[input_df["APPLY_ID"] == apply_id]
    if row.empty:
        raise ValueError(f"No record found for APPLY_ID = {apply_id}  record")
    row = row.iloc[0]
    info_lines = []
    for col, val in row.items():
        if col == "APPLY_ID":
            continue
        if pd.notna(val) and str(val).strip() != "" and col not in ['surgery_duration_min','anesthesia_duration_min','length_of_stay_days']:
            info_lines.append(f"{col}：{val}")
    return "\n".join(info_lines), row


def select_few_shot_examples(input_df, target_row, n=5):
    """Few-shot examples with the same department, procedure, and diagnosis; return a message if fewer than n exist"""
    dept = target_row.get("patient_department", None)
    op   = target_row.get("performed_surgery", None)
    diag = target_row.get("primary_discharge_diagnosis", None)

    if not all([dept, op, diag]):
        return None, "❌ The current patient is missing 〔patient_department / performed_surgery / primary_discharge_diagnosis〕 , so similar cases cannot be selected."

    candidates = input_df[
        (input_df["patient_department"] == dept) &
        (input_df["primary_discharge_diagnosis"] == diag) &
        (input_df["APPLY_ID"] != target_row["APPLY_ID"])
    ]

    if len(candidates) < n:
        return None, f"⚠️ Not enough similar cases (found {len(candidates)})."

    few_examples = candidates.sample(n=n, random_state=42)
    examples_text = ""
    for i, (_, r) in enumerate(few_examples.iterrows(), 1):
        info_lines = []
        for col, val in r.items():
            if col == "APPLY_ID":
                continue
            if pd.notna(val) and str(val).strip() != "":
                info_lines.append(f"- {col}：{val}")
        examples_text += f"\n### Example {i}\nPatient information：\n" + "\n".join(info_lines)
        # Optional: uncomment below if true labels should be included in examples
        # label_parts = []
        # if pd.notna(r.get("surgery_duration_min")):   label_parts.append(f"surgical_duration {int(float(r['surgery_duration_min']))}minutes")
        # if pd.notna(r.get("anesthesia_duration_min")):   label_parts.append(f"anesthesia_duration {int(float(r['anesthesia_duration_min']))}minutes")
        # if pd.notna(r.get("length_of_stay_days")):        label_parts.append(f"inpatient {int(float(r['length_of_stay_days']))}days")
        # if label_parts:
        #     examples_text += "\nHistorical ground truth： " + "；".join(label_parts) + "\n"
    return examples_text.strip(), None


def generate_joint_prompt(input_df, apply_id, csv_path):
    """
    Generate one prompt that asks the LLM to predict all targets at once:
      1) surgery_duration_min（minutes）
      2) anesthesia_duration_min（minutes）
      3) length of hospital stay in days
    and provide the Top 10 parent features for each target variable from the same department.
    """
    targets = ["surgery_duration_min", "anesthesia_duration_min", "length_of_stay_days"]

    # 1) Patient information
    patient_info, row = get_patient_info_from_df(input_df, apply_id)
    patient_dept = row.get("patient_department", None)

    # 2) Get Top 10 parent features for each target separately
    per_target_feats = get_top10_features_by_dept_per_target(csv_path, patient_dept, targets, top_n=10)

    # fallback：If a target has no features, use a fallback list
    fallback = ["surgery_type", "ASA_grade", "performed_surgery", "patient_department", "anesthesia_method_name", "height", "weight", "hemoglobin", "SpO₂_min", "surgery_grade"]
    for tgt in targets:
        if not per_target_feats.get(tgt):
            per_target_feats[tgt] = fallback

    # 3) few-shot similar cases
    few_shot_examples, err_msg = select_few_shot_examples(input_df, row, n=5)

    # 4) Format each target Top 10 list as a text block
    def fmt_feat_block(title, feats):
        lines = [f"【{title}  Top 10 important features】"]
        lines += [f"{i+1}. {f}" for i, f in enumerate(feats)]
        return "\n".join(lines)

    block_duration  = fmt_feat_block("surgery_duration_min", per_target_feats["surgery_duration_min"])
    block_anesthesia= fmt_feat_block("anesthesia_duration_min", per_target_feats["anesthesia_duration_min"])
    block_stay      = fmt_feat_block("length_of_stay_days",     per_target_feats["length_of_stay_days"])
    monitor_rule = (
        "RR_mean：mean respiratory rate",
        "RR_std：standard deviation of respiratory rate",
        "RR_apnea_ratio：RR = 0 (or <6) ratio",
        "RR_delta：mean RR in final segment minus mean RR in initial segment",
        "SpO2_mean：SpO₂ mean value",
        "SpO2_min：SpO₂ minimum value",
        "SpO2_std：SpO₂ standard deviation",
        "SpO2_hypoxia_ratio：SpO₂ < 90%  ratio",
        "SpO2_recovery：mean value within 10 minutes after the nadir minus nadir SpO2",
        "ETCO2_mean：ETCO₂ mean value",
        "ETCO2_std：ETCO₂ standard deviation",
        "ETCO2_hyper_ratio：ETCO₂ > 45  ratio",
        "ETCO2_hypo_ratio：ETCO₂ low, e.g. <35ratio",
        "ETCO2_slope：ETCO₂ overall trend slope"
    )

    # 5) Four prompt types
    predict_rule = (
        "Predict the following three values at once and output only three numbers separated by English commas：\n"
        "1) surgery_duration_min（minutes）, 2) anesthesia_duration_min（minutes）, 3) length of hospital stay in days\n"
        "Output example：999, 999, 999"
    )

    # 0-shot
    prompt_0shot = f"""
    You are a medical data analysis expert skilled at time prediction from structured clinical information.
    {predict_rule}
    Patient information：
    {patient_info}
    Some fields in the patient information are intraoperative monitoring data, listed below. These fields may only be used to predict length of hospital stay:
    {monitor_rule}
    """.strip()

    # 0-shot + XGB(provide Top 10 for each target separately)
    prompt_0shot_xgb = f"""
    You are a medical data analysis expert. The key influencing features for different target variables are listed below, based on XGBoost Top 10 feature importance:
    {block_duration}
    {block_anesthesia}
    {block_stay}
    {predict_rule}
    Patient information：
    {patient_info}
    Some fields in the patient information are intraoperative monitoring data, listed below. These fields may only be used to predict length of hospital stay:
    {monitor_rule}
    """.strip()

    # few-shot
    if few_shot_examples is None:
        prompt_fewshot = f"⚠️ {err_msg}"
        prompt_fewshot_xgb = f"⚠️ {err_msg}"
    else:
        prompt_fewshot = f"""
You are a medical data analysis expert. Below are several cases similar to this patient. Learn their distribution and patterns.
{predict_rule}

{generate_joint_prompt}

New patient information：
{patient_info}
Some fields in the patient information are intraoperative monitoring data, listed below. These fields may be used to predict length of hospital stay:
{monitor_rule}
""".strip()

        # few-shot + XGB
        prompt_fewshot_xgb = f"""
You are a medical data analysis expert. The following provides (1) key influencing features for different target variables (XGBoost Top 5),
and (2) similar case examples. Please combine both sources of information to make the prediction.
{block_duration}

{block_anesthesia}

{block_stay}

{predict_rule}

similar cases（few-shot）：
{few_shot_examples}

New patient information：
{patient_info}
Some fields in the patient information are intraoperative monitoring data, listed below. These fields may only be used to predict length of hospital stay:
{monitor_rule}
""".strip()

    return {
        "0-shot": prompt_0shot,
        "0-shot+XGB": prompt_0shot_xgb,
        "few-shot": prompt_fewshot,
        "few-shot+XGB": prompt_fewshot_xgb
    }


def pick_apply_ids_by_dept(input_df, n, seed=42):
    """
    Randomly select n samples from each patient department，
    Return {department: [apply_id list]}
    """
    result = {}

    for dept, group in input_df.groupby("patient_department"):
        # Drop rows without APPLY_ID
        group = group.dropna(subset=["APPLY_ID"])

        if len(group) == 0:
            continue

        # Select all rows if fewer than n are available
        sample_n = min(n, len(group))
        sample_rows = group.sample(sample_n, random_state=seed)

        # Extract the apply_id list
        apply_ids = sample_rows["APPLY_ID"].tolist()

        result[dept] = apply_ids

    return result

# ===============================
# 🎯 Example Usage
# ===============================
if __name__ == "__main__":
    csv_path = "../data/feature_finding/feature_rank_aggregated_summary.csv"
    input_df = safe_read_csv("../data/feature_finding/combined_feature_analysis_df.csv")
    apply_id = "202201220035288073"
    picked_test_patient = pick_apply_ids_by_dept(input_df, 5, seed=42)
    prompts = generate_joint_prompt(input_df, apply_id, csv_path)
    print(prompts)
    for k, v in prompts.items():
        print(f"\n====== {k} ======\n{v}\n")

