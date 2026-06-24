import json
from pathlib import Path
import pandas as pd



def safe_read_csv(path):
    for enc in ["utf-8-sig", "utf-8", "gb18030", "latin1"]:
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    raise ValueError(f"❌ Unable to read file with common encodings：{path}")


# ------------ Intraoperative monitoring fields and descriptions for distinguishing basic and full feature sets ------------
MONITOR_RULE = {
    "RR_mean": "mean respiratory rate",
    "RR_std": "standard deviation of respiratory rate",
    "RR_apnea_ratio": "RR = 0 (or <6) ratio",
    "RR_delta": "mean RR in final segment minus mean RR in initial segment",
    "SpO2_mean": "SpO₂ mean value",
    "SpO2_min": "SpO₂ minimum value",
    "SpO2_std": "SpO₂ standard deviation",
    "SpO2_hypoxia_ratio": "SpO₂ < 90%  ratio",
    "SpO2_recovery": "mean value within 10 minutes after the nadir minus nadir SpO2",
    "ETCO2_mean": "ETCO₂ mean value",
    "ETCO2_std": "ETCO₂ standard deviation",
    "ETCO2_hyper_ratio": "ETCO₂ > 45  ratio",
    "ETCO2_hypo_ratio": "ETCO₂ low, e.g. <35ratio",
    "ETCO2_slope": "ETCO₂ overall trend slope",
}
MONITOR_COLS = set(MONITOR_RULE.keys())
MONITOR_RULE_TEXT = "\n".join([f"{k}：{v}" for k, v in MONITOR_RULE.items()])

def pick_apply_ids_by_dept(target_departments, input_df, n, seed):
    """
    Randomly select n samples only from departments in target_departments，
    and exclude APPLY_ID values already present in EXCLUDE_IDS.
    Return {department: [apply_id list]}
    """

    # Read apply_ids that should be excluded
    exclude_ids_df = safe_read_csv("result/gpt-3.5-turbo_test_results_200_12.csv")
    EXCLUDE_IDS = set(exclude_ids_df["apply_id"].dropna().astype(str))

    result = {}
    real_time_list = {}
    patient_info_list = {}

    cols = [
        "age", "sex", "surgery_type", "patient_source", "height", "weight",
        "primary_discharge_diagnosis", "patient_department", "receiving_department", "performed_surgery",
        "ASA_grade", "surgery_grade", "incision_grade"
    ]

    target_departments = set([str(d).strip() for d in target_departments])

    for dept, group in input_df.groupby("patient_department"):
        if dept not in target_departments:
            continue

        # Drop rows without APPLY_ID
        group = group.dropna(subset=["APPLY_ID"])

        # Convert to string before checking membership in the exclusion set
        group["APPLY_ID"] = group["APPLY_ID"].astype(str)

        # ❗ Exclude apply_id values selected in previous runs here
        group = group[~group["APPLY_ID"].isin(EXCLUDE_IDS)]

        if len(group) == 0:
            result[dept] = []
            continue

        # Select all rows if fewer than n are available
        sample_n = min(n, len(group))

        # Count missing values; fewer missing values mean a more complete row
        group["missing_cnt"] = group.isna().sum(axis=1)

        # Prefer rows with fewer missing values
        group_sorted = group.sort_values("missing_cnt")

        # Keep the sample_n most complete rows only
        sample_rows = group_sorted.head(sample_n)

        apply_ids = sample_rows["APPLY_ID"].tolist()
        result[dept] = apply_ids

        # Save true label information
        for app in apply_ids:
            row = input_df[input_df["APPLY_ID"] == app].iloc[0]

            surgery_time = row["surgery_duration_min"]
            anesthesia_time = row["anesthesia_duration_min"]
            hospital_days = row["length_of_stay_days"]

            real_time_list[app] = [
                surgery_time, anesthesia_time, hospital_days
            ]
            patient_info_list[app] = [row.get(c, " ") for c in cols]

    return result, real_time_list, patient_info_list

def get_patient_info_from_df(input_df, apply_id, extra_exclude_cols=None):
    """
    Extract non-empty field text and the row record for one APPLY_ID

    extra_exclude_cols: Additional field names to hide（for example intraoperative monitoring features）
    """
    row_df = input_df[input_df["APPLY_ID"] == apply_id]
    if row_df.empty:
        raise ValueError(f"No record found for APPLY_ID = {apply_id}  record")
    row = row_df.iloc[0]

    # Target columns and the primary key must not be leaked
    base_exclude = {"APPLY_ID", "surgery_duration_min", "anesthesia_duration_min", "length_of_stay_days"}
    if extra_exclude_cols is None:
        extra_exclude_cols = set()
    exclude_cols = base_exclude | set(extra_exclude_cols)

    info_lines = []
    for col, val in row.items():
        if col in exclude_cols:
            continue
        if pd.notna(val) and str(val).strip() != "":
            info_lines.append(f"{col}：{val}")

    return "\n".join(info_lines), row


# ------------ Generate basic and full training examples ------------

def generate_basic_example(input_df, apply_id):
    """
    Use only preoperative basic information, excluding intraoperative monitoring features,
    predict all targets at once：
      1) surgery_duration_min（minutes）
      2) anesthesia_duration_min（minutes）
      3) length of hospital stay in days
    -> used for basic_json_file.jsonl
    """
    patient_info, row = get_patient_info_from_df(
        input_df,
        apply_id,
        extra_exclude_cols=MONITOR_COLS,  # hide intraoperative monitoring features from the information
    )

    targets = ["surgery_duration_min", "anesthesia_duration_min", "length_of_stay_days"]
    if any(pd.isna(row[t]) for t in targets):
        # Skip this sample if any label is missing
        return None

    predict_rule = (
        "Predict the following three values at once and output only three numbers separated by English commas：\n"
        "1) surgery_duration_min（minutes）, 2) anesthesia_duration_min（minutes）, 3) length of hospital stay in days\n"
        "Output example：999, 999, 999"
    )

    user_content = f"""Below is the preoperative basic information for one patient.    
    Patient information：
    {patient_info}
    """

    answer = "{}, {}, {}".format(
        int(round(row["surgery_duration_min"])),
        int(round(row["anesthesia_duration_min"])),
        int(round(row["length_of_stay_days"])),
    )

    example = {
            "instruction": f"""You are a medical data analysis expert skilled at predicting surgical duration, anesthesia duration, and length of hospital stay from structured clinical information."
                           "Below is the preoperative basic information for one patient, {predict_rule}""",
            "input": user_content,
            "output": answer,

    }
    return example

def generate_single_basic_example(input_df, apply_id, target):
    """
    Use only preoperative basic information, excluding intraoperative monitoring features,
    Single-target prediction, determined by target:

    target = 0 -> surgery_duration_min（minutes）
    target = 1 -> anesthesia_duration_min（minutes）
    target = 2 -> length of hospital stay in days
    """

    patient_info, row = get_patient_info_from_df(
        input_df,
        apply_id,
        extra_exclude_cols=MONITOR_COLS,  # hide intraoperative monitoring features
    )

    # Three optional targets
    target_map = {
        0: ("surgery_duration_min", "surgery_duration_min（minutes）", "999"),
        1: ("anesthesia_duration_min", "anesthesia_duration_min（minutes）", "999"),
        2: ("length_of_stay_days", "length of hospital stay in days", "7"),
    }

    if target not in target_map:
        raise ValueError(f"invalid target: {target}, must be 0 / 1 / 2")

    target_col, target_desc, example_out = target_map[target]

    # Skip if the target value is missing
    if pd.isna(row[target_col]):
        return None

    predict_rule = (
        f"Please predict {target_desc}\n"
        f"Output example：{example_out}"
    )

    user_content = f"""Below is the preoperative basic information for one patient.
Patient information：
{patient_info}
"""

    answer = str(int(round(row[target_col])))

    example = {
        "instruction": (
            "You are a medical data analysis expert skilled at prediction from structured clinical information."
            f"Below is the preoperative basic information for one patient, {predict_rule}"
        ),
        "input": user_content,
        "output": answer,
    }

    return example

def generate_full_example_without_monitor_des(input_df, apply_id):
    """
    Use preoperative basic information plus intraoperative monitoring features,
    predict only：
      1) length of hospital stay in days
    -> used for full_json_file.jsonl (model 2: length of hospital stay)
    """
    # Here MONITOR_COLS are no longer excluded, so all features except target columns are retained
    patient_info, row = get_patient_info_from_df(input_df, apply_id)

    if pd.isna(row["length_of_stay_days"]):
        return None

    predict_rule = (
        "Please predict length of hospital stay in days from the provided preoperative information and intraoperative monitoring features,"
        "and output only one integer in days.\n"
        "Output example：7"
    )

    user_content = f"""
    Patient information：
    {patient_info}
    
    """

    answer = str(int(round(row["length_of_stay_days"])))

    example = {
        "instruction": f"""You are a medical data analysis expert skilled at predicting patient length of stay by combining preoperative information and intraoperative monitoring data."
                            "Below are the preoperative information and intraoperative monitoring features for one patient, {predict_rule}""",
        "input": user_content,
        "output": answer,

    }
    return example

def generate_full_example(input_df, apply_id):
    """
    Use preoperative basic information plus intraoperative monitoring features,
    predict only：
      1) length of hospital stay in days
    -> used for full_json_file.jsonl (model 2: length of hospital stay)
    """
    # Here MONITOR_COLS are no longer excluded, so all features except target columns are retained
    patient_info, row = get_patient_info_from_df(input_df, apply_id)

    if pd.isna(row["length_of_stay_days"]):
        return None

    predict_rule = (
        "Please predict length of hospital stay in days from the provided preoperative information and intraoperative monitoring features,"
        "and output only one integer in days.\n"
        "Output example：7"
    )

    user_content = f"""Below are the preoperative information and intraoperative monitoring features for one patient.
Patient information：
{patient_info}

The meanings of some intraoperative monitoring features are as follows (field name: meaning):
{MONITOR_RULE_TEXT}
"""

    answer = str(int(round(row["length_of_stay_days"])))

    example = {
        "instruction": f"""You are a medical data analysis expert skilled at predicting patient length of stay by combining preoperative information and intraoperative monitoring data."
                             "Below are the preoperative information and intraoperative monitoring features for one patient, {predict_rule}""",
        "input": user_content,
        "output": answer,

    }
    return example


# ------------ Main program: generate two jsonl files ------------
import json
from pathlib import Path

if __name__ == "__main__":
    # 1) Read the feature table, Huaxi
    # input_df = safe_read_csv("../data/feature_finding/combined_feature_analysis_df.csv")
    # INSPIRE dataset
    input_df = safe_read_csv("../data/data_process/inspire_formal_ops_input.csv")

    # 2) Target departments and sampling
    target_departments = [
        "thoracic_surgery_unit", "ophthalmology_unit", "orthopedic_surgery_unit", "urology_surgery_unit",
        "pancreatic_surgery_unit", "neurosurgery_unit", "liver_surgery_ward", "gastrointestinal_surgery_ward",
        "pediatric_surgery_unit", "plastic_burn_surgery_unit", "cardiac_surgery_unit", "gastroenterology_unit"]
    one_dep_test_size = 200

    picked_test_patient, real_time_list, patient_info_list = pick_apply_ids_by_dept(
        target_departments, input_df, one_dep_test_size, seed=50
    )

    # 3) Output file paths, with extension changed to .json
    # basic_json_file = "fine_tuning_json/fine_tuning_basic_info_forall.json"
    # basic_json_file = "fine_tuning_json/fine_tuning_basic_info_forauth.json"
    basic_json_file = "test_json/inspire_fine_tuning_basic_info_forall.json"
    full_json_file = "fine_tuning_json/fine_tuning_full_info_forstay.json"
    full_json_light_file = "fine_tuning_json/fine_tuning_full_info_forstay_light.json"

    basic_examples = []
    full_examples = []
    full_light_examples = []

    # 4) Iterate over patients by department and generate examples
    for department in target_departments:
        apply_ids = picked_test_patient.get(department, [])
        for apply_id in apply_ids:
            # basic：preoperative basic information -> surgical_duration, anesthesia_duration, length_of_stay_days
            basic_ex = generate_basic_example(input_df, apply_id)
            # target = 0 -> surgery_duration_min（minutes）
            # target = 1 -> anesthesia_duration_min（minutes）
            # target = 2 -> length of hospital stay in days
            #basic_ex = generate_single_basic_example(input_df, apply_id,2)
            if basic_ex is not None:
                basic_examples.append(basic_ex)

            # # full：preoperative plus intraoperative monitoring -> length_of_stay_days
            # full_ex = generate_full_example(input_df, apply_id)
            # if full_ex is not None:
            #     full_examples.append(full_ex)
            #
            # # full-light：preoperative plus intraoperative monitoring(without monitoring field descriptions) -> length_of_stay_days
            # full_light_ex = generate_full_example_without_monitor_des(input_df, apply_id)
            # if full_light_ex is not None:
            #     full_light_examples.append(full_light_ex)

    # 5) Ensure the directory exists
    Path(basic_json_file).parent.mkdir(parents=True, exist_ok=True)

    # 6) Write a standard JSON file by dumping the complete list at once
    with open(basic_json_file, "w", encoding="utf-8") as f:
        json.dump(basic_examples, f, ensure_ascii=False, indent=2)

    # with open(full_json_file, "w", encoding="utf-8") as f:
    #     json.dump(full_examples, f, ensure_ascii=False, indent=2)
    #
    # with open(full_json_light_file, "w", encoding="utf-8") as f:
    #     json.dump(full_light_examples, f, ensure_ascii=False, indent=2)

    print(f"✅ basic_json_file: wrote {len(basic_examples)} samples -> {basic_json_file}")
    print(f"✅ full_json_file: wrote {len(full_examples)} samples -> {full_json_file}")
    print(f"✅ full_json_light_file: wrote {len(full_light_examples)} samples -> {full_json_light_file}")
