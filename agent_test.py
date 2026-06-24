import openai
from dotenv import load_dotenv
import json
import os
import time
import pandas as pd
from prompt import *
from dotenv import load_dotenv
import os
import csv

# Load environment variables from .env file
load_dotenv()

# D:\pycharmproject\llm_surgical_prediction

# OpenAI API setup
openai_api_data = dict(
    api_key=os.getenv("OPENAI_API_KEY"),
    base_url=os.getenv("OPENAI_API_BASE")
)

# Initialize clients
openai_client = openai.OpenAI(
    api_key=openai_api_data['api_key'],
    base_url=openai_api_data['base_url'] if openai_api_data['base_url'] else None
)

def pick_apply_ids_by_dept(target_departments, input_df, n, seed=42):
    """
    Randomly select n samples only from departments in target_departments
    Return {department: [apply_id list]}
    """
    result = {}
    real_time_list = {}
    patient_info_list = {}
    cols = [
         "age", "sex", "surgery_type", "patient_source", "height", "weight",
        "primary_discharge_diagnosis", "patient_department", "receiving_department", "performed_surgery", "ASA_grade", "surgery_grade",
        "incision_grade"
    ]
    # Convert to a set for speed and to avoid case/whitespace issues
    target_departments = set([str(d).strip() for d in target_departments])

    for dept, group in input_df.groupby("patient_department"):
        # Skip departments outside the target set
        if dept not in target_departments:
            continue

        # Drop rows without APPLY_ID
        group = group.dropna(subset=["APPLY_ID"])
        if len(group) == 0:
            continue

        # Select all rows if fewer than n are available
        sample_n = min(n, len(group))
        # Prefer more complete rows
        # Count missing values per row; fewer missing values mean a more complete row
        group["missing_cnt"] = group.isna().sum(axis=1)
        # Prefer rows with the fewest missing values
        group_sorted = group.sort_values("missing_cnt")
        sample_rows = group_sorted.head(sample_n)
        #sample_rows = group_sorted.head(max(max(50,sample_n*2), sample_n)).sample(sample_n, random_state=seed)
        #sample_rows = group.sample(sample_n, random_state=seed)
        # Extract the apply_id list
        apply_ids = sample_rows["APPLY_ID"].tolist()
        result[dept] = apply_ids
        for app in apply_ids:
            row = input_df[input_df["APPLY_ID"] == app].iloc[0]

            surgery_time = row["surgery_duration_min"]
            hospital_days = row["length_of_stay_days"]
            anesthesia_time = row["anesthesia_duration_min"]

            # Save as a list; change to a dict if needed
            real_time_list[app] = [
                surgery_time,anesthesia_time,hospital_days]
            patient_info_list[app] = [row.get(c, " ") for c in cols]
    return result, real_time_list, patient_info_list


# Step 2: General call interface
def call_openai(model, tem, prompt, retries=3, delay=5):
    messages = [
        {"role": "system", "content": "You are a professional multi-agent task assistant."},
        {"role": "user", "content": prompt}
    ]
    for attempt in range(retries):
        try:
            response = openai_client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=tem
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"⚠️ OpenAI call failed, attempt {attempt+1}/{retries}，error：{e}")
            time.sleep(delay)
    return None


# Example call for qwen3-1.7b
if __name__ == "__main__":
    model = "gpt-4" #"qwen-max" "gemini-2.5-pro" # "gpt-4o" # gpt-3.5-turbo # "deepseek-v3"
    tem = 0.2
    results = []
    csv_path = "../data/feature_finding/feature_rank_aggregated_summary.csv"
    input_df = safe_read_csv("../data/feature_finding/combined_feature_analysis_df.csv")
    target_departments = [
        "thoracic_surgery_unit","ophthalmology_unit","orthopedic_surgery_unit","urology_surgery_unit","pancreatic_surgery_unit","neurosurgery_unit","liver_surgery_ward","gastrointestinal_surgery_ward",
        "pediatric_surgery_unit","plastic_burn_surgery_unit","cardiac_surgery_unit","gastroenterology_unit"]
    # target_departments = target_departments[0:1]
    # call_openai(model, tem, "1+1", retries=3, delay=5)
    one_dep_test_size = 200
    picked_test_patient,real_time_list,patient_info_list = pick_apply_ids_by_dept(target_departments, input_df, one_dep_test_size, seed=42)
    csv_file = f"result/{model}_test_results_{one_dep_test_size}_{len(target_departments)}.csv"
    done = set()
    if os.path.exists(csv_file):
        with open(csv_file, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 2:
                    apply_id, prompt_type = row[0], row[1]
                    done.add((apply_id, prompt_type))
    # If the file does not exist, write the header first
    else:
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["apply_id", "prompt_type",
                             "surgical_duration", "anesthesia_duration", "length_hospital_stay"
                             "real_surgical_duration", "real_anesthesia_duration", "real_length_hospital_stay",
                               "age", "sex", "surgery_type", "patient_source", "height", "weight",
        "primary_discharge_diagnosis", "patient_department", "receiving_department", "performed_surgery", "ASA_grade", "surgery_grade","incision_grade"])
    for department in target_departments:
        for apply_id in picked_test_patient[department]:
            prompts = generate_joint_prompt(input_df, apply_id, csv_path)
            prompt_list = [
                ("0-shot", prompts["0-shot"]),
                ("0-shot+XGB", prompts["0-shot+XGB"]),
                ("few-shot", prompts["few-shot"]),
                ("few-shot+XGB", prompts["few-shot+XGB"])
            ]
            for pname, ptext in prompt_list:
                # if (str(apply_id), pname) in done:
                #     print(f"Skip：{apply_id} - {pname}（already exists）")
                #     continue
                real_sury_dur, real_auth_dur, real_hosp_dur = real_time_list[apply_id]
                res = call_openai(model, tem, ptext, retries=3, delay=5)
                try:
                    eval_sury_dur, eval_auth_dur, eval_hosp_dur = map(int, res.split(","))
                except:
                    eval_sury_dur, eval_auth_dur, eval_hosp_dur = -1, -1, -1
                # Append one row
                with open(csv_file, "a", newline="", encoding="utf-8") as f:
                    writer = csv.writer(f)
                    writer.writerow([apply_id, pname, eval_sury_dur, eval_auth_dur, eval_hosp_dur,real_sury_dur, real_auth_dur,
                                     real_hosp_dur,  *patient_info_list[apply_id]])
                diff_sury = eval_sury_dur - real_sury_dur
                diff_auth = eval_auth_dur - real_auth_dur
                diff_hosp = eval_hosp_dur - real_hosp_dur
                print(
                    f"{pname}\n"
                    f"  surgical_duration:    predicted={eval_sury_dur:.1f}  | actual={real_sury_dur:.1f}  | difference={diff_sury:+.1f}\n"
                    f"  anesthesia_duration:    predicted={eval_auth_dur:.1f}  | actual={real_auth_dur:.1f}  | difference={diff_auth:+.1f}\n"
                    f"  length_of_stay_days:    predicted={eval_hosp_dur:.1f}  | actual={real_hosp_dur:.1f}  | difference={diff_hosp:+.1f}\n"
                )
                done.add((str(apply_id), pname))




