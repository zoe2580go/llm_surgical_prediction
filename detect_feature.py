import chardet
import pandas as pd
import numpy as np
from tqdm import tqdm
import os
import chardet
import numpy as np
import pandas as pd
from typing import List, Tuple

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.utils import Bunch


def safe_read_csv(path):
    with open(path, "rb") as f:
        enc = chardet.detect(f.read(50000))["encoding"]
    try:
        return pd.read_csv(path, encoding=enc, low_memory=False)
    except Exception:
        print(f"⚠️ {path} read {enc} failed, switching to gb18030 ...")
        return pd.read_csv(path, encoding="gb18030", low_memory=False)


# ======== General analysis functions ========
def get_top20(df, name):
    diag_col = next((c for c in df.columns if "primary_discharge_diagnosis" in c), None)
    dept_col = next((c for c in df.columns if "patient_department" in c), None)
    if not diag_col or not dept_col:
        print(f"⚠️ {name}: missing required columns")
        return None

    tmp = df[[diag_col, dept_col]].dropna(subset=[diag_col]).copy()
    tmp.columns = ["primary_discharge_diagnosis", "patient_department"]

    total = len(tmp)

    # Calculate Top 20 primary_discharge_diagnosis
    count_series = tmp["primary_discharge_diagnosis"].value_counts().head(20)
    top20 = count_series.reset_index()
    top20.columns = ["primary_discharge_diagnosis", "count"]
    top20["count"] = pd.to_numeric(top20["count"], errors="coerce")
    top20["proportion"] = (top20["count"] / total * 100).round(2).astype(str) + "%"

    # Top 5 common departments and counts for each diagnosis
    def summarize_departments(x):
        dept_count = (
            x.value_counts()
            .sort_values(ascending=False)
            .head(5)
        )
        return ", ".join([f"{d}({c})" for d, c in dept_count.items()])

    dept_info = (
        tmp.groupby("primary_discharge_diagnosis")["patient_department"]
        .apply(summarize_departments)
        .reset_index()
    )

    result = pd.merge(top20, dept_info, on="primary_discharge_diagnosis", how="left")
    result.insert(0, "data_source", name)  # Add a source column for easier distinction

    print(f"\n📊 {name} primary_discharge_diagnosis Top 20:")
    print(result)
    return result


def data_analysis(experiment_df,surgery_df,monitor_df):
    print(f"✅ experiment_df.csv: {experiment_df.shape}")
    print(f"✅ surgery_df.csv: {surgery_df.shape}")
    print(f"✅ monitor_df.csv: {monitor_df.shape}")

    # Step 1: select diseases primary_discharge_diagnosis
    exp_result = get_top20(experiment_df, "lab_tests")
    sur_result = get_top20(surgery_df, "surgery")
    mon_result = get_top20(monitor_df, "monitoring")

    output_path = "primary_discharge_diagnosis_top20_summary.xlsx"
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        exp_result.to_excel(writer, index=False, sheet_name="lab_tests")
        sur_result.to_excel(writer, index=False, sheet_name="surgery")
        mon_result.to_excel(writer, index=False, sheet_name="monitoring")
# data_analysis()
def data_clean(experiment_df,surgery_df,monitor_df):
    # surgery time x y
    # anesthesia time x y
    # hospital stay time x y
    # Ensure time fields are converted to datetime format
    # ===== Step 0. Convert time columns to datetime =====
    time_cols = ["admission_time", "discharge_time", "surgery_start_time", "surgery_end_time", "anesthesia_start_time", "anesthesia_end_time"]
    for col in time_cols:
        surgery_df[col] = pd.to_datetime(surgery_df[col], errors="coerce")

    # ===== Step 1. Drop rows with missing values in required columns =====
    required_cols = [
        "discharge_time", "admission_time", "age", "sex", "surgery_type", "patient_source",
        "height", "weight", "primary_discharge_diagnosis", "patient_department", "receiving_department",
        "performed_surgery", "surgery_start_time", "surgery_end_time", "anesthesia_start_time", "anesthesia_end_time"
    ]
    surgery_df = surgery_df.dropna(subset=required_cols, how="any").copy()
    print(f"✅ Remaining records after dropping rows with missing values: {len(surgery_df)} records")

    # ===== Step 2. Calculate duration metrics =====
    # surgical duration in minutes
    surgery_df["surgery_duration_min"] = (surgery_df["surgery_end_time"] - surgery_df["surgery_start_time"]).dt.total_seconds() / 60
    # length of hospital stay in days
    surgery_df["length_of_stay_days"] = (surgery_df["discharge_time"] - surgery_df["admission_time"]).dt.days
    # anesthesia duration in minutes
    surgery_df["anesthesia_duration_min"] = (surgery_df["anesthesia_end_time"] - surgery_df["anesthesia_start_time"]).dt.total_seconds() / 60

    # Round values
    surgery_df["surgery_duration_min"] = surgery_df["surgery_duration_min"].round(1)
    surgery_df["anesthesia_duration_min"] = surgery_df["anesthesia_duration_min"].round(1)

    # ===== Step 3. Filter specified patient departments =====
    target_departments = [
        "thoracic_surgery_unit",
        "ophthalmology_unit",
        "orthopedic_surgery_unit",
        "urology_surgery_unit",
        "pancreatic_surgery_unit",
        "neurosurgery_unit",
        "liver_surgery_ward",
        "gastrointestinal_surgery_ward",
        "pediatric_surgery_unit",
        "plastic_burn_surgery_unit",
        "cardiac_surgery_unit",
        "gastroenterology_unit"
    ]
    filtered_df = surgery_df[surgery_df["patient_department"].isin(target_departments)].copy()
    print(f"✅ Remaining records after filtering target departments: {len(filtered_df)} records")

    # ===== Step 4. Export results =====
    filtered_df.to_csv("filtered_surgery_df.csv", index=False, encoding="utf-8-sig")
    return

def xgb_param_tuning(df, target_col, param_grid=None, n_splits=5, save_path=None):
    """
    🔍 XGBoost hyperparameter selection based on 5-fold cross-validation
    -----------------------------------------------------
    Parameters:
        df : pd.DataFrame
            DataFrame containing all features and the target column
        target_col : str
            Target variable name (y)
        param_grid : dict, optional
            Parameter search space; common ranges are used by default
        n_splits : int, default=5
            Number of folds for K-fold cross-validation
        save_path : str, optional
            If provided, results will be saved as a CSV file

    Return:
        best_params : dict
            Best parameter combination
        best_rmse : float
            Corresponding mean RMSE
    """
    import numpy as np
    import pandas as pd
    from xgboost import XGBRegressor
    from sklearn.model_selection import GridSearchCV, KFold
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline

    # === Default search space ===
    if param_grid is None:
        param_grid = {
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.2, 0.3],
            'n_estimators': [300,400,500],
            'subsample': [0.8],
            'colsample_bytree': [0.8]
        }

    # === Split X and y ===
    df = df.dropna(subset=[target_col]).copy()
    y = df[target_col].astype(float)
    X = df.drop(columns=[target_col])

    # Automatically distinguish categorical and numeric features
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]

    # === Preprocessing pipeline ===
    numeric_tf = Pipeline([("imp", SimpleImputer(strategy="median"))])
    cat_tf = Pipeline([
        ("imp", SimpleImputer(strategy="most_"
                                       "frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))
    ])
    preproc = ColumnTransformer([
        ("num", numeric_tf, num_cols),
        ("cat", cat_tf, cat_cols)
    ])

    # === Define model and CV ===
    xgb = XGBRegressor(
        random_state=42,
        n_jobs=-1,
        tree_method='gpu_hist',  # train with GPU
        predictor='gpu_predictor',  # predict with GPU
        gpu_id=0
    )

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)

    pipe = Pipeline([
        ("preprocess", preproc),
        ("xgb", xgb)
    ])

    # === Grid search ===
    grid = GridSearchCV(
        estimator=pipe,
        param_grid={'xgb__' + k: v for k, v in param_grid.items()},
        scoring='neg_root_mean_squared_error',
        cv=kf,
        n_jobs=-1,
        verbose=2
    )

    print(f"\n🚀 Start tuning for target: {target_col} ({n_splits}-fold CV)")
    grid.fit(X, y)

    best_params = {k.replace('xgb__', ''): v for k, v in grid.best_params_.items()}
    best_rmse = -grid.best_score_

    print(f"✅ Best params for {target_col}: {best_params}")
    print(f"📏 Best CV RMSE: {best_rmse:.3f}")

    # Save results
    if save_path:
        result_df = pd.DataFrame([{
            "Target": target_col,
            **best_params,
            "RMSE_CV": best_rmse
        }])
        if not save_path.endswith(".csv"):
            save_path += ".csv"
        mode = 'a' if os.path.exists(save_path) else 'w'
        header = not os.path.exists(save_path)
        result_df.to_csv(save_path, index=False, encoding="utf-8-sig", mode=mode, header=header)
        print(f"📄 Results saved to: {save_path}")

    return best_params, best_rmse

"""
Structured features → importance/correlation analysis（merge multiple data sources and evaluate three targets separately）
- Read：surgery_df / experiment_df / monitor_df （merge by APPLY_ID with left joins）
- Target (y): surgery_duration_min、length_of_stay_days、anesthesia_duration_min (in surgery_df)
- Features (x): all available columns from the three tables (excluding targets and APPLY_ID)
- Methods：XGBoost feature_importance + SHAP (mean |abs|) + Spearman correlation for numeric features
- Output：one CSV per target（feature-importance ranking），plus basic statistics and correlation tables
"""
def related_analysis(experiment_df, surgery_df, monitor_df, test_ids=None):
    import warnings
    import pandas as pd
    import numpy as np
    from xgboost import XGBRegressor
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import OneHotEncoder
    from sklearn.impute import SimpleImputer
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    warnings.filterwarnings("ignore")

    # ========================
    # 🧹 STEP 1: Data preparation
    # ========================
    for df in [experiment_df, surgery_df, monitor_df]:
        if "APPLY_ID" in df.columns:
            df["APPLY_ID"] = df["APPLY_ID"].astype(str)

    surgery_keep = [
        "APPLY_ID","age","sex","height","weight","performed_surgery","primary_discharge_diagnosis","patient_department",
        "ASA_grade","surgery_grade","incision_grade","anesthesia_method_name",
        "surgery_duration_min","length_of_stay_days","anesthesia_duration_min"
    ]
    experiment_keep = [
        "APPLY_ID","carbon_dioxide_partial_pressure","hemoglobin","hematocrit","platelet_count","albumin",
        "alkaline_phosphatase","alanine_aminotransferase","aspartate_aminotransferase","urea","calcium","chloride","creatine_kinase",
        "creatinine","serum_inorganic_phosphorus","potassium","sodium","total_bilirubin","total_protein",
        "activated_partial_thromboplastin_time","fibrinogen","international_normalized_ratio"
    ]
    monitor_keep = [
        "APPLY_ID","RR_mean","RR_std","RR_apnea_ratio","RR_delta",
        "SpO2_mean","SpO2_min","SpO2_std","SpO2_hypoxia_ratio","SpO2_recovery",
        "ETCO2_mean","ETCO2_std","ETCO2_hyper_ratio","ETCO2_hypo_ratio","ETCO2_slope"
    ]

    surgery_df = surgery_df[[c for c in surgery_keep if c in surgery_df.columns]].copy()
    experiment_df = experiment_df[[c for c in experiment_keep if c in experiment_df.columns]].copy()
    monitor_df = monitor_df[[c for c in monitor_keep if c in monitor_df.columns]].copy()

    df_all = surgery_df.merge(experiment_df, on="APPLY_ID", how="left") \
                       .merge(monitor_df, on="APPLY_ID", how="left")
    df_all_except_monitor = surgery_df.merge(experiment_df, on="APPLY_ID", how="left")

    # # Removelength_of_stay_days ≤ 1  samples
    # if "length_of_stay_days" in df_all.columns:
    #     before = len(df_all)
    #     df_all = df_all[df_all["length_of_stay_days"].fillna(2) > 1]
    #     print(f"🧹 Removedlength_of_stay_days ≤1 days: {before - len(df_all)} rows")

    targets = ["surgery_duration_min","length_of_stay_days","anesthesia_duration_min"]
    target_to_output = {
        "surgery_duration_min": "surgical_duration",
        "anesthesia_duration_min": "anesthesia_duration",
        "length_of_stay_days": "length_hospital_stay",
    }

    # Map ordinal grade classes
    roman_map = {"Ⅰ":1,"Ⅱ":2,"Ⅲ":3,"Ⅳ":4,"Ⅴ":5}
    if "surgery_grade" in df_all.columns:
        df_all["surgery_grade_num"] = df_all["surgery_grade"].map(roman_map)
    if "incision_grade" in df_all.columns:
        df_all["incision_grade_num"] = df_all["incision_grade"].astype(str).str.extract(r"([ⅠⅡⅢⅣⅤ])",expand=False).map(roman_map)

    # ========================
    # 🚫 STEP 2: Outlier cleaning functions
    # ========================
    def remove_outliers(df, col, method="iqr", factor=1.5):
        """Remove outliers by IQR or z-score"""
        if df[col].isnull().all(): return df
        if method == "iqr":
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            lower, upper = q1 - factor*iqr, q3 + factor*iqr
            mask = (df[col] >= lower) & (df[col] <= upper)
        else:
            z = (df[col] - df[col].mean()) / df[col].std(ddof=0)
            mask = np.abs(z) <= factor
        removed = len(df) - mask.sum()
        return df[mask], removed

    def clean_by_department(df, targets):
        """Clean outliers by department"""
        cleaned_list = []
        total_removed = 0
        for dept, sub in df.groupby("patient_department"):
            sub_clean = sub.copy()
            removed_count = 0
            for tgt in targets:
                if tgt in sub_clean.columns and sub_clean[tgt].notna().sum() > 10:
                    sub_clean, r = remove_outliers(sub_clean, tgt, "iqr", 1.5)
                    removed_count += r
            total_removed += removed_count
            cleaned_list.append(sub_clean)
            print(f"🧩 {dept} removed outliers: {removed_count} rows")
        return pd.concat(cleaned_list, ignore_index=True)

    df_all = clean_by_department(df_all, targets)

    # ========================
    # 🤖 STEP 3: Model training and evaluation
    # ========================
    xgb_params = dict(
        n_estimators=300, learning_rate=0.06, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )

    def train_and_eval(df_in, target, return_preds=False):
        exclude = set(targets + ["APPLY_ID"])
        num_cols = [c for c in df_in.columns if c not in exclude and pd.api.types.is_numeric_dtype(df_in[c])]
        cat_cols = [c for c in df_in.columns if c not in exclude and c not in num_cols]

        preproc = ColumnTransformer([
            ("num", SimpleImputer(strategy="median"), num_cols),
            ("cat", Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01))
            ]), cat_cols)
        ])

        data = df_in.dropna(subset=[target]).copy()
        if len(data) < 100:
            return None

        y = data[target].astype(float)
        X = data.drop(columns=["APPLY_ID"] + targets, errors="ignore")

        # ========= Case 1: External test-set APPLY_ID values are provided =========
        if test_ids is not None and "APPLY_ID" in data.columns:
            mask_test = data["APPLY_ID"].astype(str).isin(test_ids)
            n_test = mask_test.sum()

            # Skip this department if it has no samples in the test set
            if n_test == 0:
                return None

            # ✅ Training set is unchanged: use all samples from the current department for training
            X_train, y_train = X[~mask_test], y[~mask_test]

            # Test set: use only samples whose APPLY_ID is in test_ids
            X_test, y_test = X[mask_test], y[mask_test]
            apply_id_test = data.loc[mask_test, "APPLY_ID"].astype(str)

        else:
            # ========= Case 2: No external test set is provided; fall back to the original 80/20 random split =========
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )
            apply_id_test = data.loc[X_test.index, "APPLY_ID"].astype(str)

        # Model pipeline
        pipe = Pipeline([
            ("prep", preproc),
            ("model", XGBRegressor(**xgb_params))
        ])

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # Metrics
        R2 = r2_score(y_test, y_pred)
        MAE = mean_absolute_error(y_test, y_pred)
        RMSE = mean_squared_error(y_test, y_pred, squared=False)

        # ========= Added accuracy: predictions within 10% of ground truth are counted as correct=========
        y_true = y_test.values
        y_pred_arr = np.array(y_pred)

        # Avoid division by zero: samples with zero ground truth are excluded from accuracy
        denom = np.where(y_true != 0, np.abs(y_true), np.nan)
        rel_err = np.abs(y_pred_arr - y_true) / denom
        acc = np.nanmean(rel_err <= 0.10)  # 10% or less is treated as correct

        if return_preds:
            pred_df = pd.DataFrame({
                "apply_id": apply_id_test.values,
                "pred": y_pred,
                "real": y_test.values,
            })
            return R2, MAE, RMSE, acc, len(y_test), pred_df
        return R2, MAE, RMSE, acc, len(y_test)

    # ========================
    # 📊 STEP 4: Department-level evaluation
    # ========================
    results = []
    pred_store = {t: [] for t in targets}
    print("\n🚀 Department-level prediction accuracy after outlier cleaning and filtering length-of-stay <= 1 day samples:")
    for tgt in targets:
        if tgt == 'length_of_stay_days':
            for dept, sub in df_all.groupby("patient_department"):
                res = train_and_eval(sub, tgt, return_preds=True)
                if res:
                    R2, MAE, RMSE, ACC, N, pred_df = res
                    results.append([dept, tgt, R2, MAE, RMSE, ACC, N])
                    pred_store[tgt].append(pred_df)
        else:
            for dept, sub in df_all_except_monitor.groupby("patient_department"):
                res = train_and_eval(sub, tgt, return_preds=True)
                if res:
                    R2, MAE, RMSE, ACC, N, pred_df = res
                    results.append([dept, tgt, R2, MAE, RMSE, ACC, N])
                    pred_store[tgt].append(pred_df)

    if results:
        out = pd.DataFrame(results, columns=["patient_department", "target_variable", "R²", "MAE", "RMSE", "Accuracy_10pct", "sample_count"])
        out = out.sort_values(["target_variable", "R²"], ascending=[True, False])
        print("\n📊 Department-level prediction results：")
        print(out.to_string(index=False, float_format="%.3f"))
        out.to_csv("xgb_accuracy_by_dept_100.csv", index=False,
                   encoding="utf-8-sig", float_format="%.3f")
        print("\n✅ Cleaned results saved to xgb_accuracy_by_dept_100.csv")
    else:
        print("⚠️ No valid results。")

    pred_rows = []
    for tgt, parts in pred_store.items():
        if not parts:
            continue
        merged = pd.concat(parts, ignore_index=True).drop_duplicates(subset=["apply_id"])
        out_name = target_to_output.get(tgt, tgt)
        merged = merged.rename(columns={"pred": out_name, "real": f"real_{out_name}"})
        pred_rows.append(merged)

    if pred_rows:
        pred_df = pred_rows[0]
        for df_part in pred_rows[1:]:
            pred_df = pred_df.merge(df_part, on="apply_id", how="outer")

        base = surgery_df.copy()
        if "APPLY_ID" in base.columns:
            base["apply_id"] = base["APPLY_ID"].astype(str)
        else:
            base["apply_id"] = base["apply_id"].astype(str)

        feature_cols = ["apply_id"]
        for col in [
            "age",
            "sex",
            "surgery_type",
            "patient_source",
            "height",
            "weight",
            "primary_discharge_diagnosis",
            "patient_department",
            "receiving_department",
            "performed_surgery",
            "ASA_grade",
            "surgery_grade",
            "incision_grade",
        ]:
            if col in base.columns:
                feature_cols.append(col)

        base = base[feature_cols].drop_duplicates(subset=["apply_id"])
        pred_df = pred_df.merge(base, on="apply_id", how="left")

        output_cols = [
            "apply_id",
            "surgical_duration",
            "anesthesia_duration",
            "length_hospital_stay",
            "real_surgical_duration",
            "real_anesthesia_duration",
            "real_length_hospital_stay",
            "age",
            "sex",
            "surgery_type",
            "patient_source",
            "height",
            "weight",
            "primary_discharge_diagnosis",
            "patient_department",
            "receiving_department",
            "performed_surgery",
            "ASA_grade",
            "surgery_grade",
            "incision_grade",
        ]
        for col in output_cols:
            if col not in pred_df.columns:
                pred_df[col] = -1
        pred_df = pred_df[output_cols].fillna(-1)
        pred_df.to_csv("xgb_predictions_200_12.csv", index=False, encoding="utf-8-sig")


if __name__ == '__main__':
    experiment_path = "../lab_tests_final_input.csv"
    surgery_path = "../input_matching_result.csv"
    monitor_path = "../patient_features_prolite_input.csv"
    experiment_df = safe_read_csv(experiment_path)
    surgery_df = safe_read_csv(surgery_path)
    monitor_df = safe_read_csv(monitor_path)

    filtered_surgery_path = "filtered_surgery_df.csv"
    surgery_df = safe_read_csv(filtered_surgery_path)

    # Read the custom test set and obtain the APPLY_ID list
    test_df = safe_read_csv("../../llm/result/gpt-3.5-turbo_test_results_200_12.csv")
    test_ids = set(test_df["apply_id"].astype(str))

    # The training set remains the experiment_df, surgery_df, and monitor_df above
    related_analysis(experiment_df, surgery_df, monitor_df, test_ids)

# primary_discharge_diagnosis
