import os
import chardet
import numpy as np
import pandas as pd

def safe_read_csv(path):
    with open(path, "rb") as f:
        enc = chardet.detect(f.read(50000))["encoding"]
    try:
        return pd.read_csv(path, encoding=enc, low_memory=False)
    except Exception:
        print(f"⚠️ {path} read {enc} failed, switching to gb18030 ...")
        return pd.read_csv(path, encoding="gb18030", low_memory=False)

input_df = safe_read_csv("combined_feature_analysis_df.csv")
