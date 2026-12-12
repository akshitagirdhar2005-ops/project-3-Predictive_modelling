"""Loads the dataset (own CSV or generated) and cleans it."""
import os
import pandas as pd

import config
from backend.data_generation import generate_student_data


def load_dataset():
    if config.CSV_PATH and os.path.exists(config.CSV_PATH):
        df = pd.read_csv(config.CSV_PATH)
        print(f"Loaded dataset from {config.CSV_PATH}")
    else:
        df = generate_student_data()
        df.to_csv(config.DATASET_FILE, index=False)
        print(f"Generated dataset saved to {config.DATASET_FILE}")

    df = df.dropna().reset_index(drop=True)
    for col in df.select_dtypes(include="object").columns:
        if col != config.TARGET_COLUMN:
            df[col] = df[col].astype("category").cat.codes
    return df
