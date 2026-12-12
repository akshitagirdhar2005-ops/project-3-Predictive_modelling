"""Predict Pass/Fail for a single new student using the best model."""
import pandas as pd


def predict_student(model, feature_names, **values):
    row = pd.DataFrame([values])[feature_names]
    p_pass = model.predict_proba(row)[0, 1]
    return ("PASS" if p_pass >= 0.5 else "FAIL"), p_pass
