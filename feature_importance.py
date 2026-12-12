"""Task 4: Interpret results - feature importance and coefficients."""
import os
import pandas as pd

import config


def compute_feature_importance(models, feature_names):
    dt = pd.Series(models["Decision Tree"].named_steps["clf"].feature_importances_,
                   index=feature_names).sort_values()
    rf = pd.Series(models["Random Forest"].named_steps["clf"].feature_importances_,
                   index=feature_names).sort_values()
    lr = pd.Series(models["Logistic Regression"].named_steps["clf"].coef_[0],
                   index=feature_names).sort_values()
    pd.DataFrame({"DecisionTree": dt, "RandomForest": rf, "LogReg_coef": lr}).to_csv(
        os.path.join(config.RESULT_DIR, "feature_importance.csv"))
    return dt, rf, lr


def interpret_results(rf_importance):
    top = rf_importance.sort_values(ascending=False)
    lines = ["Feature importance ranking (Random Forest):"]
    lines += [f"  {i}. {f}: {v:.3f}" for i, (f, v) in enumerate(top.items(), 1)]
    lines += [
        "",
        f"- '{top.index[0]}' is the strongest predictor, followed by "
        f"'{top.index[1]}' and '{top.index[2]}'.",
        "- Positive Logistic Regression coefficients raise the chance of passing; negative lower it.",
        "- Students predicted as 'Fail' can receive early interventions (mentoring, extra classes).",
        "- Accuracy alone can mislead on imbalanced classes, so F1-score and the confusion matrix are also checked.",
    ]
    text = "\n".join(lines)
    with open(os.path.join(config.RESULT_DIR, "interpretation.txt"), "w") as f:
        f.write(text)
    return text
