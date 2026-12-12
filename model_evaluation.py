"""Task 3: Evaluate models using accuracy, precision, recall and F1-score."""
import os
import pandas as pd
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)

import config


def evaluate_models(models, X, y, X_test, y_test):
    rows, predictions, probabilities = [], {}, {}
    for name, model in models.items():
        pred = model.predict(X_test)
        predictions[name] = pred
        probabilities[name] = model.predict_proba(X_test)[:, 1]
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred),
            "Recall": recall_score(y_test, pred),
            "F1-score": f1_score(y_test, pred),
            "5-fold CV F1": cross_val_score(model, X, y, cv=config.CV_FOLDS, scoring="f1").mean(),
        })
    results = pd.DataFrame(rows).set_index("Model").round(3)
    results.to_csv(os.path.join(config.RESULT_DIR, "model_comparison.csv"))

    best_name = results["F1-score"].idxmax()
    report = classification_report(y_test, predictions[best_name], target_names=["Fail", "Pass"])
    with open(os.path.join(config.RESULT_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Best model: {best_name}\n\n{report}")
    return results, best_name, predictions, probabilities, report
