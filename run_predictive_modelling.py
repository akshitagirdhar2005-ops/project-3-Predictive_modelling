"""
CET3001 - Experiment 3: Predictive Modeling for Student Performance
ALL-IN-ONE FILE: only this one file is needed. No other files or folders.

HOW TO RUN: open this file in VS Code and press Run (or: python run_experiment3_single_file.py)
It installs missing libraries by itself and saves results in a folder
called 'exp3_output' next to this file.
"""
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "exp3_output")
GRAPH_DIR = os.path.join(OUT_DIR, "graphs")
RESULT_DIR = os.path.join(OUT_DIR, "results")
for d in (GRAPH_DIR, RESULT_DIR):
    os.makedirs(d, exist_ok=True)

# ---------------- settings ----------------
CSV_PATH = None            # put your own csv path here, e.g. r"C:\data\students.csv"
TARGET_COLUMN = "result"   # 1 = Pass, 0 = Fail
TEST_SIZE = 0.2
RANDOM_STATE = 42
N_STUDENTS = 600

# ---------------- 1. install libraries ----------------
REQUIRED = [("numpy", "numpy"), ("pandas", "pandas"), ("matplotlib", "matplotlib"),
            ("seaborn", "seaborn"), ("scikit-learn", "sklearn")]


def install_missing():
    missing = []
    for pip_name, module in REQUIRED:
        try:
            __import__(module)
        except ImportError:
            missing.append(pip_name)
    if not missing:
        return
    print("Installing:", ", ".join(missing), "(needs internet, wait 1-2 minutes)")
    for extra in ([], ["--user"], ["--break-system-packages"]):
        if subprocess.call([sys.executable, "-m", "pip", "install", *extra, *missing]) == 0:
            break
    else:
        print("Install failed. Run this in terminal:  pip install " + " ".join(missing))
        sys.exit(1)
    import importlib, site
    importlib.invalidate_caches()
    try:
        sys.path.append(site.getusersitepackages())
    except Exception:
        pass


install_missing()

import numpy as np
import pandas as pd
import matplotlib
try:
    import tkinter  # noqa: F401
except ImportError:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report, roc_curve, auc)

sns.set_theme(style="whitegrid", palette="viridis")


# ---------------- 2. data ----------------
def generate_student_data(n=N_STUDENTS, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    attendance = np.clip(rng.normal(75, 15, n), 30, 100)
    study_hours = np.clip(rng.normal(3.5, 1.5, n), 0, 10)
    previous_marks = np.clip(rng.normal(62, 15, n), 15, 100)
    assignment = np.clip(0.5 * previous_marks + 0.3 * attendance + rng.normal(0, 8, n), 0, 100)
    quiz = np.clip(0.4 * previous_marks + 4 * study_hours + rng.normal(0, 8, n), 0, 100)
    lms = np.clip(rng.normal(25, 10, n) + 2 * study_hours, 0, 80).round()
    score = (0.30 * previous_marks + 0.20 * attendance + 0.15 * assignment
             + 0.20 * quiz + 2.0 * study_hours + rng.normal(0, 6, n))
    result = (score > np.percentile(score, 35)).astype(int)
    return pd.DataFrame({"attendance": attendance.round(1), "study_hours": study_hours.round(1),
                         "previous_marks": previous_marks.round(1),
                         "assignment_score": assignment.round(1), "quiz_score": quiz.round(1),
                         "lms_logins": lms, "result": result})


def load_dataset():
    if CSV_PATH and os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
    else:
        df = generate_student_data()
        df.to_csv(os.path.join(OUT_DIR, "student_performance.csv"), index=False)
    df = df.dropna().reset_index(drop=True)
    for col in df.select_dtypes(include="object").columns:
        if col != TARGET_COLUMN:
            df[col] = df[col].astype("category").cat.codes
    return df


# ---------------- 3. main pipeline ----------------
def main():
    print("\n[1/6] Loading dataset")
    df = load_dataset()
    print(df.head())

    print("\n[2/6] Splitting into train and test sets")
    X, y = df.drop(columns=[TARGET_COLUMN]), df[TARGET_COLUMN]
    feature_names = X.columns.tolist()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    print("\n[3/6] Training models")
    models = {
        "Decision Tree": Pipeline([("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE))]),
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
        "Random Forest": Pipeline([("clf", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE))]),
    }
    for name, m in models.items():
        m.fit(X_train, y_train)
        print("Trained:", name)

    print("\n[4/6] Evaluating models")
    rows, preds, probs = [], {}, {}
    for name, m in models.items():
        p = m.predict(X_test)
        preds[name], probs[name] = p, m.predict_proba(X_test)[:, 1]
        rows.append({"Model": name, "Accuracy": accuracy_score(y_test, p),
                     "Precision": precision_score(y_test, p), "Recall": recall_score(y_test, p),
                     "F1-score": f1_score(y_test, p),
                     "5-fold CV F1": cross_val_score(m, X, y, cv=5, scoring="f1").mean()})
    results = pd.DataFrame(rows).set_index("Model").round(3)
    print(results)
    results.to_csv(os.path.join(RESULT_DIR, "model_comparison.csv"))
    best = results["F1-score"].idxmax()
    report = classification_report(y_test, preds[best], target_names=["Fail", "Pass"])
    print(f"\nBest model: {best}\n{report}")
    with open(os.path.join(RESULT_DIR, "classification_report.txt"), "w") as f:
        f.write(f"Best model: {best}\n\n{report}")

    print("[5/6] Interpreting results")
    dt = pd.Series(models["Decision Tree"].named_steps["clf"].feature_importances_, index=feature_names).sort_values()
    rf = pd.Series(models["Random Forest"].named_steps["clf"].feature_importances_, index=feature_names).sort_values()
    lr = pd.Series(models["Logistic Regression"].named_steps["clf"].coef_[0], index=feature_names).sort_values()
    top = rf.sort_values(ascending=False)
    text = "Feature importance ranking (Random Forest):\n" + "\n".join(
        f"  {i}. {k}: {v:.3f}" for i, (k, v) in enumerate(top.items(), 1))
    text += (f"\n\n'{top.index[0]}' is the strongest predictor, followed by '{top.index[1]}' "
             f"and '{top.index[2]}'.")
    print(text)
    with open(os.path.join(RESULT_DIR, "interpretation.txt"), "w") as f:
        f.write(text)

    print("\n[6/6] Creating graphs")
    ax = results[["Accuracy", "Precision", "Recall", "F1-score"]].plot(kind="bar", figsize=(9, 5), rot=0, width=0.8)
    ax.set_title("Model Performance Comparison"); ax.set_ylim(0, 1.05)
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(GRAPH_DIR, "1_model_comparison.png"), dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for a, (name, p) in zip(axes, preds.items()):
        sns.heatmap(confusion_matrix(y_test, p), annot=True, fmt="d", cmap="Blues", cbar=False,
                    xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"], ax=a)
        a.set_title(name); a.set_xlabel("Predicted"); a.set_ylabel("Actual")
    plt.tight_layout(); plt.savefig(os.path.join(GRAPH_DIR, "2_confusion_matrices.png"), dpi=150)

    plt.figure(figsize=(6, 5))
    for name, pr in probs.items():
        fpr, tpr, _ = roc_curve(y_test, pr)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.2f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curves"); plt.legend()
    plt.tight_layout(); plt.savefig(os.path.join(GRAPH_DIR, "3_roc_curves.png"), dpi=150)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    dt.plot(kind="barh", ax=axes[0], color="teal", title="Decision Tree Importance")
    rf.plot(kind="barh", ax=axes[1], color="darkorange", title="Random Forest Importance")
    lr.plot(kind="barh", ax=axes[2], color="purple", title="Logistic Regression Coefficients")
    plt.tight_layout(); plt.savefig(os.path.join(GRAPH_DIR, "4_feature_importance.png"), dpi=150)

    plt.figure(figsize=(18, 8))
    plot_tree(models["Decision Tree"].named_steps["clf"], feature_names=feature_names,
              class_names=["Fail", "Pass"], filled=True, rounded=True, fontsize=8)
    plt.title("Decision Tree (max depth = 4)")
    plt.tight_layout(); plt.savefig(os.path.join(GRAPH_DIR, "5_decision_tree.png"), dpi=150)

    print(f"\nDONE. Everything saved in: {OUT_DIR}")
    if plt.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()
