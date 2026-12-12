"""
CET3001 - Educational Data Mining and Learning Analytics
Experiment 3: Predictive Modeling for Student Performance

"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.dependency_installer import install_missing_packages
install_missing_packages()

import matplotlib.pyplot as plt
import seaborn as sns

import config
from backend.data_loader import load_dataset
from backend.data_splitting import split_dataset
from backend.model_training import train_models
from backend.model_evaluation import evaluate_models
from backend.feature_importance import compute_feature_importance, interpret_results
from backend.student_predictor import predict_student
from frontend.plot_model_comparison import plot_model_comparison
from frontend.plot_confusion_matrix import plot_confusion_matrices
from frontend.plot_roc_curve import plot_roc_curves
from frontend.plot_feature_importance import plot_feature_importance
from frontend.plot_decision_tree import plot_decision_tree


def main():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    os.makedirs(config.GRAPH_DIR, exist_ok=True)
    os.makedirs(config.RESULT_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="viridis")

    print("\n[1/6] Loading dataset")
    df = load_dataset()
    print(df.head())
    print("Class distribution:\n", df[config.TARGET_COLUMN].value_counts())

    print("\n[2/6] Splitting into train and test sets")
    X, y, X_train, X_test, y_train, y_test = split_dataset(df)
    feature_names = X.columns.tolist()

    print("\n[3/6] Training models")
    models = train_models(X_train, y_train)

    print("\n[4/6] Evaluating models")
    results, best_name, predictions, probabilities, report = evaluate_models(
        models, X, y, X_test, y_test)
    print(results)
    print(f"\nBest model by F1-score: {best_name}\n{report}")

    print("[5/6] Interpreting results")
    dt, rf, lr = compute_feature_importance(models, feature_names)
    print(interpret_results(rf))

    print("\n[6/6] Creating graphs")
    plot_model_comparison(results)
    plot_confusion_matrices(predictions, y_test)
    plot_roc_curves(probabilities, y_test)
    plot_feature_importance(dt, rf, lr)
    plot_decision_tree(models, feature_names)

    if config.CSV_PATH is None:
        label, p = predict_student(
            models[best_name], feature_names, attendance=82, study_hours=4.5,
            previous_marks=70, assignment_score=75, quiz_score=72, lms_logins=30)
        print(f"\nSample student prediction ({best_name}): {label} (P(pass) = {p:.2f})")

    print(f"\nDone. Graphs: {config.GRAPH_DIR}\nResults: {config.RESULT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
