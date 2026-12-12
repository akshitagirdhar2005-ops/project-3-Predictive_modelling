"""Graph 3: ROC curves with AUC."""
import os
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

import config


def plot_roc_curves(probabilities, y_test):
    plt.figure(figsize=(6, 5))
    for name, prob in probabilities.items():
        fpr, tpr, _ = roc_curve(y_test, prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.2f})")
    plt.plot([0, 1], [0, 1], "k--", alpha=0.5)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(config.GRAPH_DIR, "3_roc_curves.png"), dpi=150)
