"""Graph 2: Confusion matrix for every model."""
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

import config


def plot_confusion_matrices(predictions, y_test):
    fig, axes = plt.subplots(1, len(predictions), figsize=(14, 4))
    for ax, (name, pred) in zip(axes, predictions.items()):
        sns.heatmap(confusion_matrix(y_test, pred), annot=True, fmt="d", cmap="Blues",
                    xticklabels=["Fail", "Pass"], yticklabels=["Fail", "Pass"],
                    ax=ax, cbar=False)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    plt.suptitle("Confusion Matrices")
    plt.tight_layout()
    plt.savefig(os.path.join(config.GRAPH_DIR, "2_confusion_matrices.png"), dpi=150)
