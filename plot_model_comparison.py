"""Graph 1: Bar chart comparing model metrics."""
import os
import matplotlib.pyplot as plt

import config


def plot_model_comparison(results):
    ax = results[["Accuracy", "Precision", "Recall", "F1-score"]].plot(
        kind="bar", figsize=(9, 5), rot=0, width=0.8)
    ax.set_title("Model Performance Comparison")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.2f", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(config.GRAPH_DIR, "1_model_comparison.png"), dpi=150)
