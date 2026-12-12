"""Graph 5: Decision tree diagram."""
import os
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

import config


def plot_decision_tree(models, feature_names):
    plt.figure(figsize=(18, 8))
    plot_tree(models["Decision Tree"].named_steps["clf"], feature_names=feature_names,
              class_names=["Fail", "Pass"], filled=True, rounded=True, fontsize=8)
    plt.title("Decision Tree (max depth = 4)")
    plt.tight_layout()
    plt.savefig(os.path.join(config.GRAPH_DIR, "5_decision_tree.png"), dpi=150)
