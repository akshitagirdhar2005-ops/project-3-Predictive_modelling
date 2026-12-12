"""Graph 4: Feature importance / coefficients."""
import os
import matplotlib.pyplot as plt

import config


def plot_feature_importance(dt, rf, lr):
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    dt.plot(kind="barh", ax=axes[0], color="teal", title="Decision Tree Importance")
    rf.plot(kind="barh", ax=axes[1], color="darkorange", title="Random Forest Importance")
    lr.plot(kind="barh", ax=axes[2], color="purple", title="Logistic Regression Coefficients")
    plt.tight_layout()
    plt.savefig(os.path.join(config.GRAPH_DIR, "4_feature_importance.png"), dpi=150)
