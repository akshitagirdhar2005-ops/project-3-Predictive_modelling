"""Task 2 and 3: Select ML algorithms and train them on the training set."""
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

import config


def build_models():
    return {
        "Decision Tree": Pipeline([
            ("clf", DecisionTreeClassifier(max_depth=4, random_state=config.RANDOM_STATE))]),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000))]),
        "Random Forest": Pipeline([
            ("clf", RandomForestClassifier(n_estimators=200, random_state=config.RANDOM_STATE))]),
    }


def train_models(X_train, y_train):
    models = build_models()
    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"Trained: {name}")
    return models
