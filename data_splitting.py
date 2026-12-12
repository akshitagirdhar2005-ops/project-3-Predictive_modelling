"""Task 1: Split the dataset into training and testing sets."""
from sklearn.model_selection import train_test_split

import config


def split_dataset(df):
    X = df.drop(columns=[config.TARGET_COLUMN])
    y = df[config.TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE, stratify=y)
    print(f"Train size: {len(X_train)} | Test size: {len(X_test)}")
    return X, y, X_train, X_test, y_train, y_test
