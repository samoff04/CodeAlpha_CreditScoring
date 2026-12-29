import joblib
import numpy as np
from lightgbm import LGBMClassifier, early_stopping
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import MODELS, load_data, split_data

MISSED_DEFAULT_COST = 10
REJECTED_GOOD_COST = 1


def preprocessor():
    numbers = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    text = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(handle_unknown="ignore"),
    )
    return ColumnTransformer(
        [
            ("num", numbers, make_column_selector(dtype_include="number")),
            ("cat", text, make_column_selector(dtype_include="category")),
        ]
    )


def total_cost(y, prob, threshold):
    rejected = prob >= threshold
    missed = ((y == 1) & ~rejected).sum()
    wrong = ((y == 0) & rejected).sum()
    return missed * MISSED_DEFAULT_COST + wrong * REJECTED_GOOD_COST


def main():
    X, y, gender = load_data()
    X_train, X_valid, X_test, y_train, y_valid, y_test, _ = split_data(X, y, gender)

    baselines = {
        "Logistic Regression": make_pipeline(
            preprocessor(), LogisticRegression(max_iter=1000)
        ),
        "Random Forest": make_pipeline(
            preprocessor(),
            RandomForestClassifier(
                n_estimators=200, min_samples_leaf=50, n_jobs=-1, random_state=42
            ),
        ),
    }

    print("Validation ROC-AUC")
    for name, model in baselines.items():
        model.fit(X_train, y_train)
        score = roc_auc_score(y_valid, model.predict_proba(X_valid)[:, 1])
        print(f"{name}: {score:.3f}")

    model = LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.02,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )
    model.fit(
        X_train,
        y_train,
        eval_X=X_valid,
        eval_y=y_valid,
        eval_metric="auc",
        callbacks=[early_stopping(100, verbose=False)],
    )
    valid_prob = model.predict_proba(X_valid)[:, 1]
    print(f"LightGBM: {roc_auc_score(y_valid, valid_prob):.3f}")

    thresholds = np.arange(0.01, 0.60, 0.01)
    threshold = min(thresholds, key=lambda t: total_cost(y_valid, valid_prob, t))

    test_prob = model.predict_proba(X_test)[:, 1]
    test_pred = test_prob >= threshold
    print("\nFinal test results (LightGBM)")
    print(f"ROC-AUC:   {roc_auc_score(y_test, test_prob):.3f}")
    print(f"Threshold: {threshold:.2f}")
    print(f"Precision: {precision_score(y_test, test_pred, zero_division=0):.3f}")
    print(f"Recall:    {recall_score(y_test, test_pred):.3f}")
    print(f"F1-score:  {f1_score(y_test, test_pred):.3f}")

    MODELS.mkdir(exist_ok=True)
    joblib.dump(
        {"model": model, "threshold": float(threshold), "sample": X_test.head(100)},
        MODELS / "model.joblib",
    )
    print("\nModel saved to models/model.joblib")


if __name__ == "__main__":
    main()