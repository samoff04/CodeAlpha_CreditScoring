import joblib
import pandas as pd

from data import MODELS, load_data, split_data


def main():
    saved = joblib.load(MODELS / "model.joblib")
    model, threshold = saved["model"], saved["threshold"]

    X, y, gender = load_data()
    _, _, X_test, _, _, y_test, g_test = split_data(X, y, gender)

    contrib = model.predict(X_test.head(5000), pred_contrib=True)[:, :-1]
    importance = pd.Series(abs(contrib).mean(axis=0), index=X_test.columns)
    print("Top 10 factors behind predictions")
    print(importance.sort_values(ascending=False).head(10).round(3))

    result = pd.DataFrame(
        {
            "gender": g_test.astype(str),
            "actual": y_test,
            "rejected": model.predict_proba(X_test)[:, 1] >= threshold,
        }
    )
    print("\nFairness check by gender")
    for name, group in result.groupby("gender"):
        good = group[group["actual"] == 0]
        print(
            f"{name}: people={len(group)}, "
            f"rejected={group['rejected'].mean():.1%}, "
            f"good applicants rejected={good['rejected'].mean():.1%}"
        )


if __name__ == "__main__":
    main()