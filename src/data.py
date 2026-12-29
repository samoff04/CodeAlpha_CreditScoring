from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "application_train.csv"
MODELS = ROOT / "models"


def load_data():
    df = pd.read_csv(DATA)

    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(365243, np.nan)
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["CREDIT_TERM"] = df["AMT_CREDIT"] / df["AMT_ANNUITY"]
    df["EMPLOYED_AGE_RATIO"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]

    for col in df.select_dtypes(exclude="number").columns:
        df[col] = df[col].astype("category")

    y = df["TARGET"]
    gender = df["CODE_GENDER"]
    X = df.drop(columns=["TARGET", "SK_ID_CURR", "CODE_GENDER"])
    return X, y, gender


def split_data(X, y, gender):
    X_train, X_rest, y_train, y_rest, _, g_rest = train_test_split(
        X, y, gender, test_size=0.3, stratify=y, random_state=42
    )
    X_valid, X_test, y_valid, y_test, _, g_test = train_test_split(
        X_rest, y_rest, g_rest, test_size=0.5, stratify=y_rest, random_state=42
    )
    return X_train, X_valid, X_test, y_train, y_valid, y_test, g_test