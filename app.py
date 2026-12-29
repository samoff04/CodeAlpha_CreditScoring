from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

saved = joblib.load(Path(__file__).parent / "models" / "model.joblib")
model, threshold, sample = saved["model"], saved["threshold"], saved["sample"]

st.title("Credit Risk Demo")

number = st.number_input("Test applicant number", 0, len(sample) - 1, 0)
row = sample.iloc[[number]].copy()

income = st.number_input(
    "Annual income",
    min_value=1.0,
    value=float(row["AMT_INCOME_TOTAL"].iloc[0]),
    key=f"income_{number}",
)
credit = st.number_input(
    "Loan amount",
    min_value=1.0,
    value=float(row["AMT_CREDIT"].iloc[0]),
    key=f"credit_{number}",
)

row["AMT_INCOME_TOTAL"] = income
row["AMT_CREDIT"] = credit
row["CREDIT_INCOME_RATIO"] = credit / income
row["ANNUITY_INCOME_RATIO"] = row["AMT_ANNUITY"] / income
row["CREDIT_TERM"] = credit / row["AMT_ANNUITY"]

risk = model.predict_proba(row)[0, 1]
st.metric("Risk of payment difficulties", f"{risk:.1%}")

if risk >= threshold:
    st.error("Flag for manual review")
else:
    st.success("Low risk")

contrib = model.predict(row, pred_contrib=True)[0, :-1]
reasons = pd.Series(contrib, index=row.columns)
top = reasons.abs().sort_values(ascending=False).head(8).index
st.subheader("Main factors (positive raises risk)")
st.bar_chart(reasons[top])