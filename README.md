# Credit Scoring Model

Predicts which loan applicants are likely to have payment difficulties,
and explains each prediction.

## Data

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk/data)
(Kaggle). Only `application_train.csv` is used. Place it in `data/`.

## Method

- Treated a placeholder value in employment days as missing
- Added ratio features such as credit to income
- Split data into train (70%), validation (15%) and test (15%)
- Compared Logistic Regression, Random Forest and LightGBM
- Chose the decision threshold assuming a missed defaulter costs 10 times
  more than wrongly flagging a good applicant
- Excluded gender from the model and used it only for a fairness check

## Results

| Model | Validation ROC-AUC |
|---|---|
| Logistic Regression | 0.747 |
| Random Forest | 0.746 |
| **LightGBM** | **0.766** |

**LightGBM on the test set** (threshold 0.08)

| ROC-AUC | Precision | Recall | F1-score |
|---|---|---|---|
| 0.767 | 0.175 | 0.685 | 0.279 |

The model catches about 69% of applicants who had payment difficulties.
The trade-off is low precision: only about 1 in 6 flagged applicants had
difficulties. A flag therefore means "review manually", not "reject".

## What drives predictions
Importance is measured with SHAP values on a sample of 5,000 test applicants.

The three strongest factors are `EXT_SOURCE_3`, `EXT_SOURCE_2` and
`EXT_SOURCE_1` (scores from external sources), followed by credit term
and goods price.

## Fairness check

| Gender | Applicants | Flagged | Good applicants flagged |
|---|---|---|---|
| Female | 30,429 | 27.9% | 25.3% |
| Male | 15,698 | 38.8% | 34.7% |

Men without payment difficulties are flagged noticeably more often than
women, even though gender is not a model input. Other features may act as
proxies. This would need investigation before any real use.

## Demo

### Low-risk applicant (5.2%)
![Low-risk applicant](images/low_risk.png)

### Flagged applicant (13.9%)
![Flagged applicant](images/flagged.png)

For the flagged applicant, `EXT_SOURCE_1`, goods price, credit term and
employment length push risk up, while age pulls it down.

## Run

```
pip install -r requirements.txt
python src/explore.py
python src/train.py
python src/explain.py
streamlit run app.py
```

## Limitations

- Fairness is checked only by gender, not by age or other groups
- Uses only the main application table
- Relies heavily on external scores whose calculation is not explained
- Error costs are assumed
- Age is used as a feature, which real lending rules may restrict
- The demo changes income and loan amount while other values stay fixed
- Educational project, not for real lending decisions

## Author

Samarth Varshney