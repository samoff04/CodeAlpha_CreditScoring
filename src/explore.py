import pandas as pd

from data import DATA


def main():
    df = pd.read_csv(DATA)

    print("Shape:", df.shape)

    print("\nTarget share:")
    print(df["TARGET"].value_counts(normalize=True).round(3))

    print("\nMost missing:")
    print(df.isna().mean().sort_values(ascending=False).head(10).round(2))

    print("\nColumn types:")
    print(df.dtypes.astype(str).value_counts())

    print("\nAge in years:")
    print((-df["DAYS_BIRTH"] / 365).describe().round(1))

    print("\nYears employed:")
    print((-df["DAYS_EMPLOYED"] / 365).describe().round(1))


if __name__ == "__main__":
    main()