"""Load and clean the Loan Prediction dataset.

The CSV has no stated licence, so it stays in data/ on your own machine (git-ignored; the README
gives the download steps). Nothing in this file, or built on it, writes individual rows to disk.
"""

from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "train_u6lujuX_CVtuZ9i.csv"
TARGET = "Loan_Status"

# The three attributes we audit, with the groups we compare.
SENSITIVE = {
    "Gender": ["Female", "Male"],
    "Married": ["Not married", "Married"],
    "Property_Area": ["Rural", "Semiurban", "Urban"],
}
CATEGORICAL = {
    "Credit_History": ["Bad", "Good", "Unknown"],
    "Dependents": ["0", "1", "2", "3+"],
    "Education": ["Graduate", "Not Graduate"],
    "Self_Employed": ["No", "Yes"],
}
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"]
UNKNOWN = "Unknown"


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the Kaggle train file, with a helpful error if it is not there."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found. See 'Dataset' in 09-real-world/README.md.")
    raw = pd.read_csv(path)
    missing = {TARGET, *SENSITIVE, *CATEGORICAL, *NUMERIC} - set(raw.columns)
    if missing:
        raise ValueError(f"Columns missing from {Path(path).name}: {sorted(missing)}. "
                         "Download all 13 columns of the train file.")
    return raw


def clean(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Return the model inputs X and the label y (1 = the lender approved the loan).

    - Credit_History: a missing value becomes its own category, "Unknown". Filling it with "Good"
      would invent a clean record; filling it with "Bad" would punish people for an empty file.
    - Dependents, Self_Employed: filled with the most common answer ("0", "No").
    - Gender, Married: a missing value stays "Unknown". We never guess who somebody is; those rows
      train the model, but are left out of the audit of that attribute.
    - LoanAmount, Loan_Amount_Term: left missing here; the pipeline fills in the training median.
    - Loan_ID is dropped: it identifies a person and says nothing about the loan.
    """
    X = pd.DataFrame(index=raw.index)
    X["Credit_History"] = raw["Credit_History"].map({1.0: "Good", 0.0: "Bad"}).fillna(UNKNOWN)
    X["Dependents"] = raw["Dependents"].fillna("0")
    X["Education"] = raw["Education"]
    X["Self_Employed"] = raw["Self_Employed"].fillna("No")
    X[NUMERIC] = raw[NUMERIC].astype(float)
    X["Gender"] = raw["Gender"].fillna(UNKNOWN)
    X["Married"] = raw["Married"].map({"Yes": "Married", "No": "Not married"}).fillna(UNKNOWN)
    X["Property_Area"] = raw["Property_Area"]
    y = (raw[TARGET] == "Y").astype(int).rename("approved")
    return X, y


def load_clean(path: Path = DATA_PATH) -> tuple[pd.DataFrame, pd.Series]:
    return clean(load_raw(path))


def approval_by(values: pd.Series, y: pd.Series, min_size: int = 10) -> pd.DataFrame:
    """Applicants and approval rate per group. Groups under ``min_size`` people are hidden:
    "3 of 3 were approved" is nearly a statement about individuals."""
    table = y.groupby(values).agg(applicants="size", approval_rate="mean")
    return table[table["applicants"] >= min_size].round(3)
