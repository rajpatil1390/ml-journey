"""The approval model, its explanation for one applicant, and simple counterfactuals.

Only scikit-learn objects go into the saved pipeline, so ``joblib.load`` needs nothing from here.
"""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data import CATEGORICAL, NUMERIC, SENSITIVE

MONEY = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount"]


def household_income(X: pd.DataFrame) -> pd.DataFrame:
    """One household income instead of two columns, so it no longer shows who has a co-applicant."""
    out = X.copy()
    out["ApplicantIncome"] = X["ApplicantIncome"] + X["CoapplicantIncome"]
    return out.drop(columns="CoapplicantIncome")


def feature_columns(sensitive: bool) -> list[str]:
    return [*CATEGORICAL, *NUMERIC, *(SENSITIVE if sensitive else [])]


def make_preprocessor(columns: list[str]) -> ColumnTransformer:
    """Log + median + scale for money, median + scale for the term, one-hot for categories.
    A value outside the listed categories (an unknown gender) becomes all zeros."""
    groups = {**CATEGORICAL, **SENSITIVE}
    money = [c for c in MONEY if c in columns]
    other = [c for c in columns if c in NUMERIC and c not in MONEY]
    categorical = [c for c in columns if c in groups]
    return ColumnTransformer([
        ("money", make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"),
                                SimpleImputer(strategy="median"), StandardScaler()), money),
        ("term", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), other),
        ("category", OneHotEncoder(categories=[groups[c] for c in categorical],
                                   handle_unknown="ignore", sparse_output=False), categorical),
    ], verbose_feature_names_out=False)


def make_logistic() -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=2000)


def make_forest() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=10, random_state=0)


def make_model(columns: list[str], classifier=None) -> Pipeline:
    return Pipeline([("prepare", make_preprocessor(columns)),
                     ("classify", make_logistic() if classifier is None else classifier)])


# ------------------------------------------------------------------ one applicant


def source_column(feature: str) -> str:
    """'Credit_History_Bad' -> 'Credit_History'; numeric names stay as they are."""
    if feature in NUMERIC:
        return feature
    return next(c for c in (*CATEGORICAL, *SENSITIVE) if feature.startswith(f"{c}_"))


def coefficients(model: Pipeline) -> dict[str, float]:
    names = model.named_steps["prepare"].get_feature_names_out()
    return dict(zip(names, model.named_steps["classify"].coef_[0].tolist(), strict=True))


def feature_means(model: Pipeline, X: pd.DataFrame) -> dict[str, float]:
    """The average applicant after preprocessing: the reference point for ``contributions``."""
    prepare = model.named_steps["prepare"]
    return dict(zip(prepare.get_feature_names_out(), prepare.transform(X).mean(axis=0).tolist(),
                    strict=True))


def approval_probability(model: Pipeline, applicant: dict) -> float:
    row = pd.DataFrame([applicant])[list(model.feature_names_in_)]
    return float(model.predict_proba(row)[0, 1])


def contributions(model: Pipeline, means: dict[str, float], applicant: dict) -> pd.Series:
    """How far each field moves this applicant's log-odds from the average applicant's.

    A logistic regression adds up coefficient x value, so coefficient x (value - average) is the
    exact share of each field: positive pushes towards approval, negative towards rejection.
    """
    prepare = model.named_steps["prepare"]
    names = prepare.get_feature_names_out()
    row = pd.DataFrame([applicant])[list(model.feature_names_in_)]
    push = model.named_steps["classify"].coef_[0] * (
        prepare.transform(row)[0] - np.array([means[name] for name in names]))
    total = pd.Series(push, index=names).groupby(source_column).sum()
    return total.sort_values(key=abs, ascending=False)


def _candidates(applicant: dict) -> dict[str, list]:
    """Changes to try, smallest first. Only things a person can act on: never gender, marriage,
    area, dependents or education. Incomes may at most double; the loan may at most halve."""
    income, partner, loan = (float(applicant[c]) for c in MONEY)
    return {
        "LoanAmount": [loan - step for step in range(5, int(loan / 2) + 1, 5)],
        "ApplicantIncome": [income + step for step in range(250, int(income) + 1, 250)],
        "CoapplicantIncome": [partner + step
                              for step in range(250, int(max(partner, income)) + 1, 250)],
        "Loan_Amount_Term": sorted((t for t in (120, 180, 240, 300, 360, 480)
                                    if t != applicant["Loan_Amount_Term"]),
                                   key=lambda t: abs(t - applicant["Loan_Amount_Term"])),
        "Credit_History": [] if applicant["Credit_History"] == "Good" else ["Good"],
    }


def counterfactuals(model: Pipeline, applicant: dict, threshold: float) -> list[dict]:
    """For a rejected applicant: the smallest change of each single field that reaches the
    cut-off. If no single change does, move two of the three money fields together."""
    if approval_probability(model, applicant) >= threshold:
        return []
    options = _candidates(applicant)
    found = []
    for field, values in options.items():
        for value in values:
            p = approval_probability(model, {**applicant, field: value})
            if p >= threshold:
                found.append({"changes": {field: value}, "probability": p})
                break
    if found:
        return found
    income, partner, loan = (float(applicant[c]) for c in MONEY)
    for share in (0.1, 0.2, 0.3, 0.4, 0.5):
        moved = {"LoanAmount": round(loan * (1 - share)),
                 "CoapplicantIncome": round(partner + 2 * share * max(partner, income)),
                 "ApplicantIncome": round(income * (1 + 2 * share))}
        for pair in combinations(moved, 2):
            changes = {field: moved[field] for field in pair}
            p = approval_probability(model, {**applicant, **changes})
            if p >= threshold:
                found.append({"changes": changes, "probability": p})
        if found:
            break
    return found
