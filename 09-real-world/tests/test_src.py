"""Tests for src/ and the saved files in models/. They need no CSV and no network: the few
applicants used here are made up. Run from the repo root:

    python 09-real-world/tests/test_src.py
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from src.data import SENSITIVE, approval_by, clean  # noqa: E402
from src.fairness import audit  # noqa: E402
from src.model import approval_probability, contributions, counterfactuals  # noqa: E402

MODELS = MODULE_DIR / "models"
APPLICANT = {"Credit_History": "Good", "Dependents": "1", "Education": "Not Graduate",
             "Self_Employed": "No", "ApplicantIncome": 3000, "CoapplicantIncome": 0,
             "LoanAmount": 150, "Loan_Amount_Term": 360}


def read(name: str) -> dict:
    return json.loads((MODELS / f"{name}.json").read_text(encoding="utf-8"))


def made_up_raw() -> pd.DataFrame:
    return pd.DataFrame({
        "Loan_ID": ["X1", "X2", "X3"], "Gender": ["Male", None, "Female"],
        "Married": ["Yes", "No", None], "Dependents": ["0", None, "3+"],
        "Education": ["Graduate"] * 3, "Self_Employed": [None, "Yes", "No"],
        "ApplicantIncome": [1000, 2000, 3000], "CoapplicantIncome": [0.0, 10.0, 0.0],
        "LoanAmount": [100.0, None, 50.0], "Loan_Amount_Term": [360.0, 360.0, None],
        "Credit_History": [1.0, None, 0.0], "Property_Area": ["Urban", "Rural", "Semiurban"],
        "Loan_Status": ["Y", "N", "Y"]})


def test_clean_keeps_unknown_credit_and_never_guesses_gender():
    X, y = clean(made_up_raw())
    assert list(X["Credit_History"]) == ["Good", "Unknown", "Bad"]
    assert X["Gender"][1] == "Unknown" and X["Married"][2] == "Unknown"
    assert X["Dependents"][1] == "0" and X["Self_Employed"][0] == "No"
    assert "Loan_ID" not in X and list(y) == [1, 0, 1]


def test_small_groups_are_hidden():
    groups = pd.Series(["big"] * 12 + ["small"] * 3)
    assert list(approval_by(groups, pd.Series([1] * 15)).index) == ["big"]


def test_audit_matches_a_hand_calculation():
    y = pd.Series([1, 1, 0, 0, 1, 1, 0, 0, 1])
    groups = pd.Series(["Female"] * 4 + ["Male"] * 4 + ["Unknown"])
    decisions = np.array([1, 0, 0, 0, 1, 1, 1, 0, 1])
    result = audit(y, decisions, groups, "Gender")
    assert result["groups"]["Female"] == {
        "n": 4, "selection_rate": 0.25, "tpr": 0.5, "fpr": 0.0, "accuracy": 0.75}
    assert result["groups"]["Male"]["selection_rate"] == 0.75
    assert result["dp_difference"] == 0.5 and result["eo_difference"] == 0.5


def test_contributions_add_up_to_the_models_log_odds():
    model = joblib.load(MODELS / "model_without_sensitive.joblib")
    card = read("model_card")
    means = card["feature_means"]["without_sensitive"]
    coefficients = card["coefficients"]["without_sensitive"]
    average = model.named_steps["classify"].intercept_[0] + sum(
        coefficients[name] * means[name] for name in means)
    p = approval_probability(model, APPLICANT)
    total = average + contributions(model, means, APPLICANT).sum()
    assert abs(total - np.log(p / (1 - p))) < 0.01


def test_counterfactuals_reach_the_cutoff_and_stay_actionable():
    model = joblib.load(MODELS / "model_without_sensitive.joblib")
    rejected = {**APPLICANT, "Credit_History": "Bad"}
    options = counterfactuals(model, rejected, 0.5)
    assert {"Credit_History": "Good"} in [option["changes"] for option in options]
    for option in options:
        assert not set(option["changes"]) & {*SENSITIVE, "Dependents", "Education"}
        assert approval_probability(model, {**rejected, **option["changes"]}) >= 0.5
    assert counterfactuals(model, APPLICANT, 0.1) == []


def test_grid_agrees_with_the_audit():
    grid, fairness = read("threshold_grid"), read("fairness_metrics")
    for policy, settings in fairness["policies"].items():
        i = grid["thresholds"].index(settings["threshold"])
        for attribute in SENSITIVE:
            for model in grid["models"]:
                saved = fairness["audits"][policy][attribute][model]
                row = grid["models"][model]["attributes"][attribute]
                assert row["dp_difference"][i] == saved["dp_difference"]
                assert row["eo_difference"][i] == saved["eo_difference"]


def test_saved_files_hold_groups_not_people():
    for audits in read("fairness_metrics")["audits"].values():
        for attribute, results in audits.items():
            for result in results.values():
                assert list(result["groups"]) == SENSITIVE[attribute]
                assert min(group["n"] for group in result["groups"].values()) >= 100
    for path in MODELS.glob("*.json"):
        assert "LP00" not in path.read_text(encoding="utf-8")  # how the dataset's Loan_IDs start


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} src tests passed")
