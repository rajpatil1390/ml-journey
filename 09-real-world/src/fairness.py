"""Group fairness metrics with fairlearn. Everything returned here is an aggregate over a group.

The words, for a loan model:

- selection rate: share of a group that the model approves
- TPR (true positive rate): of the people the lender approved, the share the model approves too
- FPR (false positive rate): of the people the lender rejected, the share the model approves
- demographic parity difference: largest minus smallest selection rate between groups
- equalized odds difference: the larger of the TPR gap and the FPR gap

0 means no gap.
"""

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    count,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score

from src.data import SENSITIVE

METRICS = {"selection_rate": selection_rate, "tpr": true_positive_rate,
           "fpr": false_positive_rate, "accuracy": accuracy_score}
THRESHOLDS = [round(0.30 + 0.01 * step, 2) for step in range(61)]  # 0.30 to 0.90
# The pair compared in the bootstrap: the group with the higher past approval rate comes first.
PAIRS = {"Gender": ("Male", "Female"), "Married": ("Married", "Not married"),
         "Property_Area": ("Semiurban", "Rural")}


def audit(y: pd.Series, decisions: np.ndarray, groups: pd.Series, attribute: str) -> dict:
    """Group metrics for one attribute.

    ``decisions`` has one row per person and one column per cross-validation repeat. The repeats
    are stacked, so every rate is an average over repeats. People whose group is unknown are
    left out.
    """
    decisions = np.asarray(decisions).reshape(len(y), -1)
    known = groups.isin(SENSITIVE[attribute]).to_numpy()
    repeats = decisions.shape[1]
    y_true = np.tile(y.to_numpy()[known], repeats)
    y_pred = decisions[known].ravel(order="F")
    group = np.tile(groups.to_numpy(dtype=object)[known], repeats)
    frame = MetricFrame(metrics={"n": count, **METRICS}, y_true=y_true, y_pred=y_pred,
                        sensitive_features=group)
    by_group = frame.by_group.loc[SENSITIVE[attribute]].astype(float)
    by_group["n"] /= repeats
    return {
        "groups": {name: {"n": int(row["n"]), **{m: round(row[m], 4) for m in METRICS}}
                   for name, row in by_group.iterrows()},
        "overall": {m: round(float(frame.overall[m]), 4) for m in METRICS},
        "dp_difference": round(float(demographic_parity_difference(
            y_true, y_pred, sensitive_features=group)), 4),
        "eo_difference": round(float(equalized_odds_difference(
            y_true, y_pred, sensitive_features=group)), 4),
    }


def audit_all(y: pd.Series, decisions: np.ndarray, X: pd.DataFrame) -> dict:
    return {attribute: audit(y, decisions, X[attribute], attribute) for attribute in SENSITIVE}


def threshold_grid(y: pd.Series, scores: np.ndarray, X: pd.DataFrame) -> dict:
    """The same audit at every cut-off, as compact lists for the app's slider."""
    accuracy, approval = [], []
    grid = {a: {"dp_difference": [], "eo_difference": [],
                "groups": {g: {m: [] for m in METRICS} for g in SENSITIVE[a]}} for a in SENSITIVE}
    for threshold in THRESHOLDS:
        decisions = (scores >= threshold).astype(int)
        accuracy.append(round(float((decisions == y.to_numpy()[:, None]).mean()), 4))
        approval.append(round(float(decisions.mean()), 4))
        for attribute, result in audit_all(y, decisions, X).items():
            for gap in ("dp_difference", "eo_difference"):
                grid[attribute][gap].append(result[gap])
            for group, row in result["groups"].items():
                for metric in METRICS:
                    grid[attribute]["groups"][group][metric].append(row[metric])
    return {"accuracy": accuracy, "approval_rate": approval, "attributes": grid}


def approval_gap_interval(decisions: np.ndarray, groups: pd.Series, attribute: str,
                          draws: int = 2000, seed: int = 0) -> dict:
    """Approval-rate gap of one pair of groups with a 95% bootstrap interval: redraw the people
    with replacement many times and see how much the gap moves by chance alone."""
    high, low = PAIRS[attribute]
    share = np.asarray(decisions).reshape(len(groups), -1).mean(axis=1)
    rng = np.random.default_rng(seed)
    a, b = (share[(groups == name).to_numpy()] for name in (high, low))
    gaps = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(draws)]
    lower, upper = np.percentile(gaps, [2.5, 97.5])
    return {"pair": f"{high} - {low}", "gap": round(float(a.mean() - b.mean()), 3),
            "low": round(float(lower), 3), "high": round(float(upper), 3)}


def group_table(result: dict) -> pd.DataFrame:
    """One ``audit`` result as a small table."""
    return pd.DataFrame(result["groups"]).T.astype({"n": int}).round(3)
