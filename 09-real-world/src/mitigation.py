"""Out-of-fold predictions, with and without fairness mitigation.

614 rows are too few for one test split (it would hold about 22 women), so every number comes from
repeated 5-fold cross-validation: each person is scored by models that never saw them.

Two fairlearn mitigations:

- ThresholdOptimizer (post-processing): keeps the trained model and picks a cut-off per group,
  sometimes with a coin toss between two cut-offs.
- ExponentiatedGradient (in-processing): retrains the model many times with changing weights until
  the fairness rule holds, and keeps a weighted mix of those models.
"""

import numpy as np
import pandas as pd
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import (
    DemographicParity,
    EqualizedOdds,
    ErrorRate,
    ExponentiatedGradient,
)
from sklearn.model_selection import StratifiedKFold

from src.data import SENSITIVE
from src.model import make_logistic, make_model, make_preprocessor

FOLDS, REPEATS = 5, 5
# A cut-off t is the best choice when a wrong approval costs t / (1 - t) times a wrong rejection:
# 1x at 0.50 and 2.3x at 0.70. Balanced accuracy weighs the two errors almost the same way as
# 0.70, because 69% of past applicants were approved.
POLICIES = {
    "standard": {"label": "Standard (0.50)", "threshold": 0.5, "objective": "accuracy_score"},
    "strict": {"label": "Strict (0.70)", "threshold": 0.7, "objective": "balanced_accuracy_score"},
}
METHODS = {
    "threshold_dp": "ThresholdOptimizer, demographic parity",
    "threshold_eo": "ThresholdOptimizer, equalized odds",
    "expgrad_dp": "ExponentiatedGradient, demographic parity",
    "expgrad_eo": "ExponentiatedGradient, equalized odds",
}


def splits(y: pd.Series):
    """Yield (repeat, train rows, test rows)."""
    for repeat in range(REPEATS):
        folds = StratifiedKFold(FOLDS, shuffle=True, random_state=repeat)
        for train, test in folds.split(np.zeros(len(y)), y):
            yield repeat, train, test


def out_of_fold_scores(X: pd.DataFrame, y: pd.Series, classifier=None) -> np.ndarray:
    """Approval probability per person (rows) and repeat (columns)."""
    scores = np.zeros((len(y), REPEATS))
    for repeat, train, test in splits(y):
        model = make_model(list(X.columns), classifier).fit(X.iloc[train], y.iloc[train])
        scores[test, repeat] = model.predict_proba(X.iloc[test])[:, 1]
    return scores


def _make_mitigator(method: str, policy: dict):
    parity = method.endswith("_dp")
    if method.startswith("threshold"):
        return ThresholdOptimizer(
            estimator=make_logistic(), predict_method="predict_proba",
            constraints="demographic_parity" if parity else "equalized_odds",
            objective=policy["objective"])
    rule = DemographicParity if parity else EqualizedOdds
    cost = policy["threshold"]
    return ExponentiatedGradient(
        make_logistic(), rule(difference_bound=0.02), eps=0.02, max_iter=30,
        objective=ErrorRate(costs={"fp": cost, "fn": 1 - cost}))


def mitigated_decisions(X: pd.DataFrame, y: pd.Series, attribute: str, method: str,
                        policy: dict) -> np.ndarray:
    """Out-of-fold 0/1 decisions after mitigating one attribute.

    People whose group is unknown cannot help to set a group rule, so they are left out of the
    fit. ThresholdOptimizer needs a group to decide, so they get the rule of the largest group.
    """
    groups = X[attribute]
    known = groups.isin(SENSITIVE[attribute]).to_numpy()
    filled = groups.where(known, groups[known].mode()[0])
    decisions = np.zeros((len(y), REPEATS), dtype=int)
    for repeat, train, test in splits(y):
        train = train[known[train]]
        prepare = make_preprocessor(list(X.columns)).fit(X.iloc[train])
        mitigator = _make_mitigator(method, policy).fit(
            prepare.transform(X.iloc[train]), y.iloc[train],
            sensitive_features=groups.iloc[train])
        extra = ({"sensitive_features": filled.iloc[test]} if method.startswith("threshold")
                 else {})
        decisions[test, repeat] = mitigator.predict(prepare.transform(X.iloc[test]),
                                                    random_state=repeat, **extra)
    return decisions
