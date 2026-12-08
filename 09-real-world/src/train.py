"""Train the models, run the fairness audit and save only aggregates to models/.

    python 09-real-world/src/train.py

Notebook 01 calls ``run()`` and ``save()`` too, so the notebook, the README and the app share one
set of numbers. Takes about three minutes, nearly all of it ExponentiatedGradient.
"""

import json
import sys
import warnings
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

import fairlearn  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import sklearn  # noqa: E402
from sklearn.metrics import balanced_accuracy_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402

from src.data import SENSITIVE, load_clean  # noqa: E402
from src.fairness import (  # noqa: E402
    THRESHOLDS,
    approval_gap_interval,
    audit,
    audit_all,
    threshold_grid,
)
from src.mitigation import (  # noqa: E402
    FOLDS,
    METHODS,
    POLICIES,
    REPEATS,
    mitigated_decisions,
    out_of_fold_scores,
)
from src.model import (  # noqa: E402
    coefficients,
    feature_columns,
    feature_means,
    household_income,
    make_forest,
    make_model,
)

MODELS_DIR = MODULE_DIR / "models"
MODEL_FILES = {"with_sensitive": "model_with_sensitive.joblib",
               "without_sensitive": "model_without_sensitive.joblib"}


def score_row(name: str, y: pd.Series, scores: np.ndarray, threshold: float = 0.5) -> dict:
    """Accuracy, balanced accuracy and ROC AUC, averaged over the repeats."""
    columns = scores.T
    return {
        "model": name,
        "accuracy": round(float(np.mean([(s >= threshold) == y for s in columns])), 3),
        "balanced_accuracy": round(float(np.mean(
            [balanced_accuracy_score(y, s >= threshold) for s in columns])), 3),
        "roc_auc": round(float(np.mean([roc_auc_score(y, s) for s in columns])), 3),
    }


def baseline_scores(X: pd.DataFrame, y: pd.Series) -> dict[str, np.ndarray]:
    """Out-of-fold scores of every unmitigated model, plus two rules without any learning."""
    with_s, without = X[feature_columns(True)], X[feature_columns(False)]
    return {
        "always_approve": np.ones((len(y), 1)),
        "credit_rule": (X["Credit_History"] != "Bad").to_numpy(float).reshape(-1, 1),
        "with_sensitive": out_of_fold_scores(with_s, y),
        "without_sensitive": out_of_fold_scores(without, y),
        "household_income": out_of_fold_scores(household_income(without), y),
        "forest_with_sensitive": out_of_fold_scores(with_s, y, make_forest()),
        "forest_without_sensitive": out_of_fold_scores(without, y, make_forest()),
    }


def proxy_strength(X: pd.DataFrame) -> dict[str, float]:
    """ROC AUC when a model guesses each sensitive attribute from the other columns only.
    0.5 is a coin toss; anything above it means the other columns give the group away."""
    columns = feature_columns(False)
    result = {}
    for attribute, groups in SENSITIVE.items():
        known = X[attribute].isin(groups)
        target = X.loc[known, attribute].astype(object)
        p = cross_val_predict(make_model(columns), X.loc[known, columns], target, cv=5,
                              method="predict_proba")
        score = (roc_auc_score(target, p, multi_class="ovr") if len(groups) > 2
                 else roc_auc_score(target == sorted(groups)[1], p[:, 1]))
        result[attribute] = round(float(score), 3)
    return result


def run() -> dict:
    """Everything that gets saved, as plain dictionaries (plus the two fitted models)."""
    X, y = load_clean()
    scores = baseline_scores(X, y)
    with_s = X[feature_columns(True)]

    audits, intervals, side_effects = {}, {}, {}
    for key, policy in POLICIES.items():
        plain = {name: (scores[name] >= policy["threshold"]).astype(int)
                 for name in ("with_sensitive", "without_sensitive", "household_income")}
        audits[key] = {a: {name: audit(y, d, X[a], a) for name, d in plain.items()}
                       for a in SENSITIVE}
        intervals[key] = {a: {name: approval_gap_interval(d, X[a], a)
                              for name, d in plain.items()} for a in SENSITIVE}
        side_effects[key] = {}
        for attribute in SENSITIVE:
            for method in METHODS:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")  # library deprecation notes, once per fit
                    decisions = mitigated_decisions(with_s, y, attribute, method, policy)
                everything = audit_all(y, decisions, X)
                audits[key][attribute][method] = everything[attribute]
                side_effects[key].setdefault(attribute, {})[method] = {
                    other: result["dp_difference"] for other, result in everything.items()}

    models = {"with_sensitive": make_model(feature_columns(True)).fit(with_s, y),
              "without_sensitive": make_model(feature_columns(False)).fit(
                  X[feature_columns(False)], y)}
    fairness = {
        "evaluation": f"out-of-fold, {REPEATS} x {FOLDS}-fold stratified cross-validation",
        "policies": POLICIES, "methods": METHODS,
        "history": {a: audit(y, y.to_numpy(), X[a], a) for a in SENSITIVE},
        "history_intervals": {a: approval_gap_interval(y.to_numpy(), X[a], a) for a in SENSITIVE},
        "audits": audits, "approval_gap_intervals": intervals, "side_effects": side_effects,
        "proxy_auc": proxy_strength(X),
    }
    card = {
        "rows": len(y), "approval_rate": round(float(y.mean()), 3),
        "versions": {"scikit-learn": sklearn.__version__, "fairlearn": fairlearn.__version__},
        "cross_validation": [score_row(name, y, s) for name, s in scores.items()],
        "coefficients": {k: {n: round(c, 4) for n, c in coefficients(m).items()}
                         for k, m in models.items()},
        "feature_means": {k: {n: round(v, 4) for n, v in feature_means(
            m, X[list(m.feature_names_in_)]).items()} for k, m in models.items()},
    }
    grid = {"thresholds": THRESHOLDS,
            "models": {k: threshold_grid(y, scores[k], X) for k in MODEL_FILES}}
    return {"models": models, "fairness": fairness, "card": card, "grid": grid}


def save(result: dict, folder: Path = MODELS_DIR) -> None:
    folder.mkdir(exist_ok=True)
    for key, filename in MODEL_FILES.items():
        joblib.dump(result["models"][key], folder / filename)
    for name, content, indent in (("fairness_metrics", result["fairness"], 1),
                                  ("model_card", result["card"], 1),
                                  ("threshold_grid", result["grid"], None)):
        text = json.dumps(content, indent=indent, ensure_ascii=False)
        (folder / f"{name}.json").write_text(text + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    save(run())
    print("saved:", *sorted(p.name for p in MODELS_DIR.iterdir()))
