"""Why this prediction? Explanations read from the trained models alone, no dataset needed.

* **Linear models** (the region model is a logistic regression): for every class the model adds
  up one coefficient per ingredient you give it, plus an intercept, and picks the class with the
  biggest total. An ingredient's coefficient for the predicted class is therefore exactly how
  much it pushes towards that class (positive) or away from it (negative).
* **Tree ensembles** (the veg model is a random forest): `feature_importances_` says how much the
  forest relies on each feature overall, but not in which direction. So we also ask the model
  how the predicted probability changes when that one ingredient is left out.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

FLAG_FEATURE = "has_non_veg_ingredient"


@dataclass
class Explanation:
    """`table` has one row per ingredient the model knows: `push` towards the target class
    (a coefficient, or a change in probability) and, for forests, `importance` (share of 1)."""

    kind: str  # "coefficients" or "importances"
    target: str
    table: pd.DataFrame
    flag_importance: float | None = None  # importance of the non-veg flag, if the model has it


def feature_names(model) -> list[str]:
    """Feature names after the pipeline's preprocessing, without the "step__" prefixes."""
    return [str(name).split("__", 1)[-1] for name in model[:-1].get_feature_names_out()]


def _known(ingredients, names) -> list[str]:
    known = set(names) - {FLAG_FEATURE}
    return [name for name in dict.fromkeys(ingredients) if name in known]


def explain(model, ingredients: list[str], target: str) -> Explanation:
    """Which of `ingredients` push `model` towards (or away from) `target`, strongest first."""
    classifier = model[-1]
    names = feature_names(model)
    position = {name: i for i, name in enumerate(names)}
    classes = [str(c) for c in classifier.classes_]
    known = _known(ingredients, names)

    if hasattr(classifier, "coef_"):
        coef = np.asarray(classifier.coef_)
        if coef.shape[0] == 1:  # binary: the single row scores classes_[1]
            weights = coef[0] if target == classes[1] else -coef[0]
        else:
            weights = coef[classes.index(target)]
        table = pd.DataFrame(
            {"ingredient": known, "push": [float(weights[position[n]]) for n in known]}
        )
        table = table.sort_values("push", ascending=False, ignore_index=True)
        return Explanation("coefficients", target, table)

    importances = classifier.feature_importances_
    k = classes.index(target)
    full = model.predict_proba([list(ingredients)])[0][k]
    pushes = [
        float(full - model.predict_proba([[n for n in ingredients if n != name]])[0][k])
        for name in known
    ]
    table = pd.DataFrame(
        {
            "ingredient": known,
            "push": pushes,
            "importance": [float(importances[position[n]]) for n in known],
        }
    )
    if not table.empty:
        order = np.lexsort((-table["importance"].to_numpy(), -table["push"].abs().to_numpy()))
        table = table.iloc[order].reset_index(drop=True)
    flag = float(importances[position[FLAG_FEATURE]]) if FLAG_FEATURE in position else None
    return Explanation("importances", target, table, flag)


def top_weights(model, target: str, n: int = 5) -> pd.DataFrame:
    """The model's strongest ingredients for `target` overall (not just for one dish): largest
    coefficients for a linear model, largest importances for a forest."""
    classifier = model[-1]
    names = feature_names(model)
    if hasattr(classifier, "coef_"):
        classes = [str(c) for c in classifier.classes_]
        coef = np.asarray(classifier.coef_)
        if coef.shape[0] == 1:
            weights = coef[0] if target == classes[1] else -coef[0]
        else:
            weights = coef[classes.index(target)]
    else:
        weights = classifier.feature_importances_
    order = np.argsort(weights)[::-1][:n]
    return pd.DataFrame({"feature": [names[i] for i in order],
                         "weight": [float(weights[i]) for i in order]})
