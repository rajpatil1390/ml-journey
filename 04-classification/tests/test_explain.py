"""Tests for "Why this prediction?" (src/explain.py): explanations read from the models only.

Run from the repo root:

    python 04-classification/tests/test_explain.py
"""

import sys
from pathlib import Path

import joblib

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402

from src.explain import FLAG_FEATURE, explain, top_weights  # noqa: E402
from src.features import MultiHotEncoder  # noqa: E402
from src.indian import NON_VEG, VEG, with_flag  # noqa: E402

# A made-up toy problem: coconut and curry leaf mean South, cream and garam masala mean North.
X = [["coconut", "curry leaf"], ["coconut", "rice"], ["curry leaf", "rice"],
     ["cream", "garam masala"], ["cream", "wheat"], ["garam masala", "wheat"]] * 3
y = ["South"] * 3 + ["North"] * 3
y = y * 3


def toy_region_model():
    return make_pipeline(MultiHotEncoder(), LogisticRegression()).fit(X, y)


def test_coefficients_push_towards_the_right_region():
    why = explain(toy_region_model(), ["coconut", "cream", "unknown spice"], "South")
    assert why.kind == "coefficients"
    assert why.table["ingredient"].tolist() == ["coconut", "cream"]  # unknown names are skipped
    assert why.table.loc[0, "push"] > 0 > why.table.loc[1, "push"]


def test_binary_coefficients_flip_sign_for_the_other_class():
    dishes = [["chicken", "rice"], ["fish", "rice"], ["dal", "rice"], ["paneer", "rice"]] * 3
    diets = [NON_VEG, NON_VEG, VEG, VEG] * 3
    model = make_pipeline(MultiHotEncoder(), LogisticRegression()).fit(dishes, diets)
    towards_non_veg = explain(model, ["chicken"], NON_VEG).table.loc[0, "push"]
    towards_veg = explain(model, ["chicken"], VEG).table.loc[0, "push"]
    assert towards_non_veg > 0 and towards_veg == -towards_non_veg


def test_forest_reports_importance_flag_and_leave_one_out_effect():
    dishes = [["chicken", "rice"], ["fish", "rice"], ["dal", "rice"], ["paneer", "rice"]] * 5
    diets = [NON_VEG, NON_VEG, VEG, VEG] * 5
    forest = RandomForestClassifier(n_estimators=50, random_state=0)
    model = make_pipeline(with_flag(), forest).fit(dishes, diets)
    why = explain(model, ["chicken", "rice"], NON_VEG)
    assert why.kind == "importances"
    assert why.flag_importance is not None and why.flag_importance > 0
    assert why.table.loc[0, "ingredient"] == "chicken" and why.table.loc[0, "push"] > 0.3
    assert set(why.table.columns) == {"ingredient", "push", "importance"}


def test_committed_models_explain_familiar_baskets():
    region = joblib.load(MODULE_DIR / "models" / "region_model.joblib")
    veg = joblib.load(MODULE_DIR / "models" / "veg_model.joblib")
    north = explain(region, ["paneer", "garam masala", "cream", "butter"], "North").table
    assert north.loc[0, "ingredient"] == "garam masala" and (north["push"] > 0).all()
    south = top_weights(region, "South", n=3)["feature"].tolist()
    assert {"curry leaf", "urad dal"} <= set(south)
    chicken = explain(veg, ["chicken", "yogurt", "garam masala"], NON_VEG)
    assert chicken.table.loc[0, "ingredient"] == "chicken" and chicken.table.loc[0, "push"] > 0.3
    assert top_weights(veg, NON_VEG, n=1)["feature"].tolist() == [FLAG_FEATURE]


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} explanation tests passed")
