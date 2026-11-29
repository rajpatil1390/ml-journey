"""Train the price model and the color classifier, then save both to models/.

Run from the module folder:

    cd 02-regression
    python -m src.train

Each model is saved as a joblib "bundle": the fitted pipeline plus what app.py needs to
build its inputs (feature names, dropdown options) and to show the test-set scores.
"""

import joblib
import sklearn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

from .data import (
    COLOR_FEATURES,
    ITEM_SIZES,
    MODELS_DIR,
    clean_color_data,
    clean_price_data,
    load_raw,
)
from .models import (
    PRICE_FEATURE_SETS,
    build_color_model,
    build_price_model,
    category_lists,
    color_target,
    compare_price_models,
    split_color_data,
)

PRICE_MODEL_PATH = MODELS_DIR / "price_model.joblib"
COLOR_MODEL_PATH = MODELS_DIR / "color_model.joblib"


def train_price_model(raw) -> dict:
    """Pick the price model with the lowest CV RMSE, then refit it on every cleaned row."""
    pumpkins = clean_price_data(raw)
    results, _ = compare_price_models(pumpkins)
    best = results.sort_values("CV RMSE").iloc[0]
    numeric, categorical = PRICE_FEATURE_SETS[best["Features"]]
    categories = category_lists(pumpkins, categorical)
    model = build_price_model(numeric, categorical, int(best["Degree"]), categories)
    model.fit(pumpkins[[*numeric, *categorical]], pumpkins["Price"])
    return {
        "model": model,
        "name": best["Model"],
        "numeric": numeric,
        "categorical": categorical,
        "options": dict(zip(categorical, categories, strict=True)),
        # The model only saw these days of the year, so the app keeps its date picker inside them.
        "season": (int(pumpkins["DayOfYear"].min()), int(pumpkins["DayOfYear"].max())),
        # Category combinations that appear in the data; the app flags any other combination.
        "seen_combinations": sorted(set(pumpkins[categorical].itertuples(index=False, name=None))),
        # The most frequent combination, used as the app's starting inputs.
        "default_choices": pumpkins[categorical].value_counts().idxmax(),
        "test_metrics": {key: float(best[key]) for key in ("MAE", "RMSE", "R2", "CV RMSE")},
        "rows": len(pumpkins),
        "sklearn_version": sklearn.__version__,
    }


def train_color_model(raw) -> dict:
    """Score the classifier on a held-out split, then refit it on every cleaned row."""
    pumpkins = clean_color_data(raw)
    X_train, X_test, y_train, y_test = split_color_data(pumpkins)
    model = build_color_model(pumpkins).fit(X_train, y_train)
    predicted = model.predict(X_test)
    test_metrics = {
        "accuracy": accuracy_score(y_test, predicted),
        "precision_white": precision_score(y_test, predicted),
        "recall_white": recall_score(y_test, predicted),
        "f1_white": f1_score(y_test, predicted),
        "roc_auc": roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]),
    }
    final = build_color_model(pumpkins).fit(pumpkins[COLOR_FEATURES], color_target(pumpkins))
    options = {
        column: sorted(pumpkins[column].unique()) for column in COLOR_FEATURES if column != "Item Size"
    }
    options["Item Size"] = [size for size in ITEM_SIZES if size in set(pumpkins["Item Size"])]
    return {
        "model": final,
        "features": COLOR_FEATURES,
        "options": options,
        "test_metrics": {key: float(value) for key, value in test_metrics.items()},
        "rows": len(pumpkins),
        "sklearn_version": sklearn.__version__,
    }


def main() -> None:
    raw = load_raw()
    MODELS_DIR.mkdir(exist_ok=True)

    price = train_price_model(raw)
    joblib.dump(price, PRICE_MODEL_PATH)
    scores = ", ".join(f"{key} {value:.3f}" for key, value in price["test_metrics"].items())
    print(f"Price model: {price['name']} -> {PRICE_MODEL_PATH.name} ({scores})")

    color = train_color_model(raw)
    joblib.dump(color, COLOR_MODEL_PATH)
    scores = ", ".join(f"{key} {value:.3f}" for key, value in color["test_metrics"].items())
    print(f"Color model: logistic regression -> {COLOR_MODEL_PATH.name} ({scores})")


if __name__ == "__main__":
    main()
