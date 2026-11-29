"""Model builders, metrics and comparisons shared by the notebooks, train.py and app.py.

Every model is a scikit-learn Pipeline made only of scikit-learn parts, so a saved model
loads with scikit-learn alone and always applies the same encoding at predict time.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, PolynomialFeatures

from .data import COLOR_FEATURES, ITEM_SIZES

RANDOM_STATE = 0
TEST_SIZE = 0.2
CV_FOLDS = 5

# Feature sets compared in notebook 02: (numeric columns, one-hot encoded columns).
# The first two follow the lesson; the rest add Variety, City and Package step by step.
PRICE_FEATURE_SETS: dict[str, tuple[list[str], list[str]]] = {
    "DayOfYear": (["DayOfYear"], []),
    "Variety": ([], ["Variety"]),
    "DayOfYear + Variety": (["DayOfYear"], ["Variety"]),
    "DayOfYear + Variety + City": (["DayOfYear"], ["Variety", "City"]),
    "DayOfYear + Variety + City + Package": (["DayOfYear"], ["Variety", "City", "Package"]),
}


def category_lists(df: pd.DataFrame, columns: list[str]) -> list[list[str]]:
    """Sorted distinct values of each column, used to fix the one-hot columns up front.

    Fixing the categories from the whole cleaned dataset means a rare city that lands only
    in a validation fold still gets its own (all-zero in training) column, instead of a warning.
    """
    return [sorted(df[column].unique()) for column in columns]


def build_price_model(
    numeric: list[str],
    categorical: list[str],
    degree: int = 1,
    categories: list[list[str]] | None = None,
) -> Pipeline:
    """Linear (degree 1) or polynomial regression on numeric + one-hot encoded columns."""
    transformers = []
    if numeric:
        transformers.append(("num", "passthrough", list(numeric)))
    if categorical:
        encoder = OneHotEncoder(
            categories=categories or "auto", handle_unknown="ignore", sparse_output=False
        )
        transformers.append(("onehot", encoder, list(categorical)))
    steps = [("encode", ColumnTransformer(transformers))]
    if degree > 1:
        steps.append(("poly", PolynomialFeatures(degree=degree, include_bias=False)))
    steps.append(("regress", LinearRegression()))
    return Pipeline(steps)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE and R2: average miss, miss that punishes big errors, share of variance explained."""
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": root_mean_squared_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred),
    }


def split_price_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The single train/test split every price model is scored on."""
    return train_test_split(df, test_size=TEST_SIZE, random_state=RANDOM_STATE)


def compare_price_models(
    df: pd.DataFrame,
    feature_sets: dict[str, tuple[list[str], list[str]]] = PRICE_FEATURE_SETS,
    degrees: tuple[int, ...] = (1, 2),
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Fit every feature set at every degree; score on the test split and with 5-fold CV.

    CV RMSE is computed on the training split only, so it can be used to choose a model
    without looking at the test rows.
    """
    train, test = split_price_data(df)
    folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    rows, fitted = [], {}
    for name, (numeric, categorical) in feature_sets.items():
        columns = [*numeric, *categorical]
        categories = category_lists(df, categorical) if categorical else None
        for degree in degrees:
            model = build_price_model(numeric, categorical, degree, categories)
            cv_scores = cross_val_score(
                model,
                train[columns],
                train["Price"],
                cv=folds,
                scoring="neg_root_mean_squared_error",
            )
            model.fit(train[columns], train["Price"])
            label = f"{name} ({'linear' if degree == 1 else f'polynomial, degree {degree}'})"
            test_scores = regression_metrics(test["Price"], model.predict(test[columns]))
            rows.append(
                {
                    "Model": label,
                    "Features": name,
                    "Degree": degree,
                    **test_scores,
                    "CV RMSE": -cv_scores.mean(),
                }
            )
            fitted[label] = model
    return pd.DataFrame(rows), fitted


def color_target(df: pd.DataFrame) -> pd.Series:
    """1 for a white ("ghost") pumpkin, 0 for an orange one."""
    return (df["Color"] == "WHITE").astype(int)


def split_color_data(df: pd.DataFrame):
    """Stratified split, so the rare white class has the same share in train and test."""
    return train_test_split(
        df[COLOR_FEATURES],
        color_target(df),
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=color_target(df),
    )


def build_color_model(df: pd.DataFrame, class_weight: str | None = None) -> Pipeline:
    """Logistic regression: Item Size as an ordered number, the other columns one-hot encoded."""
    nominal = [column for column in COLOR_FEATURES if column != "Item Size"]
    encode = ColumnTransformer(
        [
            (
                "size",
                OrdinalEncoder(
                    categories=[ITEM_SIZES], handle_unknown="use_encoded_value", unknown_value=-1
                ),
                ["Item Size"],
            ),
            (
                "onehot",
                OneHotEncoder(
                    categories=category_lists(df, nominal),
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                nominal,
            ),
        ]
    )
    classifier = LogisticRegression(max_iter=1000, class_weight=class_weight)
    return Pipeline([("encode", encode), ("classify", classifier)])
