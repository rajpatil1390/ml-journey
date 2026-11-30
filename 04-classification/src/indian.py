"""India track: Indian Food 101 loading, and the veg/non-veg and region models.

The dataset is not committed: its Kaggle licence, "Data files © Original Authors", does not
allow redistribution. Training (notebooks/02, src/train.py) reads a local copy in
data/indian_food.csv, downloaded by hand from Kaggle. The app never reads it: it ships only the
trained models and their card (scores, class names, ingredient vocabulary).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
)
from sklearn.naive_bayes import BernoulliNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline, make_union

from src.features import MultiHotEncoder
from src.ingredients import normalize_list

MODULE_DIR = Path(__file__).resolve().parents[1]
INDIAN_CSV = MODULE_DIR / "data" / "indian_food.csv"
MODELS_DIR = MODULE_DIR / "models"
VEG_MODEL_PATH = MODELS_DIR / "veg_model.joblib"
REGION_MODEL_PATH = MODELS_DIR / "region_model.joblib"
CARD_PATH = MODELS_DIR / "indian_card.json"

KAGGLE_DATASET = "nehaprabhavalkar/indian-food-101"
KAGGLE_PAGE = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"

REGIONS = ["North", "South", "East", "West", "North East", "Central"]
VEG, NON_VEG = "vegetarian", "non vegetarian"
RANDOM_STATE = 42

# Words that make an ingredient non-vegetarian in India (eggs included). Matched word by word, so
# "chicken broth", "fish sauce", "egg noodle" and "bombay duck" count too, but "eggplant" does not.
NON_VEG_WORDS = {
    "chicken", "mutton", "lamb", "goat", "beef", "veal", "pork", "bacon", "ham", "sausage",
    "meat", "keema", "liver", "turkey", "duck", "fish", "prawn", "shrimp", "crab", "lobster",
    "squid", "octopus", "clam", "mussel", "oyster", "scallop", "shellfish", "salmon", "tuna",
    "cod", "mackerel", "sardine", "anchovy", "eel", "catfish", "haddock", "herring", "pomfret",
    "rohu", "hilsa", "surmai", "bangda", "caviar", "roe", "katsuobushi", "egg",
}


def non_veg_ingredients(names) -> list[str]:
    """The ingredients in `names` that contain meat, fish or egg."""
    return [name for name in names if NON_VEG_WORDS & set(name.split())]


def load_indian_food(path: Path = INDIAN_CSV) -> pd.DataFrame:
    """Raw Indian Food 101 table from the local copy. Only training needs it, never the app."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Indian Food 101 can't be redistributed, so it is not in the repo: "
            f"download it from {KAGGLE_PAGE} and unzip indian_food.csv into {path.parent} "
            "(see the module README)."
        )
    return pd.read_csv(path)


def prepare(raw: pd.DataFrame) -> pd.DataFrame:
    """Missing values are written as -1 in this dataset; make them real NaN, and add
    `ingredient_list`, the canonical names used by every model."""
    df = raw.copy()
    df = df.replace({"-1": np.nan, -1: np.nan})
    for column in ["name", "diet", "flavor_profile", "course", "state", "region"]:
        df[column] = df[column].str.strip()
    df["ingredient_list"] = [normalize_list(text.split(",")) for text in df["ingredients"]]
    return df


def has_non_veg(names) -> bool:
    return bool(non_veg_ingredients(names))


class KeywordVegRule(ClassifierMixin, BaseEstimator):
    """Rule-of-thumb baseline: non-vegetarian if any ingredient is meat, fish or egg."""

    def fit(self, X, y):
        self.classes_ = np.array(sorted(set(y)))
        return self

    def predict(self, X):
        return np.array([NON_VEG if has_non_veg(names) else VEG for names in X])


class NonVegFlag(TransformerMixin, BaseEstimator):
    """One extra 0/1 feature: does the dish contain meat, fish or egg? This hands the model
    what we already know, instead of hoping it learns every meat word from 29 dishes."""

    def fit(self, X, y=None):
        return self

    def transform(self, X) -> np.ndarray:
        return np.array([[float(has_non_veg(names))] for names in X], dtype=np.float32)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        return np.asarray(["has_non_veg_ingredient"], dtype=object)


def with_flag():
    """Multi-hot ingredients plus the non-veg flag, side by side."""
    return make_union(MultiHotEncoder(), NonVegFlag())


def veg_candidates(random_state: int = RANDOM_STATE) -> dict:
    """Models compared for veg / non-veg. Every one takes a list of ingredient lists."""
    def forest():
        return RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=random_state
        )

    def logistic():
        return LogisticRegression(class_weight="balanced", max_iter=2000)

    return {
        "Majority class (baseline)": make_pipeline(
            MultiHotEncoder(), DummyClassifier(strategy="most_frequent")
        ),
        "Keyword rule (baseline)": KeywordVegRule(),
        "Bernoulli Naive Bayes": make_pipeline(MultiHotEncoder(), BernoulliNB()),
        "Logistic Regression": make_pipeline(MultiHotEncoder(), logistic()),
        "Random Forest": make_pipeline(MultiHotEncoder(), forest()),
        "Logistic Regression + non-veg flag": make_pipeline(with_flag(), logistic()),
        "Random Forest + non-veg flag": make_pipeline(with_flag(), forest()),
    }


def region_candidates(random_state: int = RANDOM_STATE) -> dict:
    """Models compared for the six regions."""
    return {
        "Majority class (baseline)": make_pipeline(
            MultiHotEncoder(), DummyClassifier(strategy="most_frequent")
        ),
        "Logistic Regression": make_pipeline(
            MultiHotEncoder(), LogisticRegression(class_weight="balanced", max_iter=2000)
        ),
        "Bernoulli Naive Bayes": make_pipeline(MultiHotEncoder(), BernoulliNB()),
        "KNN (k=5, cosine)": make_pipeline(
            MultiHotEncoder(), KNeighborsClassifier(n_neighbors=5, metric="cosine")
        ),
        "Random Forest": make_pipeline(
            MultiHotEncoder(),
            RandomForestClassifier(
                n_estimators=300, class_weight="balanced", random_state=random_state
            ),
        ),
    }


def n_splits_for(y) -> int:
    """5 folds, or fewer when the rarest class has fewer than 5 dishes (Central has 3), so every
    test fold still holds at least one dish of every class."""
    return int(min(5, pd.Series(y).value_counts().min()))


def cv_splitter(y, n_repeats: int = 10, random_state: int = RANDOM_STATE):
    """Stratified k-fold, repeated with different shuffles: on ~250 dishes one split is noisy,
    so we average many."""
    return RepeatedStratifiedKFold(
        n_splits=n_splits_for(y), n_repeats=n_repeats, random_state=random_state
    )


def cv_compare(models: dict, X: list, y, n_repeats: int = 10) -> pd.DataFrame:
    """Repeated stratified CV of every model: mean and spread of macro F1 and accuracy."""
    cv = cv_splitter(y, n_repeats=n_repeats)
    rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=["f1_macro", "accuracy"])
        rows.append(
            {
                "Model": name,
                "Macro F1": scores["test_f1_macro"].mean(),
                "Macro F1 std": scores["test_f1_macro"].std(),
                "Accuracy": scores["test_accuracy"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("Macro F1", ascending=False, ignore_index=True)


def best_model_name(table: pd.DataFrame) -> str:
    """Best macro F1 among the trainable models (baselines are only there to compare against)."""
    trainable = table[~table["Model"].str.contains("baseline")]
    return str(trainable.iloc[0]["Model"])


def out_of_fold_predictions(model, X: list, y, random_state: int = RANDOM_STATE) -> np.ndarray:
    """Each dish predicted by a model that never saw it (one round of the CV above)."""
    cv = StratifiedKFold(n_splits=n_splits_for(y), shuffle=True, random_state=random_state)
    return cross_val_predict(model, X, y, cv=cv)


def per_class_f1(y_true, y_pred, labels) -> pd.Series:
    return pd.Series(f1_score(y_true, y_pred, labels=labels, average=None), index=labels)


def veg_data(df: pd.DataFrame) -> tuple[list, np.ndarray]:
    return df["ingredient_list"].tolist(), df["diet"].to_numpy()


def region_data(df: pd.DataFrame) -> tuple[list, np.ndarray]:
    """Dishes with a known region only (14 have none)."""
    known = df.dropna(subset=["region"])
    return known["ingredient_list"].tolist(), known["region"].to_numpy()


def fit_and_save(df: pd.DataFrame, veg_table: pd.DataFrame, region_table: pd.DataFrame,
                 region_report: pd.Series) -> dict:
    """Refit the best veg and region models on all their dishes, save them and a model card."""
    import joblib
    import sklearn

    X_veg, y_veg = veg_data(df)
    X_region, y_region = region_data(df)
    veg_name, region_name = best_model_name(veg_table), best_model_name(region_table)
    veg_model = veg_candidates()[veg_name].fit(X_veg, y_veg)
    region_model = region_candidates()[region_name].fit(X_region, y_region)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(veg_model, VEG_MODEL_PATH)
    joblib.dump(region_model, REGION_MODEL_PATH)

    def records(table: pd.DataFrame) -> list[dict]:
        return table.round(4).to_dict(orient="records")

    card = {
        "dataset": KAGGLE_PAGE,
        "sklearn_version": sklearn.__version__,
        "dishes": int(len(df)),
        "vocabulary": sorted({name for names in df["ingredient_list"] for name in names}),
        "veg": {
            "model": veg_name,
            "classes": [str(c) for c in veg_model.classes_],
            "dishes": int(len(y_veg)),
            "counts": {k: int(v) for k, v in pd.Series(y_veg).value_counts().items()},
            "cv": f"stratified {n_splits_for(y_veg)}-fold x 10 repeats",
            "results": records(veg_table),
        },
        "region": {
            "model": region_name,
            "classes": [str(c) for c in region_model.classes_],
            "dishes": int(len(y_region)),
            "counts": {k: int(v) for k, v in pd.Series(y_region).value_counts().items()},
            "cv": f"stratified {n_splits_for(y_region)}-fold x 10 repeats",
            "results": records(region_table),
            "out_of_fold_f1_per_region": region_report.round(4).to_dict(),
        },
    }
    save_card(card)
    return card


def save_card(card: dict, path: Path = CARD_PATH) -> None:
    path.write_text(json.dumps(card, indent=2), encoding="utf-8")


def load_indian_card(path: Path = CARD_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))
