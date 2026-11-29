"""Candidate models, cross-validation and saving/loading for the crop recommender.

Every candidate is a scikit-learn estimator (scalers live inside a Pipeline), so the saved
model applies the same preprocessing at predict time and loads with scikit-learn alone.
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODULE_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = MODULE_DIR / "models"
MODEL_PATH = MODELS_DIR / "crop_model.joblib"
ENCODER_PATH = MODELS_DIR / "label_encoder.joblib"
CARD_PATH = MODELS_DIR / "model_card.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5


def candidate_models(random_state: int = RANDOM_STATE) -> dict:
    """The three models compared in notebook 02.

    Logistic regression and KNN compare raw numbers (a weighted sum, a distance), so features on
    big scales such as rainfall (20-300) would drown out pH (3.5-10); StandardScaler puts every
    feature on the same scale first. A random forest only asks "is this value above a threshold?",
    so it needs no scaling.
    """
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=random_state),
        "KNN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
    }


def compare_models(X: pd.DataFrame, y, folds: int = CV_FOLDS) -> pd.DataFrame:
    """Stratified k-fold cross-validation of every candidate on the training data.

    Returns one row per model with mean and standard deviation of accuracy and macro F1.
    """
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, model in candidate_models().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "f1_macro"])
        rows.append(
            {
                "Model": name,
                "CV accuracy": scores["test_accuracy"].mean(),
                "CV accuracy std": scores["test_accuracy"].std(),
                "CV macro F1": scores["test_f1_macro"].mean(),
            }
        )
    return pd.DataFrame(rows).sort_values("CV accuracy", ascending=False, ignore_index=True)


def save_artifacts(model, encoder, card: dict) -> None:
    """Write the model, the label encoder and a small JSON model card to models/."""
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    joblib.dump(encoder, ENCODER_PATH)
    CARD_PATH.write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def load_artifacts(models_dir: Path = MODELS_DIR):
    """Return (model, encoder, card) as saved by save_artifacts."""
    model = joblib.load(models_dir / MODEL_PATH.name)
    encoder = joblib.load(models_dir / ENCODER_PATH.name)
    card = json.loads((models_dir / CARD_PATH.name).read_text(encoding="utf-8"))
    return model, encoder, card
