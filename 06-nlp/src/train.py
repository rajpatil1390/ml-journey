"""TF-IDF + linear classifiers: grouped cross-validation, the final fit, and saving to models/.

Every text is prepared with `src.text.prepare` first (cleaning + Hinglish normalisation).
Retrain without the notebook (needs the dataset, see the README), from inside 06-nlp/:

    python -m src.train
"""

import json
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from src.data import LABELS, MODELS_DIR, load_reviews
from src.text import prepare_many

VECTORIZER_FILE = "vectorizer.joblib"
MODEL_FILE = "model.joblib"
CARD_FILE = "radar_card.json"
SEED = 42
N_SPLITS = 5
MIN_DF = 5  # a word or word pair must appear in at least 5 reviews to enter the vocabulary
# Copies of a review this long are the same review seen twice (the site shows a review under
# every colour and size of a product), so cross-validation keeps them in one fold. Shorter texts
# ("nice product") are written independently by thousands of people and are split normally.
GROUP_MIN_WORDS = 5


def make_vectorizer() -> TfidfVectorizer:
    """TF-IDF over words and word pairs (bigrams) found in at least MIN_DF reviews.

    The text is already cleaned, so every space-separated token counts (`\\S+`), including short
    words such as "not" and "no", and Devanagari words. No stop-word list: "not", "very" and "but"
    change the sentiment. `sublinear_tf` uses 1 + log(count), so repeating a word helps less.
    """
    return TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), min_df=MIN_DF,
                           sublinear_tf=True, dtype=np.float32)


# One hyperparameter per model, each with three values to try (the "light tuning" in notebook 03).
CANDIDATES: dict[str, dict[str, object]] = {
    "Logistic Regression": {
        f"C={c}": LogisticRegression(C=c, class_weight="balanced", max_iter=3000)
        for c in (0.25, 0.5, 1.0)
    },
    "Multinomial NB": {
        f"alpha={a}": MultinomialNB(alpha=a, fit_prior=False) for a in (0.1, 0.3, 1.0)
    },
    "Linear SVC": {
        f"C={c}": LinearSVC(C=c, class_weight="balanced") for c in (0.02, 0.05, 0.1)
    },
}


def group_ids(texts, min_words: int = GROUP_MIN_WORDS) -> np.ndarray:
    """Group ids for cross-validation: copies of a text of `min_words`+ words share one group;
    every shorter text is a group of its own."""
    texts = pd.Series(list(texts))
    ids = pd.factorize(texts)[0].copy()
    short = (texts.str.split().str.len() < min_words).to_numpy()
    ids[short] = ids.max() + 1 + np.arange(short.sum())
    return ids


def group_folds(y, groups, n_splits: int = N_SPLITS, seed: int = SEED) -> list:
    """Stratified (same class mix in every fold) and grouped (no long review in two folds)."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))


def fold_scores(y_true, y_pred) -> dict[str, float]:
    per_class = f1_score(y_true, y_pred, labels=list(LABELS), average=None, zero_division=0)
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=list(LABELS), average="macro",
                             zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
        **{f"f1_{label}": score for label, score in zip(LABELS, per_class, strict=True)},
    }


def cross_validate_models(texts, y, folds, models: dict[str, object]):
    """Fit and score every model on every fold.

    The vectoriser is fitted on each training fold only (its vocabulary and IDF weights must not
    see the test reviews) and then shared by all models in that fold, which is much faster than
    refitting it per model. Returns per-fold scores and the out-of-fold predictions per model.
    """
    texts = np.asarray(texts, dtype=object)
    y = np.asarray(y)
    rows = []
    oof = {name: np.empty(len(y), dtype=object) for name in models}
    for fold, (train, test) in enumerate(folds):
        vectorizer = make_vectorizer()
        X_train = vectorizer.fit_transform(texts[train])
        X_test = vectorizer.transform(texts[test])
        for name, estimator in models.items():
            predicted = clone(estimator).fit(X_train, y[train]).predict(X_test)
            oof[name][test] = predicted
            rows.append({"model": name, "fold": fold, **fold_scores(y[test], predicted)})
    return pd.DataFrame(rows), oof


def score_fixed(predictions, y, folds, name: str) -> pd.DataFrame:
    """Per-fold scores for predictions that need no training (the word-list baselines)."""
    predictions, y = np.asarray(predictions, dtype=object), np.asarray(y)
    return pd.DataFrame([{"model": name, "fold": fold, **fold_scores(y[test], predictions[test])}
                         for fold, (_, test) in enumerate(folds)])


def summarise(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation per model over the folds, best macro F1 first."""
    columns = ["macro_f1", "accuracy", *(f"f1_{label}" for label in LABELS)]
    summary = scores.groupby("model")[columns].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.sort_values("macro_f1_mean", ascending=False)


def fit_final(texts, y, estimator):
    """Fit the vectoriser and the model on every review; return both, ready to save.

    A model without probabilities (Linear SVC) is wrapped in sigmoid calibration, so the app can
    show a confidence.
    """
    vectorizer = make_vectorizer()
    X = vectorizer.fit_transform(texts)
    model = clone(estimator)
    if not hasattr(model, "predict_proba"):
        model = CalibratedClassifierCV(model, method="sigmoid", cv=3)
    model.fit(X, np.asarray(y))
    # The words cut by min_df are kept only for inspection; they would make the file much
    # bigger, and they are exactly the rare phrases that could identify a single review.
    if hasattr(vectorizer, "stop_words_"):
        vectorizer.stop_words_ = None
    return vectorizer, model


def save_model(vectorizer, model, card: dict, models_dir: Path = MODELS_DIR) -> list[Path]:
    models_dir.mkdir(parents=True, exist_ok=True)
    paths = [models_dir / VECTORIZER_FILE, models_dir / MODEL_FILE, models_dir / CARD_FILE]
    joblib.dump(vectorizer, paths[0], compress=3)
    joblib.dump(model, paths[1], compress=3)
    paths[2].write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return paths


def build_card(name: str, params: str, vectorizer, labels, summary: pd.DataFrame,
               extra: dict | None = None) -> dict:
    """The model card saved next to the model: what was trained, on what, and how well."""
    counts = pd.Series(labels).value_counts()
    return {
        "model": name,
        "params": params,
        "sklearn_version": sklearn.__version__,
        "trained_on": date.today().isoformat(),
        "labels": list(LABELS),
        "label_rule": "1-2 stars negative, 3 neutral, 4-5 positive",
        "n_reviews": int(len(labels)),
        "class_counts": {label: int(counts.get(label, 0)) for label in LABELS},
        "vocabulary_size": len(vectorizer.vocabulary_),
        "min_df": MIN_DF,
        "cv": (f"StratifiedGroupKFold, {N_SPLITS} folds, seed {SEED}; copies of a review of "
               f"{GROUP_MIN_WORDS}+ words stay in one fold"),
        "cv_scores": {
            model: {key: round(float(value), 4) for key, value in row.items()}
            for model, row in summary.iterrows()
        },
        **(extra or {}),
    }


def tune(texts, y, folds):
    """Cross-validate every candidate setting in CANDIDATES.

    Returns the per-fold scores and out-of-fold predictions, keyed "<model> (<setting>)", and the
    best setting per model by mean macro F1: {model: (setting, "<model> (<setting>)", estimator)}.
    """
    flat = {f"{name} ({label})": est for name, grid in CANDIDATES.items()
            for label, est in grid.items()}
    scores, oof = cross_validate_models(texts, y, folds, flat)
    means = scores.groupby("model")["macro_f1"].mean()
    best = {}
    for name, grid in CANDIDATES.items():
        label = max(grid, key=lambda lab: means[f"{name} ({lab})"])
        best[name] = (label, f"{name} ({label})", grid[label])
    return scores, oof, best


def best_scores(scores: pd.DataFrame, best: dict) -> pd.DataFrame:
    """The per-fold scores of each model's best setting, renamed to the plain model name."""
    keys = {key: name for name, (_, key, _) in best.items()}
    picked = scores[scores["model"].isin(keys)].copy()
    picked["model"] = picked["model"].map(keys)
    return picked


def main() -> None:
    reviews = load_reviews()
    texts = prepare_many(reviews["text"])
    y = reviews["label"].to_numpy()
    folds = group_folds(y, group_ids(texts))
    scores, _, best = tune(texts, y, folds)
    summary = summarise(best_scores(scores, best))
    winner = summary.index[0]
    setting, _, estimator = best[winner]
    vectorizer, model = fit_final(texts, y, estimator)
    card = build_card(winner, setting, vectorizer, y, summary)
    for path in save_model(vectorizer, model, card):
        print(f"saved {path}")


if __name__ == "__main__":
    main()
