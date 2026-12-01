"""The trained model at work: overall sentiment, the words behind it, per-aspect sentiment.

`ReviewRadar.load(models_dir)` reads the vectoriser, model and model card that notebook 03 (or
`python -m src.train`) saved. `analyse()` explains one review; `analyse_many()` scores a batch.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.aspects import ASPECTS_BY_KEY, aspect_mentions
from src.hinglish import normalise_with_hits
from src.text import clean_text, prepare_many
from src.train import CARD_FILE, MODEL_FILE, VECTORIZER_FILE

MODEL_FILES = (VECTORIZER_FILE, MODEL_FILE, CARD_FILE)


def class_weights(model) -> np.ndarray:
    """The model's per-class word weights, shape (n_classes, n_features).

    Logistic regression and Linear SVC have `coef_`; Multinomial NB has log word probabilities;
    a calibrated model averages the weights of its fold models.
    """
    if hasattr(model, "coef_"):
        return np.asarray(model.coef_)
    if hasattr(model, "feature_log_prob_"):
        return np.asarray(model.feature_log_prob_)
    if hasattr(model, "calibrated_classifiers_"):
        return np.mean([class_weights(c.estimator) for c in model.calibrated_classifiers_], axis=0)
    raise TypeError(f"Can't read word weights from {type(model).__name__}")


@dataclass
class AspectResult:
    aspect: str
    label: str
    icon: str
    sentiment: str
    confidence: float
    clauses: list[str]


@dataclass
class Analysis:
    text: str
    prepared: str  # what the model read
    sentiment: str
    confidence: float
    probabilities: dict[str, float]
    known_words: int  # distinct vocabulary entries found; 0 means the model only guessed
    hinglish: list[tuple[str, str]] = field(default_factory=list)  # (Hinglish, English)
    top_words: pd.DataFrame = field(default_factory=pd.DataFrame)  # word, sentiment, strength
    aspects: list[AspectResult] = field(default_factory=list)


class ReviewRadar:
    def __init__(self, vectorizer, model, card: dict | None = None):
        self.vectorizer = vectorizer
        self.model = model
        self.card = card or {}
        self.labels = [str(label) for label in model.classes_]
        self.features = vectorizer.get_feature_names_out()
        self.weights = class_weights(model)

    @classmethod
    def load(cls, models_dir: Path) -> "ReviewRadar":
        card = json.loads((models_dir / CARD_FILE).read_text(encoding="utf-8"))
        return cls(joblib.load(models_dir / VECTORIZER_FILE), joblib.load(models_dir / MODEL_FILE),
                   card)

    def probabilities(self, texts, hinglish: bool = True) -> np.ndarray:
        """Class probabilities for raw texts, columns in `self.labels` order."""
        return self.model.predict_proba(self.vectorizer.transform(prepare_many(texts, hinglish)))

    def predict(self, texts, hinglish: bool = True) -> list[str]:
        return [self.labels[i] for i in self.probabilities(texts, hinglish).argmax(axis=1)]

    def word_votes(self, row, n: int = 8) -> pd.DataFrame:
        """The words and word pairs of one review that pushed hardest, and which class each
        pushed towards.

        A word's push towards class c = its TF-IDF value × (its weight for c − its mean weight
        for the other classes). Each word votes for the class it pushes hardest; `strength` is
        that push. Strongest first.
        """
        row = row.tocsr()
        margins = np.stack([
            self.weights[c] - np.delete(self.weights, c, axis=0).mean(axis=0)
            for c in range(len(self.labels))
        ])[:, row.indices] * row.data
        best = margins.argmax(axis=0)
        table = pd.DataFrame({
            "word": self.features[row.indices],
            "sentiment": [self.labels[c] for c in best],
            "strength": margins.max(axis=0),
        })
        return table.sort_values("strength", ascending=False).head(n).reset_index(drop=True)

    def analyse(self, text: str, hinglish: bool = True, n_words: int = 8) -> Analysis:
        cleaned = clean_text(text)
        prepared, hits = normalise_with_hits(cleaned) if hinglish else (cleaned, [])
        row = self.vectorizer.transform([prepared])
        probabilities = self.model.predict_proba(row)[0]
        best = int(probabilities.argmax())
        return Analysis(
            text=text,
            prepared=prepared,
            sentiment=self.labels[best],
            confidence=float(probabilities[best]),
            probabilities=dict(zip(self.labels, map(float, probabilities), strict=True)),
            known_words=int(row.nnz),
            hinglish=hits,
            top_words=self.word_votes(row, n_words),
            aspects=self.aspects(text, hinglish),
        )

    def aspects(self, text: str, hinglish: bool = True) -> list[AspectResult]:
        """Each aspect the review mentions, scored on the clause(s) that mention it."""
        mentions = aspect_mentions(text, hinglish)
        if not mentions:
            return []
        probabilities = self.model.predict_proba(
            self.vectorizer.transform([m.prepared for m in mentions]))
        results = []
        for key in dict.fromkeys(m.aspect for m in mentions):
            rows = [i for i, m in enumerate(mentions) if m.aspect == key]
            mean = probabilities[rows].mean(axis=0)
            aspect = ASPECTS_BY_KEY[key]
            results.append(AspectResult(
                aspect=key, label=aspect.label, icon=aspect.icon,
                sentiment=self.labels[int(mean.argmax())], confidence=float(mean.max()),
                clauses=[mentions[i].clause for i in rows],
            ))
        return results

    def analyse_many(self, texts, hinglish: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Score a batch: one row per review, and one row per (review, aspect) mention."""
        texts = ["" if not isinstance(t, str) else t for t in texts]
        probabilities = self.probabilities(texts, hinglish)
        best = probabilities.argmax(axis=1)
        reviews = pd.DataFrame({
            "review": texts,
            "sentiment": [self.labels[i] for i in best],
            "confidence": probabilities.max(axis=1),
        })
        mentions = [(i, m) for i, text in enumerate(texts) for m in aspect_mentions(text, hinglish)]
        columns = ["review_id", "aspect", "sentiment", "confidence"]
        if not mentions:
            reviews["aspects"] = ""
            return reviews, pd.DataFrame(columns=columns)
        clause_probabilities = self.model.predict_proba(
            self.vectorizer.transform([m.prepared for _, m in mentions]))
        long = pd.DataFrame(clause_probabilities, columns=self.labels)
        long["review_id"] = [i for i, _ in mentions]
        long["aspect"] = [m.aspect for _, m in mentions]
        mean = long.groupby(["review_id", "aspect"], sort=False)[self.labels].mean()
        aspects = pd.DataFrame({
            "review_id": mean.index.get_level_values(0),
            "aspect": mean.index.get_level_values(1),
            "sentiment": mean.idxmax(axis=1).to_numpy(),
            "confidence": mean.max(axis=1).to_numpy(),
        })
        named = aspects["aspect"].map(lambda key: ASPECTS_BY_KEY[key].label)
        summary = (named + " " + aspects["sentiment"]).groupby(aspects["review_id"]).agg(", ".join)
        reviews["aspects"] = reviews.index.map(summary).fillna("")
        return reviews, aspects[columns]
