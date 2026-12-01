"""Word-list (lexicon) sentiment baselines: TextBlob and NLTK's VADER.

Neither is trained on our data. Each looks words up in a hand-made list of scores and returns a
polarity: TextBlob from -1 to 1, VADER a "compound" score from -1 to 1. A score within
±THRESHOLD of zero counts as neutral, the cut-off VADER's authors recommend.
"""

from functools import cache

from textblob import TextBlob

from src.nltk_data import ensure_nltk

THRESHOLD = 0.05


def polarity_label(score: float, threshold: float = THRESHOLD) -> str:
    if score >= threshold:
        return "positive"
    if score <= -threshold:
        return "negative"
    return "neutral"


def textblob_polarity(text: str) -> float:
    """TextBlob's polarity. Its sentiment lexicon ships with the pip package: no download."""
    return TextBlob(text).sentiment.polarity


@cache
def vader():
    """NLTK's VADER analyser, downloading its lexicon on first use if needed."""
    from nltk.sentiment.vader import SentimentIntensityAnalyzer

    if not ensure_nltk("vader_lexicon")["vader_lexicon"]:
        raise RuntimeError("The VADER lexicon is missing and could not be downloaded.")
    return SentimentIntensityAnalyzer()


def vader_compound(text: str) -> float:
    return vader().polarity_scores(text)["compound"]


def textblob_labels(texts) -> list[str]:
    return [polarity_label(textblob_polarity(text)) for text in texts]


def vader_labels(texts) -> list[str]:
    return [polarity_label(vader_compound(text)) for text in texts]
