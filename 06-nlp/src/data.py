"""Paths, the rating → sentiment rule, and loaders for the module's datasets.

The review dataset (credited in the README) is git-ignored: its review texts are © their authors,
so only training reads it, and notebook outputs show aggregates only. The app never needs it.
"""

from pathlib import Path

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_DIR / "data"
MODELS_DIR = MODULE_DIR / "models"

REVIEWS_CSV = DATA_DIR / "flipkart_product.csv"  # git-ignored, see the README for the download
# Our own hand-written English and Hinglish reviews: the Hinglish test set and the app's sample.
HANDWRITTEN_CSV = DATA_DIR / "handwritten_reviews.csv"

# Lesson 4 asks for the hotel data in the lessons' own data folder (6-NLP/data). We also accept
# a copy in data/raw/, which the root .gitignore keeps out of git.
HOTEL_CSV_NAME = "Hotel_Reviews.csv"
HOTEL_CSV_CANDIDATES = (
    MODULE_DIR.parents[1] / "ML-For-Beginners" / "6-NLP" / "data" / HOTEL_CSV_NAME,
    DATA_DIR / "raw" / HOTEL_CSV_NAME,
)

LABELS = ("negative", "neutral", "positive")


def rating_to_label(rating: float) -> str | None:
    """1-2 stars → negative, 3 → neutral, 4-5 → positive; anything else → None."""
    if rating in (1, 2):
        return "negative"
    if rating == 3:
        return "neutral"
    if rating in (4, 5):
        return "positive"
    return None


def load_reviews(path: Path = REVIEWS_CSV) -> pd.DataFrame:
    """The review dataset as `text`, `rating`, `label` and `price` (rupees).

    `text` is the review body (the `Summary` column). The short `Review` column is left out: it
    holds stock titles such as "Super!" that the site picks from the star rating, so it would
    leak the label. Rows without a valid 1-5 rating or without text are dropped.
    """
    raw = pd.read_csv(path, encoding="latin-1", usecols=["Price", "Rate", "Summary"])
    rating = pd.to_numeric(raw["Rate"], errors="coerce")
    text = raw["Summary"].fillna("").astype(str).str.strip()
    price = pd.to_numeric(raw["Price"].astype(str).str.replace(r"[^0-9.]", "", regex=True),
                          errors="coerce")
    df = pd.DataFrame({"text": text, "rating": rating, "price": price})
    df = df[df["rating"].isin([1, 2, 3, 4, 5]) & (df["text"] != "")].copy()
    df["rating"] = df["rating"].astype(int)
    df["label"] = df["rating"].map(rating_to_label)
    return df.reset_index(drop=True)


def load_handwritten(path: Path = HANDWRITTEN_CSV) -> pd.DataFrame:
    """Our own example reviews: `review`, `label` (expected sentiment), `language` (en/hinglish)."""
    return pd.read_csv(path, encoding="utf-8")


def find_hotel_csv() -> Path | None:
    """The first hotel reviews CSV that exists, or None if it hasn't been downloaded."""
    return next((path for path in HOTEL_CSV_CANDIDATES if path.exists()), None)
