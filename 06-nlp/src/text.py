"""Text cleaning and clause splitting, shared by training, the notebooks and the app.

`prepare()` is the one function every text goes through before TF-IDF, in training and in the
app alike, so the model always sees text in the same form.
"""

import re
import unicodedata

from src.hinglish import normalise

URL_RE = re.compile(r"https?://\S+|www\.\S+")
REPEAT_RE = re.compile(r"([^\W\d_])\1{2,}")  # three or more of the same letter (not digits)
# Keep Latin letters, digits, apostrophes and the Devanagari block (Hindi in its own script).
DROP_RE = re.compile(r"[^a-z0-9'ऀ-ॿ]+")
NUKTA = "़"  # the dot in ज़ / ख़ / ड़: dropped so ज़बरदस्त and जबरदस्त match
DANDA = "।"  # । ends a sentence in Hindi

# Clause boundaries: sentence ends, then contrast words ("but", Hinglish "lekin", "magar").
SENTENCE_RE = re.compile(rf"[.!?;\n{DANDA}]+")
CONTRAST_RE = re.compile(
    r"\b(?:but|however|although|though|whereas|lekin|magar|kintu)\b"
    r"|(?<=\bhai)\s+(?:par|pr)\b",  # "accha hai par ..." = "is good but ..."
    re.IGNORECASE,
)
MIN_CLAUSE_WORDS = 3  # a shorter comma-separated piece ("Battery,") joins the next one


def clean_text(text: object) -> str:
    """Lower-case, drop URLs and punctuation, shorten stretched letters ("goooood" → "good").

    Keeps digits ("5000mah", "2 days"), apostrophes ("don't") and Devanagari. Returns words
    separated by single spaces; anything that isn't a string becomes "".
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text).lower().replace("’", "'").replace(NUKTA, "")
    text = URL_RE.sub(" ", text)
    text = REPEAT_RE.sub(r"\1\1", text)
    text = DROP_RE.sub(" ", text)
    words = (word.strip("'") for word in text.split())
    return " ".join(word for word in words if word)


def prepare(text: object, hinglish: bool = True) -> str:
    """The model's input: `clean_text`, then (by default) Hinglish → English normalisation."""
    cleaned = clean_text(text)
    return normalise(cleaned) if hinglish else cleaned


def prepare_many(texts, hinglish: bool = True) -> list[str]:
    return [prepare(text, hinglish) for text in texts]


def split_clauses(text: object) -> list[str]:
    """Split a review into clauses so each aspect can get its own sentiment.

    "Camera is great but the battery drains fast." → ["Camera is great", "the battery drains
    fast"]. Splits at sentence ends, at contrast words and at commas; a comma piece of fewer than
    three words ("Battery, camera and display are excellent") is joined to the next piece, so a
    bare list of nouns keeps the opinion that follows it. The clauses keep their original text.
    """
    if not isinstance(text, str):
        return []
    clauses = []
    for sentence in SENTENCE_RE.split(URL_RE.sub(" ", text)):
        for part in CONTRAST_RE.split(sentence):
            clauses.extend(_split_commas(part))
    return clauses


def _split_commas(part: str) -> list[str]:
    pieces = [" ".join(piece.split()) for piece in part.split(",") if piece.strip()]
    merged: list[str] = []
    carry = ""
    for piece in pieces:
        piece = f"{carry}, {piece}" if carry else piece
        if len(piece.split()) < MIN_CLAUSE_WORDS:
            carry = piece
        else:
            merged.append(piece)
            carry = ""
    if carry:  # a short piece at the end joins the previous clause, or stands alone
        if merged:
            merged[-1] = f"{merged[-1]}, {carry}"
        else:
            merged.append(carry)
    return merged
