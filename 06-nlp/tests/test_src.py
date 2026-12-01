"""Unit tests for src/: cleaning, clauses, the Hinglish layer, aspects, training helpers and the
saved model. None of them needs the review dataset or the network.

Run from the repo root (the test functions also run under pytest, if you have it):

    python 06-nlp/tests/test_src.py
"""

import sys
from pathlib import Path

import numpy as np

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

import src.nltk_data as nltk_data  # noqa: E402
from src.aspects import ASPECTS_BY_KEY, aspect_mentions, find_aspects  # noqa: E402
from src.data import (  # noqa: E402
    HANDWRITTEN_CSV,
    LABELS,
    MODELS_DIR,
    load_handwritten,
    rating_to_label,
)
from src.hinglish import normalise, normalise_with_hits  # noqa: E402
from src.lexicon import polarity_label, textblob_polarity  # noqa: E402
from src.radar import ReviewRadar  # noqa: E402
from src.text import clean_text, prepare, split_clauses  # noqa: E402
from src.train import GROUP_MIN_WORDS, fold_scores, group_ids  # noqa: E402

RADAR = ReviewRadar.load(MODELS_DIR)


# ---- data ---------------------------------------------------------------------------------
def test_rating_to_label():
    assert [rating_to_label(r) for r in (1, 2, 3, 4, 5)] == [
        "negative", "negative", "neutral", "positive", "positive"]
    assert rating_to_label(0) is None
    assert rating_to_label(float("nan")) is None


def test_handwritten_reviews_are_complete():
    hand = load_handwritten()
    assert list(hand.columns) == ["review", "label", "language", "aspects"]
    assert len(hand) == 52
    assert set(hand["label"]) == set(LABELS)
    assert hand["language"].value_counts().to_dict() == {"hinglish": 33, "english": 17,
                                                         "devanagari": 2}
    for cell in hand["aspects"].dropna():
        for pair in cell.split(";"):
            aspect, sentiment = pair.split(":")
            assert aspect in ASPECTS_BY_KEY and sentiment in LABELS, pair


def test_review_dataset_is_git_ignored():
    ignored = (MODULE_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert "data/flipkart_product.csv" in ignored
    # Besides that (git-ignored) download and data/raw/, data/ holds only our own reviews.
    present = {p.name for p in (MODULE_DIR / "data").iterdir()}
    assert present - {"flipkart_product.csv", "raw"} <= {".gitkeep", HANDWRITTEN_CSV.name}


# ---- text ---------------------------------------------------------------------------------
def test_clean_text():
    assert clean_text("Sooooo GOOD!!! https://example.com/x") == "soo good"
    assert clean_text("Don’t buy... (seriously)") == "don't buy seriously"
    assert clean_text("5000mAh battery, 2 days") == "5000mah battery 2 days"
    assert clean_text("ज़बरदस्त फ़ोन") == "जबरदस्त फोन"  # the nukta is dropped
    assert clean_text(None) == "" and clean_text(42) == ""


def test_split_clauses():
    assert split_clauses("Camera is great but the battery drains fast.") == [
        "Camera is great", "the battery drains fast"]
    assert split_clauses("Camera accha hai lekin battery bekar hai") == [
        "Camera accha hai", "battery bekar hai"]
    assert split_clauses("accha hai par daam zyada hai") == ["accha hai", "daam zyada hai"]
    # A short comma piece joins the opinion that follows it.
    assert split_clauses("Battery, camera and display are excellent") == [
        "Battery, camera and display are excellent"]
    assert split_clauses("Nice phone. See https://x.y/z for photos") == [
        "Nice phone", "See for photos"]
    assert split_clauses(None) == []


# ---- Hinglish -----------------------------------------------------------------------------
def test_spelling_variants_map_to_one_word():
    for variant in ("accha", "achha", "acha", "अच्छा"):
        assert normalise(clean_text(f"product {variant} hai")) == "product good", variant
    assert normalise("bekaar") == normalise("bekar") == "useless"


def test_phrases_and_negation():
    assert normalise("paisa vasool") == "value for money"
    assert normalise("theek thaak hai") == "average"
    assert normalise("camera accha nahi hai") == "camera not good"
    assert normalise("bahut accha nahi") == "not very good"
    assert normalise("nahi accha") == "not good"
    assert normalise("kaam nahi karta") == "not working"
    assert normalise("pasand nahi aaya") == "did not like it"


def test_english_is_left_alone():
    for text in ("it's good not great", "the battery is bad", "my ear ache got worse",
                 "this is not worth it"):
        assert normalise(text) == text, text


def test_hits_report_what_was_replaced():
    _, hits = normalise_with_hits("bahut accha hai paisa vasool")
    assert hits == [("bahut", "very"), ("accha", "good"), ("paisa vasool", "value for money")]


def test_prepare_can_skip_the_hinglish_layer():
    assert prepare("Bakwas!", hinglish=False) == "bakwas"
    assert prepare("Bakwas!") == "rubbish"


# ---- aspects ------------------------------------------------------------------------------
def test_find_aspects():
    assert find_aspects(prepare("TV picture quality is great")) == ["display"]
    assert find_aspects(prepare("camera quality is poor")) == ["camera"]
    assert find_aspects(prepare("build quality and value for money")) == ["quality", "price"]
    assert find_aspects(prepare("daam zyada hai")) == ["price"]
    assert find_aspects(prepare("bekar")) == []


def test_aspect_mentions_keep_their_own_clause():
    mentions = aspect_mentions("Camera accha hai lekin battery bekar hai")
    assert [(m.aspect, m.clause, m.prepared) for m in mentions] == [
        ("camera", "Camera accha hai", "camera good"),
        ("battery", "battery bekar hai", "battery useless"),
    ]


# ---- training helpers ---------------------------------------------------------------------
def test_group_ids_group_only_long_repeated_texts():
    long_text = " ".join(["word"] * GROUP_MIN_WORDS)
    ids = group_ids(["nice", "nice", long_text, long_text, "good product"])
    assert ids[0] != ids[1]  # short repeats are independent reviews
    assert ids[2] == ids[3]  # long repeats are one review shown twice
    assert len(set(ids)) == 4


def test_fold_scores():
    scores = fold_scores(np.array(["positive", "negative", "neutral"]),
                         np.array(["positive", "negative", "positive"]))
    assert scores["accuracy"] == 2 / 3
    assert scores["f1_neutral"] == 0.0


# ---- word lists and NLTK data -------------------------------------------------------------
def test_word_list_labels():
    assert polarity_label(0.5) == "positive"
    assert polarity_label(-0.05) == "negative"
    assert polarity_label(0.01) == "neutral"
    assert textblob_polarity("This is wonderful") > 0  # TextBlob's lexicon needs no download


def test_ensure_nltk_never_raises():
    def failing_download(*args, **kwargs):
        raise OSError("no network")

    original = nltk_data.nltk.download
    nltk_data.nltk.download = failing_download
    try:
        assert nltk_data.ensure_nltk("not_a_real_package") == {"not_a_real_package": False}
    finally:
        nltk_data.nltk.download = original


# ---- the saved model ----------------------------------------------------------------------
def test_model_card_matches_the_files():
    card = RADAR.card
    assert card["labels"] == list(LABELS) == RADAR.labels
    assert card["vocabulary_size"] == len(RADAR.features)
    assert card["model"] in card["cv_scores"]


def test_vocabulary_holds_short_common_terms_only():
    assert max(len(term.split()) for term in RADAR.features) == 2
    assert RADAR.vectorizer.min_df >= 5


def test_clear_reviews_get_the_right_sentiment():
    assert RADAR.predict(["Excellent product, totally worth the money",
                          "Worst purchase ever, stopped working in two days"]) == [
        "positive", "negative"]


def test_hinglish_layer_changes_the_answer():
    text = "Bakwas product hai, bilkul mat lena"
    assert RADAR.predict([text], hinglish=True) == ["negative"]
    assert RADAR.predict([text], hinglish=False) != ["negative"]


def test_analyse_explains_itself():
    analysis = RADAR.analyse("Camera accha hai lekin battery bekar hai")
    assert abs(sum(analysis.probabilities.values()) - 1) < 1e-6
    assert analysis.confidence == max(analysis.probabilities.values())
    votes = analysis.top_words
    assert list(votes.columns) == ["word", "sentiment", "strength"]
    assert set(votes["sentiment"]) <= set(LABELS)
    assert votes["strength"].is_monotonic_decreasing and (votes["strength"] > 0).all()
    assert {(a.aspect, a.sentiment) for a in analysis.aspects} == {
        ("camera", "positive"), ("battery", "negative")}


def test_unknown_words_are_reported():
    assert RADAR.analyse("xqzt vbnm").known_words == 0


def test_analyse_many():
    reviews, aspects = RADAR.analyse_many(["Fast delivery, good packing", "", None])
    assert list(reviews.columns) == ["review", "sentiment", "confidence", "aspects"]
    assert len(reviews) == 3 and reviews.loc[2, "review"] == ""
    assert set(aspects["aspect"]) == {"delivery", "packaging"}
    assert set(aspects["review_id"]) == {0}


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} unit tests passed")
