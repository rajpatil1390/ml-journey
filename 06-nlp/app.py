"""Review Radar: Streamlit app for module 06 (Natural Language Processing).

Paste a product review in English, Hinglish or Hindi, and the app shows:

- its sentiment (positive, neutral or negative) and the model's confidence,
- the words that pushed the model towards each sentiment,
- the aspects it mentions (battery, camera, display, delivery, packaging, price, quality,
  service), each with the sentiment of the clause that mentions it.

Batch mode scores a CSV of your own reviews and sums them up in charts.

The model (TF-IDF + a linear classifier, notebooks/03_review_radar.ipynb) was trained on public
product reviews from an Indian e-commerce site. models/ holds word weights only, never a review,
so the app needs no dataset. Its Python code makes no network calls; only the visitor's browser
fetches two Google fonts.

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 06-nlp/app.py
"""

import io
import re
from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st
from textblob import TextBlob

from src.charts import (
    SENTIMENT_COLORS,
    aspect_chart,
    probability_chart,
    sentiment_counts_chart,
    word_votes_chart,
)
from src.data import LABELS, load_handwritten
from src.lexicon import polarity_label
from src.radar import MODEL_FILES, ReviewRadar

MODULE_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODULE_DIR / "models"
MAX_ROWS = 5_000
README_DATASET = "https://github.com/rajpatil1390/ml-journey/tree/main/06-nlp#dataset"

ICONS = {"negative": ":material/thumb_down:", "neutral": ":material/thumbs_up_down:",
         "positive": ":material/thumb_up:"}
BADGE_COLORS = {"negative": "red", "neutral": "gray", "positive": "blue"}
VIEWS = {
    "review": ":material/rate_review: One review",
    "batch": ":material/table_view: Batch mode",
    "about": ":material/info: How it works",
}
# Our own example reviews (none of them comes from the training data).
EXAMPLES = {
    "Hinglish, mixed": "Camera bahut accha hai lekin battery bekar hai, ek din bhi nahi chalti. "
                       "Delivery fast thi.",
    "English, happy": "Value for money! The display is bright and the battery easily lasts two "
                      "days.",
    "English, unhappy": "The screen cracked within a week and the replacement took a month, "
                        "worst service. Total waste of money.",
    "Hinglish, unhappy": "Bakwas product, paisa barbaad. Quality ekdum ghatiya hai, mat lena.",
    "हिंदी": "बहुत अच्छा फोन है, कैमरा भी मस्त है लेकिन दाम थोड़ा ज़्यादा है",
    # Shown on purpose: the model gets this one wrong, and the app says why.
    "Known limitation": "Product is great but delivery was very late",
}
DEFAULT_EXAMPLE = "Hinglish, mixed"
KNOWN_LIMITATION = "Known limitation"
KNOWN_LIMITATION_NOTE = (
    "Star ratings judge the product, not the courier: the model learned \"delivery\" from mostly "
    "happy reviews and gives \"late\" little weight, so it calls this delivery positive."
)
TEXT_COLUMN_HINTS = ("review", "text", "comment", "feedback", "summary", "body")
MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|:<>~$])")


def page_css(accent: str) -> str:
    """Navy banner with a saffron title and a tricolour stripe; the result card takes the colour
    of the predicted sentiment. The base theme (saffron controls, warm page, Hind and Baloo 2
    fonts) is in .streamlit/config.toml next to this file."""
    return f"""
<style>
.rr-banner {{
    position: relative;
    overflow: hidden;
    background: linear-gradient(120deg, #14215B 0%, #1E3A8A 70%, #2B4BA8 100%);
    border-radius: 18px;
    padding: 1.1rem 1.6rem 1.2rem;
    margin-bottom: 0.3rem;
    box-shadow: 0 8px 22px rgba(20, 33, 91, 0.25);
}}
.rr-banner::after {{
    content: "";
    position: absolute;
    left: 0;
    right: 0;
    bottom: 0;
    height: 6px;
    background: linear-gradient(90deg, #FF9933 0 33.3%, #FFFFFF 33.3% 66.6%, #138808 66.6% 100%);
}}
.rr-banner h1 {{
    font-family: 'Baloo 2', sans-serif;
    color: #FF9933;
    font-size: 2.3rem;
    line-height: 1.15;
    margin: 0;
    padding: 0;
}}
.rr-banner .rr-hindi {{ font-family: 'Baloo 2', sans-serif; color: #FFF8EC; font-size: 1.15rem; }}
.rr-banner p {{ color: #DCE3F5; margin: 0.35rem 0 0.2rem; font-size: 0.95rem; }}
.st-key-result_card {{
    border-left: 6px solid {accent};
    background: rgba(255, 153, 51, 0.07);
    border-radius: 14px;
    padding: 0.4rem 1rem 0.6rem;
}}
[class*="st-key-aspect_"] {{ border-top: 3px solid #FF9933; background: #FFFFFF; }}
</style>
"""


def escape_markdown(text: str) -> str:
    """Show user text literally inside Markdown (no links, bold, icons or colours)."""
    return MARKDOWN_SPECIAL.sub(r"\\\1", text)


@st.cache_resource
def load_radar(models_dir: Path) -> ReviewRadar:
    """The vectoriser, model and model card, loaded once per server process."""
    return ReviewRadar.load(models_dir)


@st.cache_data(max_entries=4, show_spinner=False)
def read_upload(data: bytes) -> pd.DataFrame:
    """An uploaded CSV, every column as text. UTF-8 first, then latin-1 (which never fails)."""
    try:
        return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False,
                           encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False,
                           encoding="latin-1")


@st.cache_data(max_entries=8, show_spinner="Reading the reviews…")
def analyse_batch(_radar: ReviewRadar, texts: tuple[str, ...], hinglish: bool):
    return _radar.analyse_many(list(texts), hinglish)


def guess_text_column(table: pd.DataFrame) -> int:
    """The first column named like a review, else the column with the longest values."""
    for i, name in enumerate(table.columns):
        if any(hint in str(name).lower() for hint in TEXT_COLUMN_HINTS):
            return i
    lengths = [table[name].astype(str).str.len().mean() for name in table.columns]
    return int(pd.Series(lengths).fillna(0).idxmax())


def use_example() -> None:
    choice = st.session_state.get("example")
    if choice:
        st.session_state.review = EXAMPLES[choice]


# ---- Page ---------------------------------------------------------------------------------
st.set_page_config(page_title="Review Radar", page_icon="📡", layout="wide")
st.html(
    """
    <div class="rr-banner">
      <h1>📡 Review Radar</h1>
      <div class="rr-hindi">रिव्यू रडार · ग्राहक की बात, साफ़ साफ़</div>
      <p>Paste a product review in English, Hinglish or Hindi. Review Radar tells you whether it
      is positive, neutral or negative, which words decided it, and how the reviewer felt about
      the battery, camera, delivery, price and more.</p>
    </div>
    """
)
st.caption("ML Journey · Module 06: Natural Language Processing")

missing = [name for name in MODEL_FILES if not (MODELS_DIR / name).exists()]
if missing:
    st.html(page_css(SENTIMENT_COLORS["neutral"]))
    st.info(f"Run `notebooks/03_review_radar.ipynb` to create: {', '.join(missing)}.",
            title="Model missing")
    st.stop()

radar = load_radar(MODELS_DIR)
card = radar.card
if card.get("sklearn_version") != sklearn.__version__:
    st.warning(
        f"The model was trained with scikit-learn {card.get('sklearn_version')}, but "
        f"{sklearn.__version__} is installed. Retrain it or pin the training version.",
        title="Version mismatch",
    )

st.session_state.setdefault("review", EXAMPLES[DEFAULT_EXAMPLE])
view_column, toggle_column = st.columns([3, 1], vertical_alignment="bottom")
with view_column:
    view = st.segmented_control("View", list(VIEWS), format_func=VIEWS.get, default="review",
                                required=True, key="view", label_visibility="collapsed",
                                wrap=True)
with toggle_column:
    hinglish = st.toggle(
        "Understand Hinglish", value=True, key="hinglish",
        help="Maps common Hinglish and Hindi words (accha, bekar, paisa vasool, nahi, ...) to "
             "the English words the model knows before it reads the review.",
    )

# ---- One review ---------------------------------------------------------------------------
if view == "review":
    st.pills("Try an example", list(EXAMPLES), key="example", on_change=use_example)
    st.text_area("Your review", key="review", height=110, max_chars=2_000,
                 placeholder="Type or paste a product review")
    text = st.session_state.review.strip()
    if not text:
        st.html(page_css(SENTIMENT_COLORS["neutral"]))
        st.info("Type or paste a review, or pick an example above.", icon=":material/edit:")
        st.stop()
    if text == EXAMPLES[KNOWN_LIMITATION]:
        st.info(KNOWN_LIMITATION_NOTE, title="Known limitation", icon=":material/report:")

    analysis = radar.analyse(text, hinglish=hinglish)
    st.html(page_css(SENTIMENT_COLORS[analysis.sentiment]))
    if analysis.known_words == 0:
        st.warning(
            "None of these words are in the model's vocabulary, so any answer would be a guess. "
            "Try a longer review" + ("" if hinglish else ", or turn on Understand Hinglish") + ".",
            title="Can't tell",
        )
        st.stop()

    result_column, words_column = st.columns([2, 3], gap="large")
    with result_column, st.container(key="result_card"):
        sentiment = analysis.sentiment
        st.markdown(f"### {ICONS[sentiment]} {sentiment.capitalize()}")
        st.caption(f"{analysis.confidence:.0%} confident · the model knew {analysis.known_words} "
                   "of the review's words and word pairs")
        st.altair_chart(probability_chart(analysis.probabilities), key="probabilities",
                        alt=f"Probability of each sentiment, highest for {sentiment}")
        if analysis.hinglish:
            badges = " ".join(f":orange-badge[{escape_markdown(h)} → {e}]"
                              for h, e in analysis.hinglish)
            st.markdown(f"**Hinglish understood:** {badges}")
    with words_column:
        st.markdown("#### Words that drove it")
        st.altair_chart(word_votes_chart(analysis.top_words), key="words",
                        alt="The words that pushed the model hardest, coloured by the sentiment "
                            "each one pushed towards")
        st.caption("Each word or word pair the model knows pushes towards one sentiment; a longer "
                   "bar pushes harder. Hinglish words appear in English, as the model read them.")

    st.markdown("#### Aspects mentioned")
    if analysis.aspects:
        for start in range(0, len(analysis.aspects), 4):
            for column, result in zip(st.columns(4), analysis.aspects[start:start + 4],
                                      strict=False):
                with column, st.container(border=True, key=f"aspect_{result.aspect}"):
                    st.markdown(f"**{result.icon} {result.label}**")
                    st.badge(result.sentiment.capitalize(), icon=ICONS[result.sentiment],
                             color=BADGE_COLORS[result.sentiment])
                    quotes = " / ".join(escape_markdown(c) for c in result.clauses)
                    st.caption(f"{result.confidence:.0%} confident · “{quotes}”")
    else:
        st.caption("No aspect words found. The app looks for battery, camera, display, delivery, "
                   "packaging, price or value, quality and service.")

    with st.expander("Compare with a word list, and see what the model read"):
        polarity = TextBlob(text).sentiment.polarity
        st.markdown(
            f"**TextBlob word list:** {polarity_label(polarity)} (polarity {polarity:+.2f}). "
            "A word list needs no training, but it only knows the English words on its list."
        )
        st.markdown("**What the model read** (cleaned, and Hinglish normalised if switched on):")
        st.code(analysis.prepared, language=None, wrap_lines=True)

# ---- Batch mode ---------------------------------------------------------------------------
elif view == "batch":
    st.html(page_css(SENTIMENT_COLORS["neutral"]))
    source = st.segmented_control("Reviews to analyse", ["Our sample", "Upload a CSV"],
                                  default="Our sample", required=True, key="batch_source")
    table = None
    if source == "Upload a CSV":
        upload = st.file_uploader(
            "A CSV file with one review per row", type="csv", key="upload",
            help="Read in memory for this session only: nothing is stored or sent anywhere.",
        )
        if upload is None:
            st.info("Upload a CSV of your own reviews. Any column of text works; you pick which.",
                    icon=":material/upload_file:")
        else:
            try:
                table = read_upload(upload.getvalue())
            except (pd.errors.ParserError, pd.errors.EmptyDataError, ValueError) as error:
                st.error(f"Couldn't read that file as CSV: {error}", title="Unreadable file")
    else:
        table = load_handwritten()[["review", "language"]]
        st.caption("52 reviews we wrote ourselves in English, Hinglish and Hindi to test the app. "
                   "None comes from the training data.")

    if table is not None and table.empty:
        st.warning("The file has no rows.", title="Empty file")
    elif table is not None:
        columns = list(table.columns)
        column = st.selectbox("Column with the review text", columns,
                              index=guess_text_column(table),
                              key=f"text_column_{abs(hash(tuple(columns)))}")
        texts = table[column].fillna("").astype(str)
        if len(texts) > MAX_ROWS:
            st.warning(f"Only the first {MAX_ROWS:,} of {len(texts):,} rows are analysed.",
                       title="Large file")
            texts = texts.head(MAX_ROWS)
        reviews, aspects = analyse_batch(radar, tuple(texts), hinglish)

        shares = reviews["sentiment"].value_counts(normalize=True).reindex(LABELS, fill_value=0)
        with st.container(horizontal=True):
            st.metric("Reviews", f"{len(reviews):,}", border=True)
            for label in reversed(LABELS):
                st.metric(label.capitalize(), f"{shares[label]:.0%}", border=True)
            st.metric("Mean confidence", f"{reviews['confidence'].mean():.0%}", border=True)

        left, right = st.columns(2, gap="large")
        with left:
            st.markdown("#### Sentiment")
            st.altair_chart(sentiment_counts_chart(reviews), key="batch_sentiment",
                            alt="Number of reviews predicted positive, neutral and negative")
        with right:
            st.markdown("#### Aspects")
            if aspects.empty:
                st.caption("None of these reviews mentions an aspect the app knows.")
            else:
                st.altair_chart(aspect_chart(aspects), key="batch_aspects",
                                alt="Mentions of each aspect, split by sentiment")

        st.markdown("#### Every review")
        st.dataframe(
            reviews, hide_index=True, key="batch_table",
            column_config={
                "review": st.column_config.TextColumn("Review", width="large"),
                "sentiment": st.column_config.TextColumn("Sentiment"),
                "confidence": st.column_config.ProgressColumn(
                    "Confidence", format="percent", min_value=0.0, max_value=1.0),
                "aspects": st.column_config.TextColumn("Aspects (sentiment)", width="medium"),
            },
            alt="Each review with its predicted sentiment, confidence and aspects",
        )
        st.download_button("Download the results (CSV)", reviews.to_csv(index=False),
                           file_name="review_radar_results.csv", mime="text/csv",
                           icon=":material/download:", on_click="ignore")

# ---- How it works -------------------------------------------------------------------------
else:
    st.html(page_css(SENTIMENT_COLORS["neutral"]))
    st.markdown(
        f"""
1. **Labels from stars.** The model learned from about {card.get('n_reviews', 0):,} product
   reviews from an Indian e-commerce site: 1-2 stars count as negative, 3 as neutral, 4-5 as
   positive.
2. **Cleaning.** Lower case; no URLs or punctuation; stretched words shortened ("goooood" →
   "good"); Devanagari kept.
3. **Hinglish layer.** A small hand-made lexicon maps Hinglish and Hindi words to English
   (accha → good, bekar → useless, paisa vasool → value for money) and moves a Hindi "nahi" in
   front of the word it negates ("accha nahi" → "not good").
4. **TF-IDF.** Each review becomes a vector of {card.get('vocabulary_size', 0):,} words and word
   pairs, each one seen in at least {card.get('min_df', 5)} training reviews.
5. **Model.** {card.get('model', '?')} ({card.get('params', '')}) won a five-fold
   cross-validation against two other models and two word lists, on macro F1 (the three classes
   count equally).
6. **Aspects.** The review is split into clauses at full stops, commas and "but / lekin /
   magar"; each clause that names an aspect is scored by the same model.
"""
    )
    scores = card.get("cv_scores", {})
    if scores:
        st.markdown("#### Cross-validation scores")
        st.dataframe(
            pd.DataFrame([{
                "model": name + (" (deployed)" if name == card.get("model") else ""),
                "macro F1": f"{row['macro_f1_mean']:.3f} ± {row['macro_f1_std']:.3f}",
                "accuracy": f"{row['accuracy_mean']:.3f}",
                **{f"F1 {label}": round(row[f"f1_{label}_mean"], 3) for label in LABELS},
            } for name, row in scores.items()]),
            hide_index=True, alt="Cross-validated scores of every model and word list",
        )
    examples = card.get("hinglish_examples")
    if examples:
        st.markdown(
            f"On {examples['n']} hand-written Hinglish and Hindi reviews, the Hinglish layer "
            f"moves the model's accuracy from {examples['accuracy_without_layer']:.0%} to "
            f"{examples['accuracy_with_layer']:.0%}."
        )
    st.markdown("#### Limitations")
    st.markdown(
        """
- **Labels from stars are noisy.** People write "good" and give 3 stars, or praise the product
  and give 1 star for the delivery. Neutral is the hardest class.
- **Stars rate the product, not the courier.** Many happy reviews say "delivery was a bit late
  but the product is great", so the model learned "late" as a harmless word, and it often
  misses a complaint about delivery alone ("late delivery" comes out positive).
- **The Hinglish layer is a small word list.** Spellings and words it doesn't know are left
  as they are, and the model mostly learned from English.
- **Sarcasm fools it.** "Great, it broke on day one" contains "great".
- **Aspects come from a word list too**, and two aspects in one clause share its sentiment.
"""
    )

st.divider()
st.caption(
    "Model trained on public product reviews from an Indian e-commerce site, published on Kaggle "
    "(database under the ODbL 1.0; review texts © their authors, not included here). "
    f"[Dataset credit and licence]({README_DATASET}). Sentiment labels come from star ratings, "
    "so treat the answers as a guide, not a verdict."
)
