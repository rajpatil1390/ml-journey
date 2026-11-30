"""Desi Dish Detective: Streamlit app for module 04 (Classification).

Pick or type ingredients, in English or Hindi. An ONNX model trained on the lesson's cuisine data
(notebooks/01) guesses the cuisine: Chinese, Indian, Japanese, Korean or Thai. If it says Indian,
two models trained on Indian Food 101 (notebooks/02) guess the region and whether the dish is
vegetarian, and "Why this prediction?" shows which of your ingredients pushed each guess, read
from the models' coefficients and importances.

Everything comes from the trained models in models/: the app ships no data from Indian Food 101,
never reads data/indian_food.csv and makes no network calls.

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 04-classification/app.py
"""

from pathlib import Path

import joblib
import pandas as pd
import sklearn
import streamlit as st

from src.cuisine import CUISINES, load_cuisine_card, onnx_predict, onnx_session
from src.explain import Explanation, explain
from src.features import COMMON_INGREDIENTS, cuisine_vector
from src.indian import load_indian_card, non_veg_ingredients
from src.ingredients import display_name, normalize_ingredient, normalize_list

MODULE_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODULE_DIR / "models"

SAFFRON, TURMERIC, CHILLI, CARDAMOM = "#E8871E", "#E3A008", "#B23A22", "#5E7F1F"
CUISINE_ICONS = {"chinese": "🥡", "indian": "🍛", "japanese": "🍣", "korean": "🍲", "thai": "🍜"}

# Example baskets, written the way people type them (Hindi names on purpose).
EXAMPLES = {
    "🍛 Paneer butter masala": "paneer, tamatar, makhan, malai, garam masala, kasuri methi, "
    "adrak, lehsun",
    "🍗 Butter chicken": "murgh, dahi, makhan, malai, tamatar, garam masala, kasuri methi",
    "🥞 Masala dosa": "urad dal, chawal, aloo, rai, kadi patta, haldi, hari mirch",
    "🍮 Rasgulla": "chhena, chini, elaichi, gulab jal",
    "🍣 Sushi": "salmon, seaweed, wasabi, soy sauce, rice vinegar, sake",
    "🍜 Pad thai": "fish sauce, tamarind, peanut, egg, lime, scallion, cayenne",
    "🥡 Kung pao chicken": "chicken, peanut, soy sauce, vinegar, red chilli, scallion, starch",
    "🍲 Bibimbap": "beef, soy sauce, sesame oil, egg, carrot, chilli, sesame seed",
}
DEFAULT_EXAMPLE = "🍛 Paneer butter masala"

# Theme: warm spice colours. Kept here (not in .streamlit/config.toml) on purpose. Rules target
# the `.st-key-<key>` classes Streamlit adds to keyed elements wherever possible.
CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Baloo+2:wght@600;800&display=swap');
.stApp {{
    background-image:
        radial-gradient(circle at 0% 0%, rgba(232, 135, 30, 0.12), transparent 38%),
        radial-gradient(circle at 100% 100%, rgba(178, 58, 34, 0.10), transparent 42%);
}}
.dd-banner {{
    background: linear-gradient(120deg, {CHILLI} 0%, {SAFFRON} 55%, {TURMERIC} 100%);
    color: #FFF8EC;
    border-radius: 18px;
    padding: 1.3rem 1.6rem 1.1rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 8px 22px rgba(178, 58, 34, 0.25);
}}
.dd-banner h1 {{
    font-family: 'Baloo 2', sans-serif;
    font-weight: 800;
    color: #FFF8EC;
    font-size: 2.3rem;
    line-height: 1.1;
    margin: 0;
    padding: 0;
}}
.dd-banner .dd-hindi {{ font-family: 'Baloo 2', sans-serif; font-size: 1.15rem; opacity: 0.95; }}
.dd-banner p {{ color: #FFF1D6; margin: 0.35rem 0 0; font-size: 0.95rem; }}
.st-key-picked span[data-tag] {{
    background-color: {TURMERIC} !important;
    color: #2B1600 !important;
}}
/* Streamlit styles the selected pill with the theme's primary colour; override it with saffron. */
.st-key-examples button[aria-checked="true"] {{
    background-color: rgba(232, 135, 30, 0.18) !important;
    border-color: {SAFFRON} !important;
    color: inherit !important;
}}
.st-key-verdict, .st-key-region_card, .st-key-veg_card, .st-key-why_card {{
    border-left: 6px solid {SAFFRON};
    background: rgba(232, 135, 30, 0.07);
    border-radius: 14px;
    padding: 0.4rem 0.9rem 0.6rem;
}}
.st-key-region_card {{ border-left-color: {CHILLI}; }}
.st-key-veg_card, .st-key-why_card {{ border-left-color: {CARDAMOM}; }}
</style>
"""


@st.cache_resource
def load_models(models_dir: Path):
    """ONNX cuisine model, veg and region models and their cards: once per server process."""
    return {
        "cuisine": onnx_session(models_dir / "cuisine_model.onnx"),
        "cuisine_card": load_cuisine_card(models_dir / "cuisine_card.json"),
        "veg": joblib.load(models_dir / "veg_model.joblib"),
        "region": joblib.load(models_dir / "region_model.joblib"),
        "indian_card": load_indian_card(models_dir / "indian_card.json"),
    }


def cv_score(results: list[dict], model: str) -> float:
    """Mean cross-validated macro F1 of one model in a model card's results table."""
    return next(row["Macro F1"] for row in results if row["Model"] == model)


def region_reasons(explanation: Explanation, region: str, top: int = 3) -> str:
    """Markdown bullets: the ingredients pushing hardest towards `region`, and the one pulling
    hardest away from it."""
    table = explanation.table
    if table.empty:
        return "None of your ingredients are in the region model's vocabulary."
    lines = [
        f"- **{row.ingredient}** pushes towards {region} ({row.push:+.2f})"
        for row in table[table["push"] > 0].head(top).itertuples()
    ]
    lines += [
        f"- **{row.ingredient}** pulls away from {region} ({row.push:+.2f})"
        for row in table[table["push"] < 0].tail(1).itertuples()
    ]
    return "\n".join(lines)


def veg_reasons(explanation: Explanation, meat: list[str], top: int = 3) -> str:
    """Markdown bullets: the meat/fish/egg flag, then the ingredients that move the veg model's
    probability the most."""
    side = "veg" if explanation.target == "vegetarian" else "non-veg"
    flag = (f"**yes** ({', '.join(meat)})" if meat else "**no**")
    lines = [f"- Meat, fish or egg present: {flag}"]
    if explanation.flag_importance is not None:
        lines[0] += (
            f". That one feature carries {explanation.flag_importance:.0%} of the forest's "
            "importance."
        )
    lines += [
        f"- **{row.ingredient}**: {row.push * 100:+.0f} points towards {side} "
        f"· importance {row.importance:.1%}"
        for row in explanation.table.head(top).itertuples()
    ]
    return "\n".join(lines)


@st.cache_data
def ingredient_options(features: tuple, indian_vocabulary: tuple) -> list[str]:
    """Every ingredient either dataset knows, under its canonical name."""
    names = {normalize_ingredient(name) for name in (*features, *COMMON_INGREDIENTS)}
    return sorted((names | set(indian_vocabulary)) - {""})


def percent(probability: float) -> str:
    """Rounded percentage that never claims certainty: 0.998 shows as ">99%", not "100%"."""
    if probability < 0.005:
        return "<1%"
    if probability >= 0.995:
        return ">99%"
    return f"{probability:.0%}"


def apply_example() -> None:
    """Put the chosen example into the text box and clear the picked ingredients."""
    name = st.session_state.example
    if name:
        st.session_state.typed = EXAMPLES[name]
        st.session_state.picked = []


def clear_example() -> None:
    """Edited by hand, so the inputs no longer match the example."""
    st.session_state.example = None


st.set_page_config(page_title="Desi Dish Detective", page_icon="🍛", layout="centered")
st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    """
    <div class="dd-banner">
      <h1>🍛 Desi Dish Detective</h1>
      <div class="dd-hindi">सामग्री बताइए, व्यंजन पहचानिए</div>
      <p>Give it your ingredients and it guesses the cuisine. If the dish is Indian,
      it also guesses the region and whether it is veg, and shows which ingredients drove each
      guess.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("ML Journey · Module 04: Classification")

required = ["cuisine_model.onnx", "cuisine_card.json", "veg_model.joblib",
            "region_model.joblib", "indian_card.json"]
missing = [name for name in required if not (MODELS_DIR / name).exists()]
if missing:
    st.info(
        f"Run the notebooks in `notebooks/` (or `python -m src.train`) to create: "
        f"{', '.join(missing)}.",
        title="Models missing",
    )
    st.stop()

models = load_models(MODELS_DIR)
cuisine_card, indian_card = models["cuisine_card"], models["indian_card"]
for card in (cuisine_card, indian_card):
    if card["sklearn_version"] != sklearn.__version__:
        st.warning(
            f"The models were trained with scikit-learn {card['sklearn_version']}, but "
            f"{sklearn.__version__} is installed. Retrain them or pin the training version.",
            title="Version mismatch",
        )
        break

# ---- Inputs -------------------------------------------------------------------------------
st.session_state.setdefault("example", DEFAULT_EXAMPLE)
st.session_state.setdefault("typed", EXAMPLES[DEFAULT_EXAMPLE])
st.session_state.setdefault("picked", [])

options = ingredient_options(tuple(cuisine_card["features"]), tuple(indian_card["vocabulary"]))
with st.container(key="examples"):
    st.pills("Try an example", list(EXAMPLES), key="example", on_change=apply_example)
st.multiselect(
    "Pick ingredients",
    options,
    key="picked",
    format_func=display_name,
    placeholder="Search in English or Hindi, e.g. jeera, haldi, soy sauce…",
    on_change=clear_example,
)
st.text_input(
    "…or type them, separated by commas (English or Hindi)",
    key="typed",
    placeholder="dahi, jeera, haldi, adrak, hari mirch",
    on_change=clear_example,
)

ingredients = normalize_list([*st.session_state.picked, st.session_state.typed])
if not ingredients:
    st.info("Pick or type a few ingredients to start.", icon=":material/restaurant:")
    st.stop()

st.markdown(
    "**Understood as:** " + " ".join(f":orange-badge[{name}]" for name in ingredients)
)

# ---- Stage 1: cuisine (ONNX model) -------------------------------------------------------
vector, matched, common, unknown = cuisine_vector(ingredients, cuisine_card["features"])
notes = []
if common:
    notes.append(
        f"{', '.join(common)}: left out by the cuisine model (the lesson drops rice, garlic and "
        "ginger because every cuisine uses them)"
    )
if unknown:
    notes.append(f"{', '.join(unknown)}: not in the lesson's cuisine data")
if notes:
    st.caption(" · ".join(notes))
if not matched:
    st.warning(
        "None of these ingredients are in the lesson's cuisine data, so the cuisine model has "
        "nothing to go on. Add a few more.",
        title="Can't tell yet",
    )
    st.stop()

_, probabilities = onnx_predict(models["cuisine"], vector)
cuisine_probs = pd.Series(probabilities[0], index=CUISINES).sort_values(ascending=False)
top_cuisine, top_probability = cuisine_probs.index[0], float(cuisine_probs.iloc[0])

with st.container(key="verdict"):
    st.subheader(
        f"{CUISINE_ICONS[top_cuisine]} Most likely **{top_cuisine.title()}** "
        f"· {percent(top_probability)}",
        anchor=False,
    )
    chart = pd.DataFrame(
        {
            "cuisine": [f"{CUISINE_ICONS[c]} {c.title()}" for c in cuisine_probs.index],
            "probability": cuisine_probs.to_numpy(),
        }
    )
    st.bar_chart(
        chart, x="cuisine", y="probability", horizontal=True, sort="-probability",
        color=SAFFRON, x_label="", y_label="probability", height=210,
        alt="Bar chart of the probability of each of the five cuisines",
    )
    st.caption(
        f"{cuisine_card['model']} exported to ONNX · macro F1 "
        f"{cuisine_card['leak_free_protocol'][0]['Macro F1']:.2f} on recipes it never saw"
    )

if top_cuisine != "indian":
    st.info(
        f"Not Indian, so no region or veg check. Indian scored {percent(cuisine_probs['indian'])}.",
        icon=":material/travel_explore:",
    )
    st.stop()

# ---- Stage 2: India track -----------------------------------------------------------------
vocabulary = set(indian_card["vocabulary"])
known = [name for name in ingredients if name in vocabulary]
if not known:
    st.warning(
        "None of these ingredients appear in Indian Food 101, so the region and veg guesses "
        "below are close to the dataset's averages.",
        title="Unfamiliar ingredients",
    )

region_model, veg_model = models["region"], models["veg"]
region_probs = pd.Series(
    region_model.predict_proba([ingredients])[0], index=region_model.classes_
).sort_values(ascending=False)
veg_probs = pd.Series(veg_model.predict_proba([ingredients])[0], index=veg_model.classes_)
is_veg = veg_probs.get("vegetarian", 0.0) >= 0.5
meat = non_veg_ingredients(ingredients)

left, right = st.columns(2)
with left, st.container(key="region_card", height="stretch"):
    st.markdown("##### :material/map: Likely region")
    best_region = region_probs.index[0]
    st.markdown(f"### {best_region} · {percent(region_probs.iloc[0])}")
    others = " · ".join(f"{r} {percent(p)}" for r, p in region_probs.iloc[1:3].items())
    st.caption(f"Next: {others}")
    st.caption(
        f"Region model: macro F1 {indian_card['region']['results'][0]['Macro F1']:.2f} in "
        "cross-validation, so treat it as a hint. Central India has only 3 dishes."
    )
with right, st.container(key="veg_card", height="stretch"):
    st.markdown("##### :material/eco: Veg or non-veg")
    if is_veg:
        st.markdown(f"### :green[●] Vegetarian · {percent(veg_probs['vegetarian'])}")
    else:
        st.markdown(f"### :red[▲] Non-vegetarian · {percent(veg_probs['non vegetarian'])}")
    reason = (f"Contains {', '.join(meat)}." if meat
              else "No meat, fish or egg in your list.")
    st.caption(reason)
    veg_results = indian_card["veg"]["results"]
    st.caption(
        f"Veg model: macro F1 {cv_score(veg_results, indian_card['veg']['model']):.2f} in "
        "cross-validation, no better than a plain meat/fish/egg keyword rule "
        f"({cv_score(veg_results, 'Keyword rule (baseline)'):.2f}): the gap is within noise. "
        "Eggs count as non-veg."
    )

with st.container(key="why_card"):
    st.markdown("##### :material/psychology: Why this prediction?")
    region_why, veg_why = st.columns(2)
    with region_why:
        st.markdown(f"**Region: {best_region}**")
        st.markdown(region_reasons(explain(region_model, ingredients, best_region), best_region))
        st.caption(
            "Weights are the region model's coefficients for your ingredients. It adds them up "
            "for every region and picks the largest total."
        )
    with veg_why:
        veg_target = "vegetarian" if is_veg else "non vegetarian"
        st.markdown(f"**{'Vegetarian' if is_veg else 'Non-vegetarian'}**")
        st.markdown(veg_reasons(explain(veg_model, ingredients, veg_target), meat))
        st.caption(
            "Importance is the forest's feature importance. Points: how the probability "
            "changes when that ingredient is left out."
        )

st.divider()
st.caption(
    "Cuisine data: Microsoft ML-For-Beginners (MIT). The region and veg models were trained "
    "locally on Indian Food 101 by Neha Prabhavalkar on Kaggle (Data files © Original "
    "Authors); the dataset is not redistributed, and the app ships only the trained models."
)
