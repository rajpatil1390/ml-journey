"""Fasal Salah: crop recommender for Indian farmers (Streamlit app for module 03, Web App).

Move the sliders for soil nutrients, pH and weather; a random forest trained in
notebooks/02_crop_model.ipynb returns the three best-suited crops, in English and Hindi.

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 03-web-app/app.py
"""

from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st

from src.crops import CROPS, EXAMPLE_FIELDS, FEATURES, top_k
from src.model import load_artifacts

MODELS_DIR = Path(__file__).resolve().parent / "models"
MEDALS = ["🥇", "🥈", "🥉"]
SOIL = ["N", "P", "K", "ph"]
WEATHER = ["temperature", "humidity", "rainfall"]
FEATURE_BY_NAME = {feature.name: feature for feature in FEATURES}


@st.cache_resource
def load_model(models_dir: Path):
    """Load (model, label encoder, model card) once per server process."""
    return load_artifacts(models_dir)


def apply_example() -> None:
    """Copy the chosen example field into the sliders."""
    name = st.session_state.example
    if name:
        st.session_state.update(EXAMPLE_FIELDS[name])


def clear_example() -> None:
    """A slider moved by hand no longer matches the example, so unselect it."""
    st.session_state.example = None


def percent(probability: float) -> str:
    return "<1%" if probability < 0.005 else f"{probability:.0%}"


st.set_page_config(page_title="Fasal Salah · Crop Recommender", page_icon="🌾", layout="centered")
st.title("🌾 Fasal Salah", anchor=False)
st.markdown("#### :orange[फ़सल सलाह] · crop recommender for Indian farmers")
st.caption(
    "ML Journey · Module 03: Web App · Enter your field's soil test values and typical weather; "
    "the model suggests the three crops that suit them best."
)

if not (MODELS_DIR / "crop_model.joblib").exists():
    st.info(
        "Run `notebooks/02_crop_model.ipynb` to train the model and save it to `models/`.",
        title="Model missing",
    )
    st.stop()

model, encoder, card = load_model(MODELS_DIR)
if card["sklearn_version"] != sklearn.__version__:
    st.warning(
        f"The model was trained with scikit-learn {card['sklearn_version']}, but "
        f"{sklearn.__version__} is installed. Retrain it or pin the training version.",
        title="Version mismatch",
    )

# Session State holds the slider values, so the example buttons can set them.
for feature in FEATURES:
    st.session_state.setdefault(feature.name, feature.default)

st.pills(
    "Start from an example field",
    list(EXAMPLE_FIELDS),
    key="example",
    on_change=apply_example,
    help="Each example uses the typical values of one crop in the dataset.",
)

soil_column, weather_column = st.columns(2)
for column, title, names in [
    (soil_column, ":material/landscape: Soil", SOIL),
    (weather_column, ":material/partly_cloudy_day: Weather", WEATHER),
]:
    with column.container(border=True, height="stretch"):
        st.markdown(f"**{title}**")
        for name in names:
            feature = FEATURE_BY_NAME[name]
            st.slider(
                f"{feature.label} ({feature.unit})" if feature.unit else feature.label,
                min_value=feature.min,
                max_value=feature.max,
                step=feature.step,
                format="%.1f" if isinstance(feature.step, float) else None,
                key=feature.name,
                help=feature.help,
                on_change=clear_example,
            )

values = {feature.name: st.session_state[feature.name] for feature in FEATURES}
best = top_k(model, encoder, values, k=len(CROPS))
top3 = best[:3]

st.subheader("Top 3 crops for your field", anchor=False)
for column, medal, crop in zip(st.columns(3), MEDALS, top3, strict=True):
    with column.container(border=True, height="stretch"):
        st.markdown(f"{medal} **{crop['english']}**")
        st.markdown(f"### :orange[{crop['hindi']}]")
        st.metric("Model probability", percent(crop["probability"]))
        st.progress(crop["probability"])
        st.badge(f"{crop['group']} · {crop['group_hindi']}", color="green")

leader = top3[0]
if leader["probability"] >= 0.6:
    st.success(
        f"{leader['name']} is a clear match for these conditions.", icon=":material/check_circle:"
    )
else:
    st.info(
        "No crop is a clear match: these conditions fall between crops in the training data, so "
        "treat the ranking as a rough hint.",
        title="Uncertain recommendation",
    )

with st.expander("All 22 crops"):
    chart_data = pd.DataFrame(
        {
            "Crop": [crop["name"] for crop in best],
            "Probability (%)": [round(100 * crop["probability"], 1) for crop in best],
        }
    )
    st.bar_chart(
        chart_data,
        x="Crop",
        y="Probability (%)",
        horizontal=True,
        sort="-Probability (%)",
        color="#FF9933",
        alt="Model probability for each of the 22 crops, highest first",
    )

with st.expander("About the model and its limits"):
    cv = next(row for row in card["cv"] if row["Model"] == card["model"])
    st.markdown(
        f"**{card['model']}** trained on {card['rows']:,} fields covering 22 crops, chosen over "
        "logistic regression and KNN by 5-fold cross-validation "
        f"(CV accuracy {cv['CV accuracy']:.1%}). On {card['test']['rows']} held-out fields it was "
        f"right {card['test']['accuracy']:.1%} of the time.\n\n"
        f"The probability is the share of the forest's {getattr(model, 'n_estimators', 'many')} "
        "trees that vote for each crop.\n\n"
        "**Limits:** the dataset is small, perfectly balanced (100 fields per crop) and assembled "
        "from public Indian rainfall, climate and fertiliser data rather than measured field by "
        "field, so real farms will be messier than these scores suggest. It ignores season, "
        "irrigation, market prices and local practice. Use it to learn and explore, not as "
        "agronomic advice: check with your Soil Health Card and local Krishi Vigyan Kendra."
    )
    st.caption(
        "Data: [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/"
        "crop-recommendation-dataset/data) by Atharva Ingle (Apache 2.0)."
    )
