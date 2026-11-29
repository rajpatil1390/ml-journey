"""Pumpkin Price Predictor: Streamlit app for module 02 (Regression).

Two tabs, each backed by a model trained with `python -m src.train`:

- Price predictor: polynomial regression on date, variety, city and package (US$ per bushel).
- Color classifier: logistic regression that estimates the chance a pumpkin is white.

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 02-regression/app.py
"""

from pathlib import Path

import joblib
import sklearn
import streamlit as st

from src.data import color_input_frame, day_to_date, price_input_frame

MODULE_DIR = Path(__file__).resolve().parent
PRICE_MODEL_PATH = MODULE_DIR / "models" / "price_model.joblib"
COLOR_MODEL_PATH = MODULE_DIR / "models" / "color_model.joblib"
TRAIN_HINT = "Train it with `cd 02-regression` and `python -m src.train`."

# Widget labels for the dataset's column names.
LABELS = {
    "Variety": "Variety",
    "City": "City",
    "City Name": "City",
    "Package": "Package",
    "Origin": "Grown in",
    "Item Size": "Size",
}


@st.cache_resource
def load_bundle(path: Path) -> dict:
    """Load a saved model bundle (pipeline plus metadata) once per server process."""
    return joblib.load(path)


def warn_if_version_differs(bundle: dict) -> None:
    """A pickled model can misbehave under a different scikit-learn version than it was trained with."""
    if bundle["sklearn_version"] != sklearn.__version__:
        st.warning(
            f"This model was trained with scikit-learn {bundle['sklearn_version']}, but "
            f"{sklearn.__version__} is installed. Retrain it or pin the training version.",
            title="Version mismatch",
        )


st.set_page_config(page_title="Pumpkin Price Predictor", page_icon="🎃", layout="centered")
st.title("🎃 Pumpkin Price Predictor")
st.caption("ML Journey · Module 02: Regression · data: USDA terminal market reports, 2016–2017")

price_tab, color_tab = st.tabs(["Price predictor", "Color classifier"])

with price_tab:
    if not PRICE_MODEL_PATH.exists():
        st.info(f"No price model yet. {TRAIN_HINT}", title="Model missing")
    else:
        price = load_bundle(PRICE_MODEL_PATH)
        warn_if_version_differs(price)
        st.markdown("Estimate the wholesale price of a bushel of pumpkins.")

        first_day, last_day = (day_to_date(day) for day in price["season"])
        sale_date = st.date_input(
            "Sale date",
            value=day_to_date(275),  # 1 October, peak pumpkin season
            min_value=first_day,
            max_value=last_day,
            format="DD/MM/YYYY",
            help="The model learned from reports between late August and mid December, so dates "
            "are limited to that season. Only the day of the year matters, not the year.",
            key="price_date",
        )
        choices = {}
        defaults = dict(zip(price["categorical"], price["default_choices"], strict=True))
        for column in price["categorical"]:
            options = price["options"][column]
            key = f"price_{column.lower()}"
            if len(options) <= 5:
                choices[column] = st.segmented_control(
                    LABELS[column], options, default=defaults[column], required=True, key=key
                )
            else:
                choices[column] = st.selectbox(
                    LABELS[column], options, index=options.index(defaults[column]), key=key
                )

        row = price_input_frame(sale_date, choices)
        predicted = float(price["model"].predict(row[price["numeric"] + price["categorical"]])[0])
        metrics = price["test_metrics"]
        with st.container(border=True):
            st.metric(
                "Predicted price per bushel",
                f"US$ {max(predicted, 0):,.2f}",
                help="A prediction below zero is shown as 0: that combination is far from the training data.",
            )
            st.caption(
                f"Typical error on held-out reports: ±US$ {metrics['MAE']:.2f} (MAE), "
                f"RMSE US$ {metrics['RMSE']:.2f}, R² {metrics['R2']:.2f}."
            )
        combination = tuple(choices[column] for column in price["categorical"])
        if combination not in set(price["seen_combinations"]):
            st.info(
                "No report in the data sells this variety in this package in this city, so the model "
                "is combining what it learned about each one separately. Treat the price as a rough guess.",
                title="Unseen combination",
            )
        with st.expander("About this model"):
            st.markdown(
                f"**{price['name']}**, refitted on all {price['rows']} bushel-sized reports. "
                "Variety, city and package are one-hot encoded, and the polynomial terms let the model "
                "learn combinations such as a variety's price in one city. It was chosen over nine other "
                "models by 5-fold cross-validation; the scores above come from a 20% test split."
            )

with color_tab:
    if not COLOR_MODEL_PATH.exists():
        st.info(f"No color classifier yet. {TRAIN_HINT}", title="Model missing")
    else:
        color = load_bundle(COLOR_MODEL_PATH)
        warn_if_version_differs(color)
        st.markdown("Guess whether a pumpkin in a market report is white (a ghost pumpkin) or orange.")

        options = color["options"]
        choices = {
            "Variety": st.selectbox(LABELS["Variety"], options["Variety"], key="color_variety"),
            "City Name": st.selectbox(LABELS["City Name"], options["City Name"], key="color_city"),
            "Package": st.selectbox(LABELS["Package"], options["Package"], key="color_package"),
            "Origin": st.selectbox(LABELS["Origin"], options["Origin"], key="color_origin"),
            "Item Size": st.select_slider(
                LABELS["Item Size"], options["Item Size"], value=options["Item Size"][1], key="color_size"
            ),
        }

        white = float(color["model"].predict_proba(color_input_frame(choices))[0, 1])
        verdict = "White (ghost) pumpkin" if white >= 0.5 else "Orange pumpkin"
        metrics = color["test_metrics"]
        with st.container(border=True):
            st.metric("Chance it's white", f"{white:.0%}")
            st.markdown(f"**{verdict}** (threshold 50%)")
            st.caption(
                f"On held-out reports: accuracy {metrics['accuracy']:.1%}, ROC AUC {metrics['roc_auc']:.3f}. "
                f"It finds {metrics['recall_white']:.0%} of white pumpkins, and "
                f"{metrics['precision_white']:.0%} of its white calls are right."
            )
        with st.expander("About this model"):
            st.markdown(
                f"Logistic regression refitted on all {color['rows']} reports that have every field. "
                "Size is encoded in order (small to extra jumbo); the other fields are one-hot encoded. "
                "Variety is the strongest clue: Howden white type is always white, Howden type never is."
            )
