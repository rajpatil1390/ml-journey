"""Crop recommendation data: features, input ranges, crop names (English + Hindi) and top-k.

Shared by notebooks/02_crop_model.ipynb, the Streamlit app (app.py) and the Flask app
(flask_app/app.py), so all three describe the inputs and the crops the same way.
"""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = MODULE_DIR / "data" / "Crop_recommendation.csv"
TARGET = "label"


@dataclass(frozen=True)
class Feature:
    """One model input, with the range and default the apps offer for it."""

    name: str  # column name in the CSV
    label: str  # human-readable name
    unit: str
    min: float
    max: float
    default: float
    step: float
    help: str


# Ranges stay inside what the dataset covers (min/max rounded outwards), so the model is never
# asked about soils or weather it has not seen. Defaults describe a wet kharif paddy field.
FEATURES: list[Feature] = [
    Feature(
        "N", "Nitrogen (N)", "", 0, 140, 80, 1,
        "Soil nitrogen as recorded in the dataset (0-140). Pulses fix their own nitrogen and need "
        "little; cotton, coffee, banana and rice need a lot.",
    ),
    Feature(
        "P", "Phosphorus (P)", "", 5, 145, 45, 1,
        "Soil phosphorus as recorded in the dataset (5-145). Apple and grapes stand out with very "
        "high values.",
    ),
    Feature(
        "K", "Potassium (K)", "", 5, 205, 40, 1,
        "Soil potassium as recorded in the dataset (5-205). Apple and grapes again need the most.",
    ),
    Feature(
        "temperature", "Temperature", "°C", 8.0, 44.0, 24.0, 0.5,
        "Average temperature over the growing season: from cool north-Indian rabi winters "
        "(around 10 °C) to hot pre-monsoon summers (above 40 °C).",
    ),
    Feature(
        "humidity", "Relative humidity", "%", 14, 100, 82, 1,
        "Average relative humidity: dry Rajasthan or Deccan winters sit near 15-30%, coastal and "
        "monsoon conditions near 80-95%.",
    ),
    Feature(
        "ph", "Soil pH", "", 3.5, 10.0, 6.5, 0.1,
        "Most Indian farm soils lie between 5.5 (acidic, e.g. Kerala or the north-east) and 8.5 "
        "(alkaline, e.g. parts of Punjab or Rajasthan). 7 is neutral.",
    ),
    Feature(
        "rainfall", "Rainfall", "mm", 20, 300, 230, 5,
        "Rainfall in mm as recorded in the dataset (20-300 mm). The dataset does not state the "
        "period, so compare fields with each other rather than with annual totals.",
    ),
]
FEATURE_NAMES = [feature.name for feature in FEATURES]


@dataclass(frozen=True)
class Crop:
    english: str
    hindi: str
    group: str  # crop group in English
    group_hindi: str


# The 22 labels in the dataset, with names an Indian farmer would recognise.
CROPS: dict[str, Crop] = {
    "rice": Crop("Rice", "चावल (धान)", "Cereal", "अनाज"),
    "maize": Crop("Maize", "मक्का", "Cereal", "अनाज"),
    "chickpea": Crop("Chickpea", "चना", "Pulse", "दलहन"),
    "kidneybeans": Crop("Kidney beans", "राजमा", "Pulse", "दलहन"),
    "pigeonpeas": Crop("Pigeon pea", "अरहर (तूर)", "Pulse", "दलहन"),
    "mothbeans": Crop("Moth bean", "मोठ", "Pulse", "दलहन"),
    "mungbean": Crop("Mung bean", "मूंग", "Pulse", "दलहन"),
    "blackgram": Crop("Black gram", "उड़द", "Pulse", "दलहन"),
    "lentil": Crop("Lentil", "मसूर", "Pulse", "दलहन"),
    "pomegranate": Crop("Pomegranate", "अनार", "Fruit", "फल"),
    "banana": Crop("Banana", "केला", "Fruit", "फल"),
    "mango": Crop("Mango", "आम", "Fruit", "फल"),
    "grapes": Crop("Grapes", "अंगूर", "Fruit", "फल"),
    "watermelon": Crop("Watermelon", "तरबूज", "Fruit", "फल"),
    "muskmelon": Crop("Muskmelon", "खरबूजा", "Fruit", "फल"),
    "apple": Crop("Apple", "सेब", "Fruit", "फल"),
    "orange": Crop("Orange", "संतरा", "Fruit", "फल"),
    "papaya": Crop("Papaya", "पपीता", "Fruit", "फल"),
    "coconut": Crop("Coconut", "नारियल", "Plantation", "बागान फसल"),
    "coffee": Crop("Coffee", "कॉफ़ी", "Plantation", "बागान फसल"),
    "cotton": Crop("Cotton", "कपास", "Fibre", "रेशा फसल"),
    "jute": Crop("Jute", "जूट (पटसन)", "Fibre", "रेशा फसल"),
}

# Example fields for the apps: the dataset's median values for one crop, rounded.
EXAMPLE_FIELDS: dict[str, dict[str, float]] = {
    "Wet kharif paddy field": {
        "N": 80, "P": 47, "K": 40, "temperature": 23.5, "humidity": 82, "ph": 6.4, "rainfall": 235,
    },
    "Dry rabi field": {
        "N": 39, "P": 68, "K": 79, "temperature": 19.0, "humidity": 17, "ph": 7.4, "rainfall": 80,
    },
    "Black cotton soil": {
        "N": 117, "P": 46, "K": 19, "temperature": 24.0, "humidity": 80, "ph": 6.8, "rainfall": 80,
    },
    "Hill coffee estate": {
        "N": 103, "P": 29, "K": 30, "temperature": 25.5, "humidity": 58, "ph": 6.8, "rainfall": 160,
    },
}


def load_crop_data(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the Kaggle crop recommendation CSV: 7 numeric features and the crop label."""
    return pd.read_csv(path)


def display_name(label: str) -> str:
    """'rice' -> 'Rice / चावल (धान)'."""
    crop = CROPS[label]
    return f"{crop.english} / {crop.hindi}"


def validate_inputs(values: dict[str, float]) -> list[str]:
    """Return a readable error for every missing or out-of-range input (empty list means valid)."""
    errors = []
    for feature in FEATURES:
        value = values.get(feature.name)
        if value is None:
            errors.append(f"{feature.label} is missing.")
        elif not feature.min <= value <= feature.max:
            errors.append(f"{feature.label} must be between {feature.min:g} and {feature.max:g}.")
    return errors


def input_frame(values: dict[str, float]) -> pd.DataFrame:
    """One-row DataFrame with the columns in training order, ready for model.predict_proba."""
    return pd.DataFrame([[float(values[name]) for name in FEATURE_NAMES]], columns=FEATURE_NAMES)


def top_k(model, encoder, values: dict[str, float], k: int = 3) -> list[dict]:
    """The k most likely crops for one field, best first, with their predicted probabilities.

    `model` predicts encoded class numbers; `encoder` (a fitted LabelEncoder) turns them back
    into crop labels such as "rice".
    """
    probabilities = model.predict_proba(input_frame(values))[0]
    # Highest first; a stable sort breaks ties (often several crops at 0%) in alphabetical order.
    best = (-probabilities).argsort(kind="stable")[:k]
    labels = encoder.inverse_transform(model.classes_[best])
    results = []
    for label, index in zip(labels, best, strict=True):
        crop = CROPS[label]
        results.append(
            {
                "label": label,
                "english": crop.english,
                "hindi": crop.hindi,
                "group": crop.group,
                "group_hindi": crop.group_hindi,
                "name": display_name(label),
                "probability": float(probabilities[index]),
            }
        )
    return results
