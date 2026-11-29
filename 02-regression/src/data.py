"""Load and clean the US pumpkin market data used in the 2-Regression lessons."""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = MODULE_DIR / "data" / "US-pumpkins.csv"
MODELS_DIR = MODULE_DIR / "models"

# Item sizes from smallest to largest, so an ordinal encoder can keep their order.
ITEM_SIZES = ["sml", "med", "med-lge", "lge", "xlge", "jbo", "exjbo"]

# Columns used to predict pumpkin color (lesson 4).
COLOR_FEATURES = ["City Name", "Package", "Variety", "Origin", "Item Size"]


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the raw CSV as published by the USDA (empty cells become NaN)."""
    return pd.read_csv(path)


def bushel_price(price: pd.Series, package: pd.Series) -> pd.Series:
    """Turn a price per package into a price per bushel.

    A "1 1/9 bushel" carton holds more than one bushel, so its price is divided by 1.111;
    a "1/2 bushel" carton holds half, so its price is doubled. Whole bushels stay as they are.
    """
    per_bushel = price.copy()
    one_and_a_ninth = package.str.contains("1 1/9", regex=False)
    half = package.str.contains("1/2", regex=False)
    per_bushel[one_and_a_ninth] = price[one_and_a_ninth] / (1 + 1 / 9)
    per_bushel[half] = price[half] / (1 / 2)
    return per_bushel


def clean_price_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Lesson 2 cleaning: keep bushel packages and compute one average price per bushel.

    Returns one row per report with Month, DayOfYear, Variety, City, Package, the low and
    high price, and the target column Price (US dollars per bushel). Rows with gaps are dropped.
    """
    bushels = raw[raw["Package"].str.contains("bushel", regex=False)]
    sold_on = pd.to_datetime(bushels["Date"], format="%m/%d/%y")
    average = (bushels["Low Price"] + bushels["High Price"]) / 2
    clean = pd.DataFrame(
        {
            "Month": sold_on.dt.month,
            "DayOfYear": sold_on.dt.day_of_year,
            "Variety": bushels["Variety"],
            "City": bushels["City Name"],
            "Package": bushels["Package"],
            "Low Price": bushels["Low Price"],
            "High Price": bushels["High Price"],
            "Price": bushel_price(average, bushels["Package"]),
        }
    )
    return clean.dropna().reset_index(drop=True)


def clean_color_data(raw: pd.DataFrame) -> pd.DataFrame:
    """Lesson 4 cleaning: the five feature columns plus Color, without rows that have gaps.

    Only ORANGE and WHITE are kept. STRIPED has 12 rows in the raw file and none survive
    dropping gaps, so the filter just makes the binary question explicit.
    """
    pumpkins = raw.loc[:, [*COLOR_FEATURES, "Color"]].dropna()
    pumpkins = pumpkins[pumpkins["Color"].isin(["ORANGE", "WHITE"])]
    return pumpkins.reset_index(drop=True)


def day_to_date(day_of_year: int, year: int = 2016) -> date:
    """Calendar date of a day-of-year number (1 = 1 January); 2016 is the year most reports are from."""
    return date(year, 1, 1) + timedelta(days=day_of_year - 1)


def price_input_frame(sale_date: date, choices: dict[str, str]) -> pd.DataFrame:
    """One-row frame in the same shape as clean_price_data, for predicting a single price."""
    sold_on = pd.Timestamp(sale_date)
    return pd.DataFrame([{"Month": sold_on.month, "DayOfYear": sold_on.day_of_year, **choices}])


def color_input_frame(choices: dict[str, str]) -> pd.DataFrame:
    """One-row frame with the COLOR_FEATURES columns, for classifying a single pumpkin."""
    return pd.DataFrame([{column: choices[column] for column in COLOR_FEATURES}])
