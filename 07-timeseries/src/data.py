"""Load and reshape the three datasets of this module.

- ``energy.csv``: hourly electricity load used by the ML-For-Beginners lessons (lesson track).
- ``india_energy_met_2017_2021.csv``: daily energy met (MU) per Indian state, 2017-2021, from
  Grid-India's daily Power Supply Position reports (India track). Built by ``src/download.py``.
- ``long_data_.csv``: the Kaggle file we looked at first. Its dates turned out to be shuffled,
  so it is only used to show that problem (see ``match_to_reference``).

"Energy met" is the electricity a state actually received in a day, in MU (million units).
One unit is one kWh, so 1 MU = 1 GWh.
"""

from pathlib import Path

import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
ENERGY_CSV = DATA_DIR / "energy.csv"
INDIA_CSV = DATA_DIR / "india_energy_met_2017_2021.csv"
KAGGLE_CSV = DATA_DIR / "long_data_.csv"

NATIONAL = "All India"

# Display name -> (column prefix in the Grid-India data, grid region).
# The five regional grids: NR north, WR west, SR south, ER east, NER north-east.
STATES = {
    "Punjab": ("Punjab", "NR"),
    "Haryana": ("Haryana", "NR"),
    "Rajasthan": ("Rajasthan", "NR"),
    "Delhi": ("Delhi", "NR"),
    "Uttar Pradesh": ("UP", "NR"),
    "Uttarakhand": ("Uttarakhand", "NR"),
    "Himachal Pradesh": ("HP", "NR"),
    "Jammu & Kashmir and Ladakh": ("J&K(UT) & Ladakh(UT)", "NR"),
    "Chandigarh": ("Chandigarh", "NR"),
    "Chhattisgarh": ("Chhattisgarh", "WR"),
    "Gujarat": ("Gujarat", "WR"),
    "Madhya Pradesh": ("MP", "WR"),
    "Maharashtra": ("Maharashtra", "WR"),
    "Goa": ("Goa", "WR"),
    "Daman & Diu": ("DD", "WR"),
    "Dadra & Nagar Haveli": ("DNH", "WR"),
    "Andhra Pradesh": ("Andhra Pradesh", "SR"),
    "Telangana": ("Telangana", "SR"),
    "Karnataka": ("Karnataka", "SR"),
    "Kerala": ("Kerala", "SR"),
    "Tamil Nadu": ("Tamil Nadu", "SR"),
    "Puducherry": ("Puducherry", "SR"),
    "Bihar": ("Bihar", "ER"),
    "Jharkhand": ("Jharkhand", "ER"),
    "Odisha": ("Odisha", "ER"),
    "West Bengal": ("West Bengal", "ER"),
    "Sikkim": ("Sikkim", "ER"),
    "Arunachal Pradesh": ("Arunachal Pradesh", "NER"),
    "Assam": ("Assam", "NER"),
    "Manipur": ("Manipur", "NER"),
    "Meghalaya": ("Meghalaya", "NER"),
    "Mizoram": ("Mizoram", "NER"),
    "Nagaland": ("Nagaland", "NER"),
    "Tripura": ("Tripura", "NER"),
}
STATE_NAMES = list(STATES)
REGION_NAMES = {"NR": "North", "WR": "West", "SR": "South", "ER": "East", "NER": "North-East"}

# The Kaggle file's short names, mapped to ours.
KAGGLE_NAMES = {
    "UP": "Uttar Pradesh",
    "HP": "Himachal Pradesh",
    "MP": "Madhya Pradesh",
    "J&K": "Jammu & Kashmir and Ladakh",
    "Pondy": "Puducherry",
    "DNH": "Dadra & Nagar Haveli",
}


def region_of(state: str) -> str:
    """Grid region name of a state, e.g. "North" for Punjab."""
    return REGION_NAMES[STATES[state][1]]


# ---------------------------------------------------------------- lesson track


def load_energy(path: Path = ENERGY_CSV) -> pd.DataFrame:
    """Hourly load and temperature (2012-2014), indexed by timestamp with an hourly frequency.

    Reindexing to every hour would reveal missing hours as NaN (there are none).
    """
    energy = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    full = pd.date_range(energy.index.min(), energy.index.max(), freq="h")
    return energy.reindex(full).rename_axis("timestamp")


# ------------------------------------------------------------------ India track


def load_india(path: Path = INDIA_CSV) -> pd.DataFrame:
    """The committed slice in long format: one row per date and state (columns
    date, state, energy_met_mu). ``All India`` is the report's own national total."""
    return pd.read_csv(path, parse_dates=["date"])


def to_wide(long: pd.DataFrame) -> pd.DataFrame:
    """One column per state (plus All India), one row per calendar day, gaps filled.

    A value of 0 or below is a reporting error (a state never uses nothing), so it becomes
    missing. Missing days are filled by straight-line interpolation in time. Use
    ``gap_report`` to see how many values were filled.
    """
    wide = long.pivot(index="date", columns="state", values="energy_met_mu")
    days = pd.date_range(wide.index.min(), wide.index.max(), freq="D", name="date")
    wide = wide.reindex(days).where(lambda frame: frame > 0)
    wide = wide.interpolate(method="time", limit_direction="both")
    order = [NATIONAL] + [name for name in STATE_NAMES if name in wide.columns]
    return wide[order]


def gap_report(long: pd.DataFrame) -> pd.Series:
    """How many daily values per state ``to_wide`` has to fill (missing, zero or negative)."""
    wide = long.pivot(index="date", columns="state", values="energy_met_mu")
    days = pd.date_range(wide.index.min(), wide.index.max(), freq="D")
    wide = wide.reindex(days)
    filled = (wide.isna() | (wide <= 0)).sum()
    return filled[filled > 0].sort_values(ascending=False)


# --------------------------------------------------------- Kaggle investigation


def load_kaggle(path: Path = KAGGLE_CSV) -> pd.DataFrame:
    """The Kaggle file as published, with its date labels parsed day-first (dd/mm/yyyy)."""
    kaggle = pd.read_csv(path)
    kaggle["label"] = pd.to_datetime(kaggle["Dates"], format="%d/%m/%Y %H:%M:%S")
    kaggle["state"] = kaggle["States"].replace(KAGGLE_NAMES)
    return kaggle


def kaggle_days(kaggle: pd.DataFrame) -> pd.DataFrame:
    """One row per day of the Kaggle file, in file order, one column per state.

    The file lists 33 states for one date, then the next date, and so on, so the n-th block of
    33 rows is the n-th day. We keep the file order because some date labels repeat.
    """
    per_day = kaggle["States"].nunique()
    block = np.arange(len(kaggle)) // per_day
    wide = kaggle.assign(block=block).pivot(index="block", columns="state", values="Usage")
    wide.insert(0, "label", kaggle.groupby(block)["label"].first())
    return wide


def match_to_reference(days: pd.DataFrame, reference: pd.DataFrame) -> pd.DataFrame:
    """Find the real date of every Kaggle day by matching its 33 state values to Grid-India.

    For each Kaggle day and each reference day we take the median, over states, of the
    absolute difference in MU. Identical days give 0. The best-matching reference day is the
    true date. Returns one row per Kaggle day: its label, the true date and the difference.
    """
    states = [name for name in days.columns if name != "label"]
    ref = reference[states].dropna()
    ref_values = ref.to_numpy()
    best, gap = [], []
    for values in days[states].to_numpy():
        median = np.median(np.abs(ref_values - values), axis=1)
        position = int(median.argmin())
        best.append(ref.index[position])
        gap.append(float(median[position]))
    return pd.DataFrame(
        {"label": days["label"].to_numpy(), "true_date": best, "median_abs_diff_mu": gap},
        index=days.index,
    )


def weekly_blocks(matched: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive Kaggle days whose true dates are consecutive into blocks.

    Returns one row per block: its first label, its true first and last date and its length.
    """
    step = matched["true_date"].diff().dt.days
    block = (step != 1).cumsum()
    blocks = matched.groupby(block).agg(
        first_label=("label", "first"),
        true_start=("true_date", "first"),
        true_end=("true_date", "last"),
        days=("true_date", "size"),
    )
    return blocks.reset_index(drop=True)
