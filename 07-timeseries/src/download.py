"""Download the Grid-India (POSOCO) daily data and build the committed 2017-2021 slice.

Source: Grid-India's Daily Power Supply Position reports, collated into one CSV by Robbie
Andrew ("Indian Energy and Emissions Data", https://robbieandrew.github.io/india/). The page
states no licence; it gives a suggested citation, which the README follows.

Run inside 07-timeseries/:

    python -m src.download

It saves the full download to data/raw/POSOCO_data.csv (git-ignored, about 4 MB) and writes
data/india_energy_met_2017_2021.csv with three columns: date, state, energy_met_mu.
"""

import urllib.request
from pathlib import Path

import pandas as pd

from src.data import INDIA_CSV, NATIONAL, RAW_DIR, STATES

SOURCE_URL = "https://robbieandrew.github.io/india/data/POSOCO_data.csv"
RAW_CSV = RAW_DIR / "POSOCO_data.csv"
START, END = "2017-01-01", "2021-12-31"


def download(url: str = SOURCE_URL, dest: Path = RAW_CSV, overwrite: bool = False) -> Path:
    """Save the source CSV to ``dest`` (skipped when it already exists)."""
    if dest.exists() and not overwrite:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        dest.write_bytes(response.read())
    return dest


def build_slice(raw: Path = RAW_CSV, out: Path | None = INDIA_CSV, start: str = START,
                end: str = END) -> pd.DataFrame:
    """Keep date, state and energy met (MU) for our 34 states plus All India.

    The source names each column "<state>: EnergyMet" (in GWh, which equals MU). Days a state
    has no value are left out of the slice, so the slice never invents a number.
    """
    source = pd.read_csv(raw)
    source["date"] = pd.to_datetime(source["yyyymmdd"].astype(str), format="%Y%m%d")
    source = source[(source["date"] >= start) & (source["date"] <= end)]
    columns = {f"{code}: EnergyMet": name for name, (code, _) in STATES.items()}
    columns["India: EnergyMet"] = NATIONAL
    wide = source.set_index("date")[list(columns)].rename(columns=columns)
    long = (
        wide.reset_index()
        .melt(id_vars="date", var_name="state", value_name="energy_met_mu")
        .dropna(subset=["energy_met_mu"])
        .sort_values(["date", "state"], kind="stable")
        .reset_index(drop=True)
    )
    if out is not None:
        long.to_csv(out, index=False, date_format="%Y-%m-%d")
    return long


if __name__ == "__main__":
    path = download()
    print(f"downloaded {path} ({path.stat().st_size / 1e6:.1f} MB)")
    sliced = build_slice()
    print(f"wrote {INDIA_CSV.name}: {len(sliced)} rows, {sliced['state'].nunique()} series, "
          f"{sliced['date'].min():%Y-%m-%d} to {sliced['date'].max():%Y-%m-%d}")
