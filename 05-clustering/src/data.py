"""Load the two song datasets of module 05.

- Lesson track: `data/nigerian-songs.csv`, copied unchanged from ML-For-Beginners 5-Clustering.
- India track: `data/lata_mangeshkar_songs.csv`, from the Kaggle dataset "Lata Mangeshkar Songs on
  Spotify" by Rahil Parikh (CC0: Public Domain), with its Lyrics column removed (see
  `strip_lyrics` and the module README).

Both files hold Spotify "audio features": numbers that Spotify's own models compute from the
recording, such as energy (0 to 1), valence (0 to 1, how happy a song sounds) and tempo (beats per
minute).

Rebuild the committed Lata file from a fresh Kaggle download (run inside `05-clustering/`):

    python -m src.data
"""

from pathlib import Path

import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = MODULE_DIR / "data"
NIGERIAN_CSV = DATA_DIR / "nigerian-songs.csv"
LATA_CSV = DATA_DIR / "lata_mangeshkar_songs.csv"
# The Kaggle download, lyrics included. data/raw/ is git-ignored (root .gitignore).
LATA_RAW_CSV = DATA_DIR / "raw" / "lata_mangeshkar_songs.csv"

# Kaggle column -> our name. "Accousticness" and "Liveliness" are the file's own spellings.
LATA_COLUMNS = {
    "ID": "track_id",
    "Name": "name",
    "Album": "album",
    "Release Date": "release_date",
    "Length (ms)": "length_ms",
    "Accousticness": "acousticness",
    "Danceability": "danceability",
    "Energy": "energy",
    "Instrumentalness": "instrumentalness",
    "Valence": "valence",
    "Liveliness": "liveness",
    "Loudness": "loudness",
    "Speechiness": "speechiness",
    "Tempo": "tempo",
    "Time Signature": "time_signature",
    "Popularity": "popularity",
}
LYRICS_COLUMN = "Lyrics"

# "Release Date" is the date of the Spotify album, not of the song. Up to the mid-1980s it matches
# the film's year; from 1990 on almost every row is a compilation or re-issue of an older song
# ("Lag Ja Gale" from 1964 is dated 2018). So those rows share one bucket instead of a decade.
REISSUE_YEAR = 1990
REISSUE_ERA = "1990+ (mostly re-issues)"
ERAS = ["1950s", "1960s", "1970s", "1980s", REISSUE_ERA]

SPOTIFY_TRACK_URL = "https://open.spotify.com/track/{}"


def load_nigerian(path: Path | str = NIGERIAN_CSV) -> pd.DataFrame:
    """The lesson's 530 Nigerian songs, exactly as the CSV has them."""
    return pd.read_csv(path)


def era_of(year: int) -> str:
    """Decade label such as "1960s", or the re-issue bucket for years from 1990 on."""
    if year >= REISSUE_YEAR:
        return REISSUE_ERA
    return f"{year // 10 * 10}s"


def load_lata(path: Path | str = LATA_CSV) -> pd.DataFrame:
    """The 176 Lata Mangeshkar songs with tidy column names and a few derived columns.

    Works on the committed file and on the raw Kaggle download alike: lyrics are dropped if present.
    Added columns: `year`, `era` (see `era_of`), `minutes` and `spotify_url`.
    """
    raw = pd.read_csv(path)
    missing = [column for column in LATA_COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"{path} is missing the columns {missing}")
    songs = raw.drop(columns=[LYRICS_COLUMN], errors="ignore").rename(columns=LATA_COLUMNS)
    songs["release_date"] = pd.to_datetime(songs["release_date"], format="%d-%m-%Y")
    songs["year"] = songs["release_date"].dt.year
    songs["era"] = pd.Categorical(songs["year"].map(era_of), categories=ERAS, ordered=True)
    songs["minutes"] = (songs["length_ms"] / 60_000).round(2)
    songs["spotify_url"] = songs["track_id"].map(SPOTIFY_TRACK_URL.format)
    return songs


def strip_lyrics(raw_path: Path | str = LATA_RAW_CSV, out_path: Path | str = LATA_CSV) -> Path:
    """Write a copy of the Kaggle CSV without its Lyrics column; every other column is unchanged.

    The dataset is CC0, but song lyrics belong to their writers and music labels, and a CC0 label
    on Kaggle can't give them away. Clustering uses only the audio features, so we leave lyrics out.
    """
    raw = pd.read_csv(raw_path)
    out_path = Path(out_path)
    raw.drop(columns=[LYRICS_COLUMN], errors="ignore").to_csv(
        out_path, index=False, lineterminator="\n"
    )
    return out_path


if __name__ == "__main__":
    written = strip_lyrics()
    print(f"Wrote {written.relative_to(MODULE_DIR)} ({len(pd.read_csv(written))} songs, no lyrics)")
