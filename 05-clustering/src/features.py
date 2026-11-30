"""Which audio features we cluster on, and how we scale them.

**Why scale?** K-Means groups songs by distance. Tempo runs from about 70 to 200 beats per
minute, while energy and valence run from 0 to 1. Unscaled, a 10 BPM gap would count 10 times more
than the whole energy range, so the clusters would be about tempo only. `StandardScaler` turns
each feature into a z-score: (value - mean) / standard deviation. After that every feature has
mean 0 and standard deviation 1, and a step of 1 means "one typical spread away from average"
for every feature alike.
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# The five features that describe how a song *feels*. Left out on purpose:
# - loudness: correlates 0.74 with energy (it would count energy twice), and re-mastered
#   re-issues are louder than the originals, which is about the CD, not the song.
# - speechiness, instrumentalness, liveness: they describe the recording (dialogue, no vocals, a
#   live audience), not the mood, and a handful of extreme songs would get clusters of their own.
MOOD_FEATURES = ["danceability", "energy", "valence", "acousticness", "tempo"]

# The "find by mood" sliders in the app: the four features a listener can picture.
SLIDER_FEATURES = ["energy", "valence", "acousticness", "tempo"]

FEATURE_HELP = {
    "danceability": "how easy it is to dance to: steady beat and rhythm (0 to 1)",
    "energy": "intensity and activity: fast, loud and busy feels energetic (0 to 1)",
    "valence": "how positive it sounds: high is happy or cheerful, low is sad or tense (0 to 1)",
    "acousticness": "how sure Spotify is that the recording is acoustic (0 to 1)",
    "tempo": "estimated speed in beats per minute (BPM)",
}


def fit_scaler(songs: pd.DataFrame, features: list[str] = MOOD_FEATURES) -> StandardScaler:
    """Learn each feature's mean and standard deviation from the songs."""
    return StandardScaler().fit(songs[features])


def scale(songs: pd.DataFrame, scaler: StandardScaler) -> np.ndarray:
    """z-scores of the scaler's features, one row per song."""
    return scaler.transform(songs[list(scaler.feature_names_in_)])


def scale_values(values: dict[str, float], scaler: StandardScaler) -> pd.Series:
    """z-scores for a few features given by hand, e.g. the app's sliders.

    Uses the same mean and standard deviation as the songs, so slider positions and songs are
    measured on one ruler. Features not in `values` are left out.
    """
    names = list(scaler.feature_names_in_)
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise ValueError(f"the scaler does not know {unknown}")
    mean = pd.Series(scaler.mean_, index=names)
    std = pd.Series(scaler.scale_, index=names)
    raw = pd.Series(values, dtype=float)
    return (raw - mean[raw.index]) / std[raw.index]
