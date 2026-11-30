"""Turn clusters into moods, and find songs by similarity or by mood.

**The mood names are our interpretation.** K-Means only returns cluster numbers. We look at each
cluster's average features (its *profile*) and match it to the mood whose description fits best:
for example, "high valence + high danceability" reads as upbeat. The audio features are Spotify's
estimates, and nothing in the data says what a song is about, so a name is a summary of numbers,
not a fact about the music.

**Similar songs** are nearest neighbours: the songs at the smallest straight-line (Euclidean)
distance in the same scaled feature space that K-Means uses.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


@dataclass(frozen=True)
class Mood:
    name: str
    icon: str
    # The direction of each feature (+1 above average, -1 below) that defines the mood.
    signature: dict[str, int]
    description: str


# Fixed order: it is also the colour order in every chart, so a mood keeps its colour everywhere.
MOODS = [
    Mood(
        "Soulful & melancholic", "🌙",
        {"energy": -1, "valence": -1, "acousticness": +1},
        "Quiet and acoustic, with a sad or wistful sound: the lowest energy and valence.",
    ),
    Mood(
        "Upbeat & playful", "🎉",
        {"danceability": +1, "valence": +1},
        "The happiest and most danceable songs: high valence and danceability, medium tempo.",
    ),
    Mood(
        "Modern studio sound", "🎛️",
        {"acousticness": -1},
        "Far less acoustic than the rest: electric instruments and newer production. This group "
        "is about how the song was recorded more than how it feels.",
    ),
    Mood(
        "Lilting & swaying", "🌊",
        {"tempo": +1, "danceability": -1},
        "A fast measured tempo but hard to dance to; many are in 3/4 time, a swinging, lilting "
        "rhythm.",
    ),
    Mood(
        "Slow romantic", "🌹",
        {"tempo": -1, "energy": +1},
        "A slow, steady beat with a full, warm sound: tempo well below average, energy above it.",
    ),
]
MOOD_NAMES = [mood.name for mood in MOODS]
MOODS_BY_NAME = {mood.name: mood for mood in MOODS}

# Categorical palette in mood order (validated for colour-blind separation of neighbours).
MOOD_COLORS = {
    "light": ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"],
    "dark": ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181"],
}


def cluster_profiles(songs: pd.DataFrame, labels, features: list[str]) -> pd.DataFrame:
    """Average of each feature per cluster, plus the number of songs in it."""
    grouped = songs[features].groupby(np.asarray(labels))
    profile = grouped.mean()
    profile.insert(0, "songs", grouped.size())
    profile.index.name = "cluster"
    return profile


def mood_scores(centroids_z: pd.DataFrame) -> pd.DataFrame:
    """How well each cluster fits each mood: one row per cluster, one column per mood.

    `centroids_z` holds the cluster centres in z-scores (rows = clusters, columns = features).
    The score is the centre's z-scores along the mood's signature, divided by sqrt(number of
    signature features) so short and long signatures compare fairly. Higher is a better fit.
    """
    scores = {}
    for mood in MOODS:
        direction = pd.Series(mood.signature, dtype=float)
        used = direction.index.intersection(centroids_z.columns)
        scores[mood.name] = centroids_z[used] @ direction[used] / np.sqrt(len(direction))
    return pd.DataFrame(scores, index=centroids_z.index)


def name_clusters(centroids_z: pd.DataFrame) -> dict[int, str]:
    """Give every cluster a different mood name, best fits first.

    Greedy: take the (cluster, mood) pair with the highest score, fix it, drop that cluster and
    that mood, repeat. Clusters left over when the moods run out are called "Mood <n>".
    """
    scores = mood_scores(centroids_z).stack().sort_values(ascending=False)
    names: dict[int, str] = {}
    for (cluster, mood), _ in scores.items():
        if cluster not in names and mood not in names.values():
            names[int(cluster)] = mood
    for cluster in centroids_z.index:
        names.setdefault(int(cluster), f"Mood {cluster}")
    return dict(sorted(names.items()))


def describe_profile(z_row: pd.Series, threshold: float = 0.5) -> str:
    """Plain-words summary of a cluster centre, e.g. "high danceability, low tempo".

    Only features at least `threshold` standard deviations from the average are mentioned,
    strongest first.
    """
    strong = z_row[z_row.abs() >= threshold].sort_values(key=abs, ascending=False)
    if strong.empty:
        return "close to average on every feature"
    words = [f"{'very ' if abs(z) >= 1.5 else ''}{'high' if z > 0 else 'low'} {feature}"
             for feature, z in strong.items()]
    return ", ".join(words)


def mood_share_by_era(songs: pd.DataFrame) -> pd.DataFrame:
    """Share of each mood among the songs of each era (rows sum to 1), plus a `songs` count.

    `songs` needs an ordered categorical `era` column and a `mood` column.
    """
    counts = pd.crosstab(songs["era"], songs["mood"]).reindex(
        columns=[name for name in MOOD_NAMES if name in set(songs["mood"])], fill_value=0
    )
    shares = counts.div(counts.sum(axis=1), axis=0)
    shares.insert(0, "songs", counts.sum(axis=1))
    return shares


def similar_songs(X: np.ndarray, index: int, n: int = 5) -> pd.DataFrame:
    """The n songs nearest to song `index` (a row position in X), nearest first, itself excluded."""
    neighbours = NearestNeighbors(n_neighbors=min(n + 1, len(X))).fit(X)
    distances, positions = neighbours.kneighbors(X[[index]])
    found = pd.DataFrame({"position": positions[0], "distance": distances[0]})
    return found[found["position"] != index].head(n).reset_index(drop=True)


def match_by_mood(X: pd.DataFrame, target_z: pd.Series, n: int = 10) -> pd.DataFrame:
    """Songs closest to a target, using only the features the target sets.

    `X` holds the songs' z-scores with feature names as columns; `target_z` holds the wanted
    z-scores (see `features.scale_values`). Returns row positions and distances, nearest first.
    """
    diff = X[target_z.index].to_numpy() - target_z.to_numpy()
    distances = np.sqrt((diff**2).sum(axis=1))
    order = np.argsort(distances, kind="stable")[:n]
    return pd.DataFrame({"position": order, "distance": distances[order]})


def nearest_cluster(centroids_z: pd.DataFrame, target_z: pd.Series) -> int:
    """The cluster whose centre is closest to the target, on the target's features only."""
    diff = centroids_z[target_z.index] - target_z
    return int((diff**2).sum(axis=1).idxmin())
