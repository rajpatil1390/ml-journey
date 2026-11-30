"""Unit tests for src/: data loading, scaling, clustering helpers and mood naming.

Run from the repo root (the test functions also run under pytest, if you have it):

    python 05-clustering/tests/test_src.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

MODULE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_DIR))

from src.clustering import (  # noqa: E402
    compare_clusterings,
    fit_kmeans,
    load_models,
    matched_accuracy,
    scan_k,
    seed_agreement,
)
from src.data import ERAS, LATA_CSV, NIGERIAN_CSV, REISSUE_ERA, era_of, load_lata  # noqa: E402
from src.features import MOOD_FEATURES, fit_scaler, scale, scale_values  # noqa: E402
from src.moods import (  # noqa: E402
    MOOD_NAMES,
    describe_profile,
    match_by_mood,
    mood_share_by_era,
    name_clusters,
    nearest_cluster,
    similar_songs,
)


def test_committed_lata_csv_has_no_lyrics_and_all_audio_features():
    columns = pd.read_csv(LATA_CSV, nrows=0).columns
    assert "Lyrics" not in columns
    for name in ["Accousticness", "Danceability", "Energy", "Valence", "Tempo"]:
        assert name in columns, name


def test_lesson_data_is_the_lessons_530_songs():
    nigerian = pd.read_csv(NIGERIAN_CSV)
    assert nigerian.shape == (530, 16)
    assert nigerian["artist_top_genre"].value_counts().index[0] == "afro dancehall"


def test_load_lata_tidies_columns_and_adds_eras():
    songs = load_lata()
    assert len(songs) == 176
    assert set(MOOD_FEATURES) <= set(songs.columns)
    assert songs["track_id"].is_unique
    assert songs["spotify_url"].str.startswith("https://open.spotify.com/track/").all()
    assert list(songs["era"].cat.categories) == ERAS
    assert songs["era"].value_counts()[REISSUE_ERA] == (songs["year"] >= 1990).sum()


def test_era_of_buckets_reissues():
    assert era_of(1955) == "1950s"
    assert era_of(1989) == "1980s"
    assert era_of(1990) == REISSUE_ERA
    assert era_of(2018) == REISSUE_ERA


def test_scaling_gives_zero_mean_unit_spread():
    songs = load_lata()
    X = scale(songs, fit_scaler(songs))
    assert X.shape == (176, len(MOOD_FEATURES))
    assert np.allclose(X.mean(axis=0), 0)
    assert np.allclose(X.std(axis=0), 1)


def test_scale_values_matches_scaling_a_song():
    songs = load_lata()
    scaler = fit_scaler(songs)
    first = songs.iloc[0]
    z = scale_values({"energy": first["energy"], "tempo": first["tempo"]}, scaler)
    row = pd.Series(scale(songs, scaler)[0], index=MOOD_FEATURES)
    assert np.allclose(z.to_numpy(), row[["energy", "tempo"]].to_numpy())


def test_scan_k_and_seed_agreement_on_clear_blobs():
    rng = np.random.default_rng(0)
    centres = np.array([[0, 0], [8, 0], [0, 8]])
    X = np.vstack([rng.normal(c, 0.5, size=(30, 2)) for c in centres])
    scan = scan_k(X, ks=range(1, 6))
    assert np.isnan(scan.loc[1, "silhouette"])
    assert scan["silhouette"].idxmax() == 3
    assert scan["inertia"].is_monotonic_decreasing
    assert seed_agreement(X, 3, seeds=range(3)) == 1.0


def test_matched_accuracy_ignores_cluster_numbering():
    truth = np.array(["a", "a", "b", "b", "c", "c"])
    shuffled = np.array([2, 2, 0, 0, 1, 1])  # perfect groups, different numbers
    assert (truth == shuffled.astype(str)).sum() == 0
    assert matched_accuracy(truth, shuffled) == 1.0
    assert matched_accuracy(truth, np.array([0, 0, 0, 0, 1, 1])) == 4 / 6  # fewer clusters
    assert matched_accuracy(truth[:4], np.array([0, 1, 2, 3])) == 2 / 4  # more clusters


def test_compare_clusterings_agrees_with_itself():
    X = np.array([[0.0], [0.1], [5.0], [5.1]])
    labels = np.array([0, 0, 1, 1])
    result = compare_clusterings(X, labels, 1 - labels)
    assert result["ari"] == 1.0
    assert result["silhouette_a"] == result["silhouette_b"] > 0.9


def test_name_clusters_gives_each_cluster_its_best_unique_mood():
    centroids = pd.DataFrame(
        [
            [0.1, -1.1, -0.8, 0.6, -0.3],  # quiet and sad
            [1.0, -0.1, 1.0, 0.3, 0.2],  # danceable and happy
            [0.5, 0.2, -0.2, -2.6, -0.2],  # not acoustic
            [-0.9, 0.3, -0.3, 0.0, 1.3],  # fast, not danceable
            [-0.5, 0.7, 0.1, 0.0, -0.9],  # slow, energetic
            [0.0, 0.0, 0.0, 0.0, 0.0],  # a sixth cluster: no mood left
        ],
        columns=MOOD_FEATURES,
    )
    names = name_clusters(centroids)
    assert names == {
        0: "Soulful & melancholic",
        1: "Upbeat & playful",
        2: "Modern studio sound",
        3: "Lilting & swaying",
        4: "Slow romantic",
        5: "Mood 5",
    }
    # Shuffling the cluster numbers must not change which centre gets which name.
    shuffled = centroids.iloc[[4, 2, 0, 1, 3]].reset_index(drop=True)
    assert name_clusters(shuffled)[0] == "Slow romantic"


def test_describe_profile_mentions_only_strong_features():
    z = pd.Series({"danceability": 1.2, "energy": 0.1, "valence": -0.6, "acousticness": -2.0})
    assert describe_profile(z) == "very low acousticness, high danceability, low valence"
    assert describe_profile(z * 0) == "close to average on every feature"


def test_similar_songs_excludes_the_song_itself():
    X = np.array([[0.0, 0.0], [0.1, 0.0], [3.0, 3.0], [0.0, 0.2], [9.0, 9.0]])
    found = similar_songs(X, 0, n=3)
    assert found["position"].tolist() == [1, 3, 2]
    assert (found["distance"].diff().dropna() >= 0).all()


def test_match_by_mood_and_nearest_cluster_use_only_given_features():
    X = pd.DataFrame({"energy": [0.0, 2.0, -2.0], "tempo": [5.0, 0.0, 0.0]})
    target = pd.Series({"energy": 2.0})
    assert match_by_mood(X, target, n=2)["position"].tolist() == [1, 0]
    centroids = pd.DataFrame({"energy": [-1.0, 1.5], "tempo": [0.0, 9.0]})
    assert nearest_cluster(centroids, target) == 1


def test_mood_share_by_era_rows_sum_to_one():
    songs = pd.DataFrame({
        "era": pd.Categorical(["1950s", "1950s", "1960s"], categories=ERAS, ordered=True),
        "mood": ["Slow romantic", "Upbeat & playful", "Slow romantic"],
    })
    shares = mood_share_by_era(songs)
    assert list(shares.columns) == ["songs", "Upbeat & playful", "Slow romantic"]
    assert np.allclose(shares.drop(columns="songs").sum(axis=1), 1)
    assert shares.loc["1950s", "songs"] == 2


def test_saved_models_reproduce_the_card():
    models = load_models(MODULE_DIR / "models")
    card = models["card"]
    songs = load_lata()
    X = scale(songs, models["scaler"])
    labels = models["kmeans"].predict(X)
    assert card["k"] == 5 and card["features"] == MOOD_FEATURES
    assert sorted(m["name"] for m in card["moods"].values()) == sorted(MOOD_NAMES)
    sizes = {int(c): m["songs"] for c, m in card["moods"].items()}
    assert sizes == dict(enumerate(np.bincount(labels).tolist()))
    assert fit_kmeans(X, 5).inertia_ == models["kmeans"].inertia_


if __name__ == "__main__":
    tests = [value for name, value in sorted(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print(f"ok  {test.__name__}")
    print(f"{len(tests)} unit tests passed")
