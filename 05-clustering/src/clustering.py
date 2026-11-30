"""K-Means and its helpers: choosing k, comparing methods, PCA, saving and loading the models.

**K-Means in four steps.** (1) Pick k starting centres. (2) Give every song to its nearest centre.
(3) Move each centre to the average of its songs. (4) Repeat 2 and 3 until nothing moves. The
result depends on the starting centres, so `n_init` restarts it several times and keeps the best
run, and a fixed `random_state` makes it repeatable.

**Inertia** (also called WCSS, within-cluster sum of squares) adds up each song's squared distance
to its centre. It always falls as k grows; the *elbow* is where it stops falling quickly.

**Silhouette** asks every song "how close are you to your own cluster compared with the next
nearest one?" It runs from -1 to 1: near 1 means tight, well-separated clusters; near 0 means the
clusters overlap.
"""

import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score

SEED = 42
N_INIT = 20

SCALER_FILE = "scaler.joblib"
KMEANS_FILE = "kmeans.joblib"
PCA_FILE = "pca.joblib"
CARD_FILE = "mood_card.json"


def fit_kmeans(X: np.ndarray, k: int, seed: int = SEED, n_init: int = N_INIT) -> KMeans:
    """K-Means with k clusters, restarted `n_init` times; keeps the run with the lowest inertia."""
    return KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit(X)


def scan_k(X: np.ndarray, ks=range(1, 11), seed: int = SEED) -> pd.DataFrame:
    """Inertia (for the elbow) and silhouette score for every k in `ks`.

    Silhouette needs at least two clusters, so it is NaN for k = 1.
    """
    rows = []
    for k in ks:
        model = fit_kmeans(X, k, seed)
        score = silhouette_score(X, model.labels_) if k > 1 else np.nan
        rows.append({"k": k, "inertia": model.inertia_, "silhouette": score})
    return pd.DataFrame(rows).set_index("k")


def seed_agreement(X: np.ndarray, k: int, seeds=range(10)) -> float:
    """Lowest adjusted Rand index between the clustering from `SEED` and runs from other seeds.

    1.0 means every seed finds exactly the same groups; values well below 1 mean the clusters
    depend on luck, so their names shouldn't be trusted much.
    """
    reference = fit_kmeans(X, k).labels_
    return min(adjusted_rand_score(reference, fit_kmeans(X, k, seed).labels_) for seed in seeds)


def fit_agglomerative(X: np.ndarray, k: int) -> np.ndarray:
    """Ward agglomerative (hierarchical) clustering, cut at k clusters.

    It starts with every song on its own and keeps merging the two groups whose merge adds the
    least spread, until k groups are left. No centres and no random start, so it is a useful
    second opinion on K-Means.
    """
    return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)


def compare_clusterings(X: np.ndarray, labels_a: np.ndarray, labels_b: np.ndarray) -> dict:
    """Silhouette of each clustering, and how much they agree (adjusted Rand index, ARI).

    ARI is 1 when two clusterings make identical groups (whatever the cluster numbers are) and
    about 0 when they agree no more than chance would.
    """
    return {
        "silhouette_a": float(silhouette_score(X, labels_a)),
        "silhouette_b": float(silhouette_score(X, labels_b)),
        "ari": float(adjusted_rand_score(labels_a, labels_b)),
    }


def matched_accuracy(true_labels, cluster_labels) -> float:
    """Share of rows whose cluster matches their true label under the best one-to-one pairing.

    Cluster numbers are arbitrary (cluster 0 is not "label 0"), so comparing them directly, as
    `sum(y == labels)` does, can score a perfect clustering at 0%. We try every way to pair
    clusters with labels and keep the best. Fine for the handful of clusters used here.
    """
    table = pd.crosstab(np.asarray(cluster_labels), np.asarray(true_labels)).to_numpy()
    n_clusters, n_labels = table.shape
    best = 0
    if n_clusters >= n_labels:  # each label gets its own cluster; spare clusters count as wrong
        for clusters in itertools.permutations(range(n_clusters), n_labels):
            best = max(best, sum(table[c, label] for label, c in enumerate(clusters)))
    else:  # each cluster gets its own label; unused labels count as wrong
        for labels in itertools.permutations(range(n_labels), n_clusters):
            best = max(best, sum(table[c, label] for c, label in enumerate(labels)))
    return best / table.sum()


def fit_pca(X: np.ndarray, n_components: int = 2) -> PCA:
    """PCA squeezes the scaled features into 2 new axes that keep as much spread as possible.

    Only for drawing: the clusters are found in the full 5-feature space.
    """
    return PCA(n_components=n_components, random_state=SEED).fit(X)


def save_models(models_dir: Path, scaler, kmeans: KMeans, pca: PCA, card: dict) -> list[Path]:
    """Save the scaler, K-Means model and PCA with joblib, and the card as JSON."""
    models_dir.mkdir(parents=True, exist_ok=True)
    card = {**card, "sklearn_version": sklearn.__version__}
    paths = [models_dir / name for name in (SCALER_FILE, KMEANS_FILE, PCA_FILE, CARD_FILE)]
    for model, path in zip((scaler, kmeans, pca), paths, strict=False):
        joblib.dump(model, path)
    paths[3].write_text(json.dumps(card, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return paths


def load_models(models_dir: Path) -> dict:
    """The saved scaler, K-Means model, PCA and card."""
    return {
        "scaler": joblib.load(models_dir / SCALER_FILE),
        "kmeans": joblib.load(models_dir / KMEANS_FILE),
        "pca": joblib.load(models_dir / PCA_FILE),
        "card": json.loads((models_dir / CARD_FILE).read_text(encoding="utf-8")),
    }
