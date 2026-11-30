"""Lata Sur Sangam: Streamlit app for module 05 (Clustering).

176 Lata Mangeshkar songs, grouped into five musical moods by K-Means on Spotify's audio features
(notebooks/02_lata_clusters.ipynb). Three views:

- Song → mood: pick a song, see its mood cluster and the 5 most similar songs.
- Find by mood: set energy, valence, acousticness and tempo, get the closest songs.
- Mood map: the songs on a 2-D PCA map, and how the moods shift across her career.

The app loads the scaler, K-Means model, PCA and mood card from models/, and the song list from
data/lata_mangeshkar_songs.csv (CC0, lyrics removed). The app's Python code makes no network calls;
only the visitor's browser fetches one Google font for the header.

Run from the repo root, the same way Streamlit Community Cloud does:

    streamlit run 05-clustering/app.py
"""

from pathlib import Path

import pandas as pd
import sklearn
import streamlit as st

from src.charts import era_trend, mood_map
from src.clustering import CARD_FILE, KMEANS_FILE, PCA_FILE, SCALER_FILE, load_models
from src.data import LATA_CSV, load_lata
from src.features import FEATURE_HELP, scale, scale_values
from src.moods import (
    MOOD_COLORS,
    MOODS_BY_NAME,
    match_by_mood,
    mood_share_by_era,
    nearest_cluster,
    similar_songs,
)

MODULE_DIR = Path(__file__).resolve().parent
MODELS_DIR = MODULE_DIR / "models"
DEFAULT_SONG = ("Lag Ja Gale Se Phir", "Woh Kaun Thi")

# MAROON is also primaryColor in .streamlit/config.toml, so sliders and buttons match the accents.
MAROON, DEEP_MAROON, GOLD, IVORY = "#7B1E3A", "#4A0D1A", "#D4A017", "#FFF8E7"


def page_css(dark: bool, mood_color: str) -> str:
    """Deep maroon and gold accents: the banner, the mood cards and the selected tab.

    The base theme (maroon sliders and buttons, cream page, dark text) is in
    .streamlit/config.toml next to this file; everything else is styled here. Rules target the
    `.st-key-<key>` classes Streamlit adds to keyed elements.
    """
    accent = GOLD if dark else MAROON  # maroon text is too dark to read on the dark theme
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Yatra+One&display=swap');
.stApp {{
    background-image:
        radial-gradient(circle at 0% 0%, rgba(140, 29, 64, 0.10), transparent 38%),
        radial-gradient(circle at 100% 100%, rgba(212, 160, 23, 0.10), transparent 42%);
}}
.ls-banner {{
    background: linear-gradient(120deg, {DEEP_MAROON} 0%, #6B1426 55%, {MAROON} 100%);
    border: 2px solid {GOLD};
    border-radius: 18px;
    padding: 1.2rem 1.6rem 1rem;
    margin-bottom: 0.6rem;
    box-shadow: 0 8px 22px rgba(74, 13, 26, 0.30);
}}
.ls-banner h1 {{
    font-family: 'Yatra One', serif;
    color: {GOLD};
    font-size: 2.4rem;
    line-height: 1.15;
    margin: 0;
    padding: 0;
}}
.ls-banner .ls-hindi {{ font-family: 'Yatra One', serif; color: {IVORY}; font-size: 1.2rem; }}
.ls-banner p {{ color: #F6E7C8; margin: 0.35rem 0 0; font-size: 0.95rem; }}
.st-key-views button[aria-selected="true"] p {{ color: {accent}; font-weight: 700; }}
.st-key-mood_card, .st-key-target_card {{
    border-left: 6px solid {mood_color};
    background: rgba(212, 160, 23, 0.08);
    border-radius: 14px;
    padding: 0.4rem 1rem 0.7rem;
}}
.st-key-mood_card h3, .st-key-target_card h3 {{ color: {accent}; }}
</style>
"""


@st.cache_resource
def load_app_data(models_dir: Path, data_path: Path) -> dict:
    """Models, songs with their cluster, mood and map position: once per server process."""
    models = load_models(models_dir)
    card = models["card"]
    names = {int(cluster): mood["name"] for cluster, mood in card["moods"].items()}
    features = card["features"]

    songs = load_lata(data_path)
    X = scale(songs, models["scaler"])
    songs["cluster"] = models["kmeans"].predict(X)
    songs["mood"] = songs["cluster"].map(names)
    songs[["pc1", "pc2"]] = models["pca"].transform(X)
    return {
        **models,
        "songs": songs,
        "X": X,
        "z": pd.DataFrame(X, columns=features),
        "centroids_z": pd.DataFrame(models["kmeans"].cluster_centers_, columns=features),
        "names": names,
        "shares": mood_share_by_era(songs),
    }


def song_label(songs: pd.DataFrame, index: int) -> str:
    row = songs.loc[index]
    return f"{row['name']} · {row['album']} ({row['year']})"


def song_table(songs: pd.DataFrame, found: pd.DataFrame) -> pd.DataFrame:
    """Rows of `songs` at `found.position`, with their distance, ready for st.dataframe."""
    rows = songs.iloc[found["position"]]
    return pd.DataFrame({
        "name": rows["name"].to_numpy(),
        "album": (rows["album"] + " (" + rows["year"].astype(str) + ")").to_numpy(),
        "mood": [f"{MOODS_BY_NAME[m].icon} {m}" if m in MOODS_BY_NAME else m for m in rows["mood"]],
        "distance": found["distance"].to_numpy(),
        "spotify_url": rows["spotify_url"].to_numpy(),
    })


TABLE_COLUMNS = {
    "name": st.column_config.TextColumn("Song", width="medium"),
    "album": st.column_config.TextColumn("Album (Spotify year)", width="medium"),
    "mood": st.column_config.TextColumn("Mood"),
    "distance": st.column_config.NumberColumn(
        "Distance", format="%.2f", width="small",
        help="Distance in the scaled feature space: 0 would be an identical sound.",
    ),
    "spotify_url": st.column_config.LinkColumn("Spotify", display_text="Open ↗", width="small"),
}

# ---- Page ---------------------------------------------------------------------------------
st.set_page_config(page_title="Lata Sur Sangam", page_icon="🎵", layout="wide")
# .streamlit/config.toml fixes the base theme to light; st.context.theme follows the browser
# instead, so it is only the fallback for when no base is configured.
dark = (st.get_option("theme.base") or getattr(st.context.theme, "type", None)) == "dark"
palette = MOOD_COLORS["dark" if dark else "light"]
# The gaps between stacked bars take the page colour: cream from config.toml, or the dark theme's.
page_background = "#0e1117" if dark else (st.get_option("theme.backgroundColor") or "#ffffff")

st.markdown(
    """
    <div class="ls-banner">
      <h1>🎵 Lata Sur Sangam</h1>
      <div class="ls-hindi">लता सुर संगम · सुरों से मूड तक</div>
      <p>176 songs of Lata Mangeshkar, grouped into five musical moods by K-Means clustering on
      Spotify's audio features. Pick a song, or describe a mood and find songs that match it.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption("ML Journey · Module 05: Clustering")

required = [SCALER_FILE, KMEANS_FILE, PCA_FILE, CARD_FILE]
missing = [name for name in required if not (MODELS_DIR / name).exists()]
if missing:
    st.markdown(page_css(dark, GOLD), unsafe_allow_html=True)
    st.info(f"Run `notebooks/02_lata_clusters.ipynb` to create: {', '.join(missing)}.",
            title="Models missing")
    st.stop()

app = load_app_data(MODELS_DIR, LATA_CSV)
songs, card, scaler = app["songs"], app["card"], app["scaler"]
mood_colors = dict(zip(MOODS_BY_NAME, palette, strict=True))
if card["sklearn_version"] != sklearn.__version__:
    st.warning(
        f"The models were trained with scikit-learn {card['sklearn_version']}, but "
        f"{sklearn.__version__} is installed. Retrain them or pin the training version.",
        title="Version mismatch",
    )

# ---- Song picker (shared by the first and third tab) ----------------------------------------
by_name = songs.sort_values("name").index.tolist()
default = songs.index[(songs["name"] == DEFAULT_SONG[0]) & (songs["album"] == DEFAULT_SONG[1])]
st.session_state.setdefault("song", int(default[0]) if len(default) else by_name[0])
selected = st.session_state.song
selected_mood = songs.at[selected, "mood"]
st.markdown(page_css(dark, mood_colors.get(selected_mood, GOLD)), unsafe_allow_html=True)

song_tab, mood_tab, map_tab = st.tabs(
    [":material/music_note: Song → mood", ":material/tune: Find by mood",
     ":material/scatter_plot: Mood map"],
    key="views",
)

# ---- (a) Song → mood ----------------------------------------------------------------------
with song_tab:
    st.selectbox("Pick a song", by_name, key="song", format_func=lambda i: song_label(songs, i),
                 placeholder="Type a song or film name")
    song = songs.loc[selected]
    mood = MOODS_BY_NAME.get(selected_mood)
    card_column, similar_column = st.columns([1, 2], gap="large")
    with card_column, st.container(key="mood_card"):
        st.markdown(f"### {mood.icon if mood else '🎵'} {selected_mood}")
        st.caption(mood.description if mood else "")
        averages = songs[card["features"]].mean()
        with st.container(horizontal=True):
            for feature in card["features"]:
                value, average = song[feature], averages[feature]
                if feature == "tempo":
                    shown, delta = f"{value:.0f} BPM", f"{value - average:+.0f} vs average"
                else:
                    shown, delta = f"{value:.2f}", f"{value - average:+.2f} vs average"
                st.metric(feature.capitalize(), shown, delta=delta, delta_color="off",
                          help=FEATURE_HELP[feature])
        st.link_button("Listen on Spotify", song["spotify_url"], icon=":material/play_circle:")

    with similar_column:
        st.markdown("#### 5 most similar songs")
        neighbours = similar_songs(app["X"], songs.index.get_loc(selected), n=5)
        st.dataframe(song_table(songs, neighbours), column_config=TABLE_COLUMNS, hide_index=True,
                     alt=f"The five songs that sound most like {song['name']}")
        same = int((songs.iloc[neighbours["position"]]["mood"] == selected_mood).sum())
        st.caption(
            f"Nearest neighbours on the same five scaled features K-Means uses. {same} of 5 "
            "share this song's mood: neighbours can cross a mood border, because the moods "
            "overlap."
        )

# ---- (b) Find by mood ---------------------------------------------------------------------
with mood_tab:
    sliders, results = st.columns([1, 2], gap="large")
    with sliders:
        st.markdown("Describe the sound you want, and the app finds the closest songs.")
        energy = st.slider("Energy", 0.0, 1.0, 0.45, 0.05, key="energy",
                           help=FEATURE_HELP["energy"])
        valence = st.slider("Valence (happiness)", 0.0, 1.0, 0.80, 0.05, key="valence",
                            help=FEATURE_HELP["valence"])
        acousticness = st.slider("Acousticness", 0.0, 1.0, 0.90, 0.05, key="acousticness",
                                 help=FEATURE_HELP["acousticness"])
        tempo = st.slider("Tempo (BPM)", 60, 200, 125, 5, key="tempo", help=FEATURE_HELP["tempo"])

    target = {"energy": energy, "valence": valence, "acousticness": acousticness, "tempo": tempo}
    target_z = scale_values(target, scaler)
    closest = app["names"][nearest_cluster(app["centroids_z"], target_z)]
    closest_mood = MOODS_BY_NAME.get(closest)
    st.markdown(  # the card's border takes the colour of the closest mood, not the picked song's
        f"<style>.st-key-target_card {{ border-left-color: {mood_colors.get(closest, GOLD)}; }}"
        "</style>",
        unsafe_allow_html=True,
    )
    with results:
        with st.container(key="target_card"):
            st.markdown(f"### {closest_mood.icon if closest_mood else '🎵'} Closest mood: {closest}")
            st.caption(closest_mood.description if closest_mood else "")
        st.markdown("#### Matching songs")
        matches = match_by_mood(app["z"], target_z, n=10)
        st.dataframe(song_table(songs, matches), column_config=TABLE_COLUMNS, hide_index=True,
                     alt="The ten songs closest to the chosen energy, valence, acousticness and "
                     "tempo")
        st.caption(
            "Distance uses only these four features, scaled the same way as for clustering. "
            "Danceability isn't a slider, so it doesn't affect the matches."
        )

# ---- (c) Mood map and career trend --------------------------------------------------------
with map_tab:
    st.markdown("#### Every song on one map")
    st.plotly_chart(
        mood_map(songs, palette, highlight=selected, star_color=IVORY if dark else MAROON),
        key="map",
        config={"displaylogo": False},
        alt="Scatter plot of all 176 songs on two PCA axes, coloured and shaped by mood",
    )
    variance = card["pca_explained_variance"]
    st.caption(
        f"PCA squeezes the five features into two axes that keep {sum(variance):.0%} of the "
        f"spread ({variance[0]:.0%} + {variance[1]:.0%}). The star is the song picked in the first "
        "tab. Tempo barely shows on these axes, so the lilting and slow-romantic songs overlap "
        "here even though K-Means keeps them apart. Click a mood in the legend to hide it."
    )

    st.markdown("#### Mood across her career")
    st.plotly_chart(
        era_trend(app["shares"], palette, surface=page_background),
        key="trend", config={"displaylogo": False},
        alt="Stacked bars of the share of each mood in the 1950s, 60s, 70s, 80s and later re-issues",
    )
    st.caption(
        "Eras use Spotify's release date. Up to the 1980s it matches the film; from 1990 on it is "
        "mostly the date of a compilation or re-issue, so that bar mixes songs from every decade. "
        "The 1950s and 1980s have only 12 and 10 songs."
    )
    with st.expander("Show the numbers"):
        st.dataframe(app["shares"], column_config={
            "songs": st.column_config.NumberColumn("Songs"),
            **{m: st.column_config.NumberColumn(m, format="percent") for m in MOODS_BY_NAME},
        }, alt="Share of each mood by era")

    with st.expander("How the moods were found, and how far to trust them"):
        profiles = pd.DataFrame([
            {"Mood": f"{m['icon']} {m['name']}", "Songs": m["songs"],
             "Stands out for": m["stands_out_for"], **m["average"]}
            for m in card["moods"].values()
        ])
        st.dataframe(profiles, hide_index=True, alt="Average audio features of each mood")
        st.markdown(
            f"- **K-Means with k = {card['k']}** on five scaled features: "
            f"{', '.join(card['features'])}. k = {card['k']} had the best silhouette score "
            f"({card['silhouette']:.3f}) and the clearest elbow, and gave the same groups across "
            f"random seeds (adjusted Rand index ≥ {card['seed_agreement_ari']:.2f}).\n"
            "- **A silhouette that low means the moods overlap.** The songs form one continuous "
            "cloud, and many sit near a border.\n"
            "- **The mood names are our interpretation** of each cluster's average features. "
            "Spotify's features are estimates from Spotify's own models, and nothing here reads "
            "the lyrics or knows what a song is about.\n"
            f"- A second method, agglomerative clustering, agreed only partly "
            f"(adjusted Rand index {card['agglomerative']['ari_vs_kmeans']:.2f})."
        )

st.divider()
st.caption(
    "Data: [Lata Mangeshkar Songs on Spotify](https://www.kaggle.com/datasets/rprkh15/"
    "lata-mangeshkar-songs-on-spotify) by Rahil Parikh on Kaggle (CC0: Public Domain), lyrics "
    "removed. Audio features are Spotify's estimates; mood names are our interpretation of "
    "K-Means clusters."
)
