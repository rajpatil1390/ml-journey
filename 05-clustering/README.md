# Lata Sur Sangam

> Pick a Lata Mangeshkar song and see its musical mood and the five songs that sound most like it, or describe a mood with four sliders and get matching songs. The moods come from K-Means clustering on Spotify's audio features.

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![Live Demo](https://img.shields.io/badge/Live_Demo-coming_soon-lightgrey?logo=streamlit&logoColor=white)](#live-demo)

**Module 05: Clustering**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners where every module ships as a deployed app.

The module has two tracks:

- **Lesson track:** reproduces ML-For-Beginners [5-Clustering](https://github.com/microsoft/ML-For-Beginners/tree/main/5-Clustering), lessons 1–2, on 530 Nigerian songs: visualise the data, then K-Means with the elbow method and the silhouette score. It ends with what we changed compared with the official solution, and why.
- **India track:** the same ideas on 176 songs of Lata Mangeshkar. We choose *k* with the elbow, the silhouette and a stability check, compare K-Means with agglomerative clustering, draw a PCA map, name each cluster as a mood, and follow the moods across her career. The app is built on this track.

## Live Demo

**Live demo: TODO.** The app deploys to Streamlit Community Cloud once this module is merged into `main`; the link goes here afterwards.

<!-- Save a screenshot of the running app as screenshot.png in this folder, then uncomment: -->
<!-- ![Screenshot of Lata Sur Sangam](screenshot.png) -->
_Screenshot: TODO, add after the first deploy._

## Problem

Lata Mangeshkar sang for Hindi films for over seven decades. Can we sort her songs by **mood** (sad, cheerful, romantic…) using only numbers measured from the recordings? Nobody has labelled the songs with moods, so there is no right answer to learn from: this is **clustering** (unsupervised learning). The algorithm groups songs that sound alike, and we then look at each group and decide what to call it. A listener can use the app to find songs like one they love, or songs that match a mood.

## Dataset

| | Lesson track | India track |
|---|---|---|
| **Dataset** | Nigerian songs: `data/nigerian-songs.csv` | [Lata Mangeshkar Songs on Spotify](https://www.kaggle.com/datasets/rprkh15/lata-mangeshkar-songs-on-spotify): `data/lata_mangeshkar_songs.csv` |
| **Origin** | Scraped from Spotify, [shared on Kaggle](https://www.kaggle.com/sootersaalu/nigerian-songs-spotify), as credited by the lesson | Rahil Parikh on Kaggle, from Spotify; licence **CC0: Public Domain** |
| **Provided by** | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/5-Clustering) (MIT License), copied unchanged | Kaggle; committed here **without its Lyrics column** (see below) |
| **Size** | 530 songs × 16 columns; 286 after the lesson's filtering (three genres, popularity > 0) | 176 songs × 16 columns, no missing values |
| **Target** | none (unsupervised); the genre is only used afterwards to check the clusters | none (unsupervised) |

**What the audio features mean.** Spotify computes them from each recording with its own models:

| Feature | Meaning | Range |
|---|---|---|
| danceability | how easy it is to dance to: a steady beat and rhythm | 0–1 |
| energy | intensity and activity: fast, loud and busy feels energetic | 0–1 |
| valence | how positive it sounds: high is happy or cheerful, low is sad or tense | 0–1 |
| acousticness | how sure Spotify is that the recording is acoustic | 0–1 |
| tempo | estimated speed in beats per minute | BPM |

**Why the lyrics are not in this repo.** The Kaggle file also has a `Lyrics` column with the full words of every song. The dataset is labelled CC0, but song lyrics belong to their writers and music labels, and a CC0 tag on Kaggle can't give that right away. Clustering only uses the audio features, so we commit the CSV with every other column unchanged and the lyrics column removed. To rebuild it from a fresh download:

1. Download the dataset from its [Kaggle page](https://www.kaggle.com/datasets/rprkh15/lata-mangeshkar-songs-on-spotify) (Download button, free account).
2. Save the CSV as `05-clustering/data/raw/lata_mangeshkar_songs.csv` (`data/raw/` is git-ignored).
3. Inside `05-clustering/`, run `python -m src.data`. It writes `data/lata_mangeshkar_songs.csv` without lyrics.

**A trap in the dates.** `Release Date` is the date of the Spotify album, not of the song. Up to the mid-1980s it matches the film. From 1990 on, almost every row is a compilation or re-issue: *Lag Ja Gale* (1964) is dated 2018, *Pyar Hua Iqrar Hua* (1955) is dated 2020, and 27 of the 56 later rows say *From "&lt;film&gt;"* in the title. So songs dated 1990 or later share one bucket, **"1990+ (mostly re-issues)"**, instead of a decade. One song is in the data twice: *Lag Ja Gale Se Phir* and its re-issue have almost identical features.

## Approach

**Key ideas in plain words**

- **Clustering** puts similar rows together without being told the answers. We judge the groups afterwards.
- **Scaling** (`StandardScaler`): K-Means measures distances, and tempo (70–200) would drown features that run from 0 to 1. Each feature becomes a z-score, (value − mean) / standard deviation, so all count equally.
- **K-Means**: pick *k* centres → give each song to its nearest centre → move each centre to the average of its songs → repeat until nothing moves.
- **Inertia and the elbow**: inertia is the total squared distance from songs to their centres. It always falls as *k* grows; the "elbow" is where it stops falling fast.
- **Silhouette score**: for each song, how much closer it is to its own cluster than to the next one, from −1 to 1. Near 1 = tight, separate clusters; near 0 = overlapping clusters.
- **Adjusted Rand index (ARI)**: how much two groupings agree, whatever their cluster numbers are. 1 = identical, 0 = chance.
- **Agglomerative clustering**: start with every song alone and keep merging the two closest groups (Ward linkage) until *k* are left. A second opinion that has no centres and no random start.
- **PCA**: squeezes the five features into two new axes that keep as much of the spread as possible, so we can draw a map. Only for drawing.
- **Nearest neighbours**: the "similar songs" are simply the songs at the smallest distance in the same scaled space.

**Lesson track** (`notebooks/01_nigerian_lesson.ipynb`):

1. **Visualise:** `info`, `describe`, top genres, filtering to afro dancehall, afropop and nigerian pop with popularity > 0 (286 songs), a correlation heatmap (energy–loudness 0.72), KDE and scatter plots of popularity vs danceability by genre, and boxplots for outliers.
2. **The lesson's K-Means:** the lesson's six inputs (including the label-encoded genre), unscaled, k = 3, then the elbow and the lesson's accuracy check.
3. **Our version:** genre left out, features scaled, *k* scanned with elbow and silhouette, clusters compared with the genres using matched accuracy and ARI.

**India track** (`notebooks/02_lata_clusters.ipynb`, code in `src/`):

1. **Explore:** songs per decade (and the re-issue trap above), distributions of nine audio features, correlations.
2. **Features:** danceability, energy, valence, acousticness and tempo, the five that describe how a song feels. We leave out loudness (0.74 correlation with energy, and re-mastered re-issues are louder), speechiness, instrumentalness and liveness (they describe the recording, with a few extreme songs), and popularity.
3. **Scale** with `StandardScaler`.
4. **Choose k:** inertia (elbow) and silhouette for k = 1–10, plus stability: the lowest ARI between our run and 10 runs with other random seeds.
5. **K-Means** with k = 5 (`n_init=20`, `random_state=42`), then cluster profiles (average features per cluster).
6. **Name the moods:** each mood in `src/moods.py` has a signature (for example "Upbeat & playful" = high danceability + high valence). A cluster's score for a mood is its centre's z-scores along that signature; the best fits are paired off first, so every cluster gets a different name.
7. **Second opinion:** agglomerative clustering (Ward) with the same k, compared by silhouette and ARI.
8. **PCA** to 2-D for the map, and the **share of each mood per era**.
9. **Ship:** the scaler, K-Means model and PCA saved with joblib to `models/`, plus `mood_card.json` (mood names, scores, scikit-learn version). `app.py` loads them with `@st.cache_resource`.

## Results

**Lesson track: 286 Nigerian songs, 3 genres.**

| Model | Silhouette | Matched accuracy vs genre | ARI vs genre | Notes |
|---|---|---|---|---|
| _Baseline:_ every song "afro dancehall" | – | 0.720 | 0 | the dumbest guess beats every clustering below |
| Lesson set-up: genre as an input, unscaled, k = 3 | **0.547** | 0.392 (lesson's check: 111 of 286 = 0.39) | 0.018 | identical silhouette to the solution (0.5467); the clusters are popularity bands 1–20, 21–42, 43–73 |
| Ours: no genre, scaled, k = 3 | 0.223 | 0.559 | 0.096 | uses every feature: popular · loud and energetic · quieter and more acoustic |

The lesson's high silhouette comes from one wide column: popularity (0–73) decides the clusters on its own because nothing is scaled. Once every feature counts equally, the silhouette falls to 0.22 and the elbow flattens, which shows these songs form one overlapping cloud. Neither clustering matches the genres (ARI ≤ 0.10), and it needn't: clusters describe how songs sound, genres describe the artist.

**Compared with the `/solution` notebooks:** the solution puts the encoded genre (the answer it later scores against) into the inputs, never scales, and scores "accuracy" with `sum(y == labels)`, which compares arbitrary cluster numbers with genre numbers. Its final K-Means has no `random_state`, and three calls no longer work in pandas 3 / seaborn 0.13 (`df.corr()`, positional `sns.lineplot`, `FacetGrid(size=)`). The full table is at the end of notebook 01, "Differences vs official solution".

**India track: 176 Lata Mangeshkar songs, 5 features.**

Choosing *k* (silhouette, and the lowest ARI against 10 other random seeds):

| k | 2 | 3 | 4 | **5** | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| Silhouette | 0.194 | 0.193 | 0.213 | **0.225** | 0.210 | 0.221 | 0.204 |
| Stability (worst ARI) | 0.71 | 0.59 | 0.64 | **0.94** | 0.80 | 0.84 | 0.56 |

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline:_ K-Means, k = 2 | silhouette | 0.194 | |
| Agglomerative (Ward), k = 5 | silhouette | 0.183 | agrees with K-Means only partly: ARI 0.256 |
| _Final model:_ **K-Means, k = 5** | silhouette | **0.225** | best of k = 2–10; elbow bends at 5 (inertia drops 77, then 44); stable across seeds (ARI ≥ 0.94) |

**Chosen k = 5, silhouette 0.225.** The five clusters (average features; dataset averages: danceability 0.46, energy 0.47, valence 0.63, acousticness 0.85, tempo 116 BPM):

| Mood (our name) | Songs | Danceability | Energy | Valence | Acousticness | Tempo (BPM) | Stands out for | Silhouette |
|---|---|---|---|---|---|---|---|---|
| 🌙 Soulful & melancholic | 39 | 0.47 | **0.30** | **0.48** | 0.94 | 107 | low energy, low valence, high acousticness | 0.18 |
| 🎉 Upbeat & playful | 43 | **0.57** | 0.46 | **0.81** | 0.90 | 120 | high danceability, high valence | 0.29 |
| 🎛️ Modern studio sound | 14 | 0.51 | 0.50 | 0.59 | **0.46** | 109 | very low acousticness | 0.20 |
| 🌊 Lilting & swaying | 37 | **0.36** | 0.52 | 0.58 | 0.86 | **153** | high tempo, low danceability | 0.19 |
| 🌹 Slow romantic | 43 | 0.40 | **0.59** | 0.66 | 0.85 | **89** | low tempo, high energy, low danceability | 0.24 |

How we read them:

- **Soulful & melancholic:** quiet, acoustic, sad or wistful (*Rajnigandha Phool Tumhare*, *Tum Mujhe Yun Bhula Na Paoge*).
- **Upbeat & playful:** the happiest, most danceable songs (*Jane Na Nazar Pehchane Jigar*, *Aa Aa Bhi Ja*); the most clearly separated cluster.
- **Modern studio sound:** far less acoustic than the rest, and 10 of its 14 songs are dated 1990 or later. This cluster is about **production** (electric instruments, newer mixes), not mood, and we named it that way.
- **Lilting & swaying:** a fast measured tempo but hard to dance to. 51% of these songs are in **3/4 time**, against at most 21% in any other cluster, so the "fast" tempo is probably Spotify counting the quick pulse of a swinging rhythm.
- **Slow romantic:** the slowest tempo with above-average energy, a slow beat with a full orchestral sound, often romantic duets (*Kitna Pyara Wada Hai*, *Vada Karo Jaanam*).

**Mood across her career** (share of each era's songs; the 1950s have 12 songs and the 1980s 10):

| Era | Songs | Soulful | Upbeat | Modern sound | Lilting | Slow romantic |
|---|---|---|---|---|---|---|
| 1950s | 12 | **42%** | 33% | 8% | 0% | 17% |
| 1960s | 53 | 21% | **36%** | 0% | 30% | 13% |
| 1970s | 45 | 20% | 18% | 0% | 20% | **42%** |
| 1980s | 10 | 30% | 0% | 30% | 10% | 30% |
| 1990+ (mostly re-issues) | 56 | 20% | 21% | 18% | 20% | 21% |

In this sample, the 1960s are the most upbeat and lilting decade, the 1970s turn to slow romantic songs, and the modern studio sound appears in the 1980s. The re-issue bucket is an even mix, as expected from compilations of every decade.

**PCA:** two axes keep 55% of the spread (28% + 27%). PC1 is mostly danceability and valence, PC2 mostly energy against acousticness. Tempo barely shows, so the lilting and slow-romantic songs overlap on the map although K-Means keeps them apart in five dimensions.

### Limitations

- **The clusters are unsupervised.** Nobody labelled these songs, so there is no accuracy to report. The silhouette of 0.225 says the moods **overlap**: Lata's songs form one continuous cloud, and many sit on a border. A second method (agglomerative) agreed only partly (ARI 0.256).
- **The mood names are our interpretation.** K-Means returns cluster numbers. We named each cluster from its average features, and one name ("Modern studio sound") describes production rather than feeling. Nothing here reads the lyrics or knows what a song is about, so a "romantic" cluster is a guess from the sound.
- **Spotify's features are approximations.** Danceability, energy, valence and acousticness are estimates from Spotify's own models, trained mostly on Western pop. The tempo of a 3/4 or rubato film song can be measured at double speed.
- **Release dates are often re-issue dates**, so the career chart only uses decades up to the 1980s, and two of those decades have about 10 songs each.
- **A small, hand-picked sample.** 176 songs from a singer who recorded thousands, chosen by the dataset's author. The results describe this dataset, not her whole career. One song appears twice (original and re-issue).

## How to run locally

Requires Python 3.12.

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
.venv\Scripts\activate            # Windows
# source .venv/bin/activate       # macOS / Linux
pip install -r 05-clustering/requirements.txt
streamlit run 05-clustering/app.py
```

Tests need no browser and no network. `test_app.py` also runs the app with every remote connection blocked:

```bash
python 05-clustering/tests/test_src.py
python 05-clustering/tests/test_app.py
```

To retrain the model, also run `pip install -r requirements-dev.txt`, then run the notebooks in `05-clustering/notebooks/` top to bottom with the virtual environment active. Notebook 02 writes the scaler, model, PCA and `mood_card.json` to `05-clustering/models/`. Both notebooks run from the committed CSVs; nothing needs downloading.

## Project structure

```text
05-clustering/
├── app.py             # Streamlit app: song → mood + similar songs, find by mood, mood map
├── .streamlit/        # config.toml: theme (maroon sliders and buttons, cream page)
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── notebooks/         # 01_nigerian_lesson (lesson track), 02_lata_clusters (India track)
├── data/              # nigerian-songs.csv (lesson), lata_mangeshkar_songs.csv (CC0, no lyrics);
│                      #   raw/ holds the Kaggle download and is git-ignored
├── src/               # data.py (loading, eras, lyrics removal), features.py (scaling),
│                      #   clustering.py (k scan, K-Means, agglomerative, PCA, save/load),
│                      #   moods.py (profiles, mood names, similar songs), charts.py (plotly)
├── models/            # scaler.joblib, kmeans.joblib, pca.joblib, mood_card.json
└── tests/             # unit tests for src/, AppTest tests for app.py
```

## What I learned

- **Scaling changes the answer, not just the numbers.** In the lesson, unscaled popularity alone decided the clusters and produced a flattering silhouette of 0.55. Scaled, the honest score is 0.22, and the clusters finally use every feature.
- **Pick k with more than one signal.** Elbow, silhouette and seed stability all pointed to k = 5 for the Lata songs. At k = 3 or 4, different random seeds gave different groups, so names given to them would have been luck.
- **Read the fine print of a dataset.** Spotify's "release date" is often a re-issue date, which would have shown a fake late-career boom. And a CC0 label doesn't make song lyrics free to republish.
- **Naming clusters is interpretation.** Looking at the evidence showed that one cluster is about recording style, not mood, and another rests on 3/4 time more than on speed. Saying so is part of the result.

## Author

[Bhavesh Patil](https://github.com/bhaveshvinodpatil20)

## Reviewer

Reviewed by [Raj Patil](https://github.com/rajpatil1390). Every change to this repo goes through a pull request approved by the partner.

## Acknowledgements

Curriculum, lesson structure and Nigerian songs dataset: [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License); the songs were originally [shared on Kaggle](https://www.kaggle.com/sootersaalu/nigerian-songs-spotify). Lata Mangeshkar songs: [Lata Mangeshkar Songs on Spotify](https://www.kaggle.com/datasets/rprkh15/lata-mangeshkar-songs-on-spotify) by Rahil Parikh (CC0: Public Domain), with the lyrics column removed. Audio features by Spotify. The code in this module is our own; we compared it with the lesson's `/solution` afterwards.
