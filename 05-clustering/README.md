# Lata Sur Sangam

> Pick a Lata Mangeshkar song and see its musical mood and the five songs that sound most like it, or describe a mood with four sliders and get matching songs. The moods come from K-Means clustering on Spotify's audio features.

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://lata-sur-sangam.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-7.2-3F4F75?logo=plotly&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 05: Clustering**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://lata-sur-sangam.streamlit.app/)

![Screenshot of Lata Sur Sangam: the song Lag Ja Gale Se Phir in the Lilting & swaying mood, with its audio features and the five most similar songs](screenshot.png)

_Screenshot of the Streamlit app running locally._

## Highlights

- **k = 5 backed by three signals:** the elbow, the best silhouette of k = 2–10 (0.225), and stability across ten random seeds (worst ARI 0.94).
- **A flattering score explained:** the lesson's silhouette of 0.547 comes from one unscaled column; scaled, the honest score is 0.22.
- **Data traps found:** Spotify's "release date" is often a re-issue date, so *Lag Ja Gale* (1964) is dated 2018.
- **Copyright respected:** the dataset is labelled CC0, but the lyrics are not the uploader's to give, so we removed that column.

## How it works

```mermaid
flowchart LR
    D["176 songs<br/>Spotify audio features"] --> F["Five mood features<br/>danceability, energy, valence,<br/>acousticness, tempo"]
    F --> S["Scale"]
    S --> K["Choose k:<br/>elbow + silhouette + stability"]
    K --> M["K-Means, k = 5"]
    M --> N["Look at each group<br/>and name the mood"]
    S --> NN["Nearest neighbours<br/>= similar songs"]
    M --> P["PCA map"]
    N --> A["Streamlit app"]
    NN --> A
    P --> A
```

## Problem and why it matters

Lata Mangeshkar sang for Hindi films for over seven decades. Can we sort her songs by **mood** using only numbers measured from the recordings? Nobody has labelled the songs, so there is no right answer to learn from: this is **clustering** (unsupervised learning). A listener can use the app to find songs like one they love, or songs that match a mood.

## Dataset

| | Lesson track | India track |
|---|---|---|
| **Dataset** | Nigerian songs: `data/nigerian-songs.csv` | [Lata Mangeshkar Songs on Spotify](https://www.kaggle.com/datasets/rprkh15/lata-mangeshkar-songs-on-spotify): `data/lata_mangeshkar_songs.csv` |
| **Origin** | Scraped from Spotify, [shared on Kaggle](https://www.kaggle.com/sootersaalu/nigerian-songs-spotify), as credited by the lesson | Rahil Parikh on Kaggle, from Spotify; licence **CC0: Public Domain** |
| **Provided by** | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/5-Clustering) (MIT License), copied unchanged | Kaggle; committed here **without its Lyrics column** (see below) |
| **Size** | 530 songs × 16 columns; 286 after the lesson's filtering (three genres, popularity > 0) | 176 songs × 16 columns, no missing values |
| **Target** | none (unsupervised); the genre is only used afterwards to check the clusters | none (unsupervised) |
| **In this repo?** | Yes | Yes, without the lyrics |

### What the audio features mean

Spotify computes them from each recording with its own models:

| Feature | Meaning | Range |
|---|---|---|
| danceability | how easy it is to dance to: a steady beat and rhythm | 0–1 |
| energy | intensity and activity: fast, loud and busy feels energetic | 0–1 |
| valence | how positive it sounds: high is happy or cheerful, low is sad or tense | 0–1 |
| acousticness | how sure Spotify is that the recording is acoustic | 0–1 |
| tempo | estimated speed in beats per minute | BPM |

### Why the lyrics are not in this repo

The Kaggle file also has a `Lyrics` column with the full words of every song. The dataset is labelled CC0, but song lyrics belong to their writers and music labels, and a CC0 tag on Kaggle can't give that right away. Clustering only uses the audio features, so we commit the CSV with every other column unchanged and the lyrics column removed.

<details>
<summary><b>Rebuild the CSV from a fresh download</b></summary>

1. Download the dataset from its [Kaggle page](https://www.kaggle.com/datasets/rprkh15/lata-mangeshkar-songs-on-spotify) (Download button, free account).
2. Save the CSV as `05-clustering/data/raw/lata_mangeshkar_songs.csv` (`data/raw/` is git-ignored).
3. Inside `05-clustering/`, run `python -m src.data`. It writes `data/lata_mangeshkar_songs.csv` without lyrics.

</details>

### A trap in the dates

`Release Date` is the date of the Spotify album, not of the song. Up to the mid-1980s it matches the film. From 1990 on, almost every row is a compilation or re-issue: *Lag Ja Gale* (1964) is dated 2018, *Pyar Hua Iqrar Hua* (1955) is dated 2020, and 27 of the 56 later rows say *From "&lt;film&gt;"* in the title.

So songs dated 1990 or later share one bucket, **"1990+ (mostly re-issues)"**, instead of a decade. One song is in the data twice: *Lag Ja Gale Se Phir* and its re-issue have almost identical features.

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | ML-For-Beginners [5-Clustering](https://github.com/microsoft/ML-For-Beginners/tree/main/5-Clustering), lessons 1–2, on 530 Nigerian songs | The same ideas on 176 songs of Lata Mangeshkar: choose *k*, name each cluster as a mood, follow the moods across her career |
| **Models compared** | The lesson's unscaled K-Means against our scaled version | K-Means against agglomerative clustering (Ward) |
| **In the app** | Not used | K-Means with k = 5, nearest neighbours, PCA map |

<details>
<summary><b>Key ideas in plain words</b></summary>

- **Clustering** puts similar rows together without being told the answers. We judge the groups afterwards.
- **Scaling** (`StandardScaler`): K-Means measures distances, and tempo (70–200) would drown features that run from 0 to 1. Each feature becomes a z-score, (value − mean) / standard deviation, so all count equally.
- **K-Means**: pick *k* centres → give each song to its nearest centre → move each centre to the average of its songs → repeat until nothing moves.
- **Inertia and the elbow**: inertia is the total squared distance from songs to their centres. It always falls as *k* grows; the "elbow" is where it stops falling fast.
- **Silhouette score**: for each song, how much closer it is to its own cluster than to the next one, from −1 to 1. Near 1 = tight, separate clusters; near 0 = overlapping clusters.
- **Adjusted Rand index (ARI)**: how much two groupings agree, whatever their cluster numbers are. 1 = identical, 0 = chance.
- **Agglomerative clustering**: start with every song alone and keep merging the two closest groups (Ward linkage) until *k* are left. A second opinion that has no centres and no random start.
- **PCA**: squeezes the five features into two new axes that keep as much of the spread as possible, so we can draw a map. Only for drawing.
- **Nearest neighbours**: the "similar songs" are simply the songs at the smallest distance in the same scaled space.

</details>

<details>
<summary><b>Lesson track, step by step</b></summary>

**Lesson track** (`notebooks/01_nigerian_lesson.ipynb`):

1. **Visualise:** `info`, `describe`, top genres, filtering to afro dancehall, afropop and nigerian pop with popularity > 0 (286 songs), a correlation heatmap (energy–loudness 0.72), KDE and scatter plots of popularity vs danceability by genre, and boxplots for outliers.
2. **The lesson's K-Means:** the lesson's six inputs (including the label-encoded genre), unscaled, k = 3, then the elbow and the lesson's accuracy check.
3. **Our version:** genre left out, features scaled, *k* scanned with elbow and silhouette, clusters compared with the genres using matched accuracy and ARI.

</details>

<details>
<summary><b>India track, step by step</b></summary>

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

</details>

## Results

Every number below is printed by the notebooks (`02_lata_clusters.ipynb` for the India track, `01_nigerian_lesson.ipynb` for the lesson track) and comes from the saved models in `models/`.

<details>
<summary><b>How to read silhouette, Davies-Bouldin, inertia and stability</b></summary>

- **Silhouette score, from -1 to 1. Higher means better-separated clusters.** For each song it compares two distances: to the other songs in its own cluster, and to the songs of the nearest other cluster. Near 1, the song sits snugly inside its cluster. Near 0, it sits on the border between two clusters. Below 0, it is probably in the wrong one. The score is the average over all songs.
- **Davies-Bouldin index, from 0 up. Lower is better.** For each cluster it divides how spread out the cluster is by how far away the most similar cluster is, then averages. 0 would mean tight clusters far apart.
- **Inertia** is the total squared distance from every song to its cluster's centre. It always falls when you add clusters, so we look for the **elbow**, where it stops falling quickly, not for the smallest value.
- **Stability** is the lowest adjusted Rand index (ARI) between our clustering and 10 runs with other random seeds. 1 means every run found the same groups.
- **Why a silhouette around 0.2–0.3 is normal here.** Songs don't come in separate boxes: energy, valence, tempo and the rest change smoothly from one song to the next, so many songs sit between two moods. Spotify's features are also estimates with some noise. On data like this, clusters are useful regions of one continuous cloud, and silhouettes of 0.2–0.3 are typical. Scores of 0.5 or more usually mean either truly separate groups or one feature drowning the others, as in the lesson's unscaled run below (0.547).

</details>

### India track: 176 Lata Mangeshkar songs

**k scan** (K-Means on the 5 scaled mood features, `n_init=20`, `random_state=42`):

| k | Inertia | Drop from k − 1 | Silhouette | Stability (worst ARI, 10 seeds) |
|---|---|---|---|---|
| 2 | 706.2 | 173.8 | 0.194 | 0.71 |
| 3 | 594.2 | 112.0 | 0.193 | 0.58 |
| 4 | 502.3 | 91.9 | 0.213 | 0.64 |
| **5** | **425.5** | **76.8** | **0.225** | **0.94** |
| 6 | 381.6 | 43.9 | 0.210 | 0.80 |
| 7 | 346.9 | 34.7 | 0.221 | 0.84 |
| 8 | 324.2 | 22.8 | 0.204 | 0.56 |
| 9 | 311.4 | 12.7 | 0.202 | 0.62 |
| 10 | 294.0 | 17.5 | 0.191 | 0.53 |

**Chosen k = 5**, because three signals agree:

- **Elbow:** inertia falls by 174, 112, 92 and 77 on the way to k = 5, then by only 44, 35 and 23. The curve bends at 5.
- **Silhouette:** 0.225 at k = 5 is the highest of k = 2–10.
- **Stability:** at k = 5, ten random seeds find almost the same groups (worst ARI 0.94). At k = 3 and 4 the groups change with the seed (0.58 and 0.64), so names given to them would be luck.

**K-Means vs a second method**, both with k = 5 on the same scaled features:

| Model | Silhouette (higher is better) | Davies-Bouldin (lower is better) | Notes |
|---|---|---|---|
| Agglomerative clustering (Ward) | 0.183 | 1.370 | no centres, no random start; cannot place a new song |
| _Final model:_ **K-Means** | **0.225** | **1.224** | better on both measures; stable across seeds |

The two methods agree only partly (adjusted Rand index 0.256): one group, the modern-sound songs, mostly carries over, and the rest is cut along different lines.

#### The five moods

**Cluster profiles.** The mean of each audio feature per cluster. Clustering used the first five; the other four only describe the clusters.

| Cluster | Mood (our name) | Songs | Danceability | Energy | Valence | Acousticness | Tempo (BPM) | Silhouette |
|---|---|---|---|---|---|---|---|---|
| 0 | 🌙 Soulful & melancholic | 39 | 0.47 | **0.30** | **0.48** | 0.94 | 106.7 | 0.177 |
| 1 | 🌹 Slow romantic | 43 | 0.40 | **0.59** | 0.66 | 0.85 | **89.4** | 0.241 |
| 2 | 🎉 Upbeat & playful | 43 | **0.57** | 0.46 | **0.81** | 0.90 | 120.3 | 0.290 |
| 3 | 🎛️ Modern studio sound | 14 | 0.51 | 0.50 | 0.59 | **0.46** | 109.3 | 0.196 |
| 4 | 🌊 Lilting & swaying | 37 | **0.36** | 0.52 | 0.58 | 0.86 | **152.8** | 0.193 |
| | _All songs_ | 176 | 0.46 | 0.47 | 0.63 | 0.85 | 115.7 | 0.225 |

Bold marks the values that define each mood. The Silhouette column is the average over the cluster's songs; the _All songs_ row gives the overall score.

How we read them:

- **Soulful & melancholic:** quiet, acoustic, sad or wistful (*Rajnigandha Phool Tumhare*, *Tum Mujhe Yun Bhula Na Paoge*).
- **Upbeat & playful:** the happiest, most danceable songs (*Jane Na Nazar Pehchane Jigar*, *Aa Aa Bhi Ja*); the most clearly separated cluster.
- **Modern studio sound:** far less acoustic than the rest, and 10 of its 14 songs are dated 1990 or later. This cluster is about **production** (electric instruments, newer mixes), not mood, and we named it that way.
- **Lilting & swaying:** a fast measured tempo but hard to dance to. 51% of these songs are in **3/4 time**, against at most 21% in any other cluster, so the "fast" tempo is probably Spotify counting the quick pulse of a swinging rhythm.
- **Slow romantic:** the slowest tempo with above-average energy, a slow beat with a full orchestral sound, often romantic duets (*Kitna Pyara Wada Hai*, *Vada Karo Jaanam*).

<details>
<summary><b>Loudness, speechiness, instrumentalness and liveness per cluster</b></summary>

| Cluster | Mood (our name) | Loudness (dB) | Speechiness | Instrumentalness | Liveness |
|---|---|---|---|---|---|
| 0 | 🌙 Soulful & melancholic | -12.2 | 0.05 | 0.11 | 0.20 |
| 1 | 🌹 Slow romantic | -7.9 | 0.06 | 0.08 | 0.30 |
| 2 | 🎉 Upbeat & playful | -9.7 | 0.07 | 0.08 | 0.19 |
| 3 | 🎛️ Modern studio sound | -9.1 | 0.03 | 0.03 | 0.21 |
| 4 | 🌊 Lilting & swaying | -9.0 | 0.06 | 0.08 | 0.26 |
| | _All songs_ | -9.6 | 0.06 | 0.08 | 0.24 |

</details>

#### Mood across her career

Share of each era's songs; the 1950s have 12 songs and the 1980s 10.

| Era | Songs | Soulful | Upbeat | Modern sound | Lilting | Slow romantic |
|---|---|---|---|---|---|---|
| 1950s | 12 | **42%** | 33% | 8% | 0% | 17% |
| 1960s | 53 | 21% | **36%** | 0% | 30% | 13% |
| 1970s | 45 | 20% | 18% | 0% | 20% | **42%** |
| 1980s | 10 | 30% | 0% | 30% | 10% | 30% |
| 1990+ (mostly re-issues) | 56 | 20% | 21% | 18% | 20% | 21% |

In this sample, the 1960s are the most upbeat and lilting decade, the 1970s turn to slow romantic songs, and the modern studio sound appears in the 1980s. The re-issue bucket is an even mix, as expected from compilations of every decade.

**PCA:** two axes keep 55% of the spread (28% + 27%). PC1 is mostly danceability and valence, PC2 mostly energy against acousticness. Tempo barely shows, so the lilting and slow-romantic songs overlap on the map although K-Means keeps them apart in five dimensions.

### Lesson track: 286 Nigerian songs, 3 genres

| Set-up | Chosen k | Why that k | Silhouette | Matched accuracy vs genre | ARI vs genre |
|---|---|---|---|---|---|
| _Baseline:_ every song "afro dancehall" | – | – | – | 0.720 | 0 |
| Lesson: genre as an input, unscaled | 3 | the lesson's elbow bends at 3 (and there are 3 genres) | **0.547** | 0.392 (lesson's check: 111 of 286 = 0.39) | 0.018 |
| Ours: no genre, scaled | 3 | silhouette is flat for k = 2–5 (0.226, 0.223, 0.222, 0.224), so we kept 3 to compare with the genres | 0.223 | 0.559 | 0.096 |

The lesson's 0.547 matches the official solution (0.5467), and its three clusters are popularity bands (1–20, 21–42, 43–73). Our scaled version uses every feature: popular songs · loud and energetic songs · quieter, more acoustic songs.

The lesson's high silhouette comes from one wide column: popularity (0–73) decides the clusters on its own because nothing is scaled. Once every feature counts equally, the silhouette falls to 0.22 and the elbow flattens, which shows these songs form one overlapping cloud. Neither clustering matches the genres (ARI ≤ 0.10), and it needn't: clusters describe how songs sound, genres describe the artist.

<details>
<summary><b>Compared with the official solution notebooks</b></summary>

The solution puts the encoded genre (the answer it later scores against) into the inputs, never scales, and scores "accuracy" with `sum(y == labels)`, which compares arbitrary cluster numbers with genre numbers. Its final K-Means has no `random_state`, and three calls no longer work in pandas 3 / seaborn 0.13 (`df.corr()`, positional `sns.lineplot`, `FacetGrid(size=)`). The full table is at the end of notebook 01, "Differences vs official solution".

</details>

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| K-Means and choosing k | Group by nearest centre; pick k with several signals | [Guide: module 05](../docs/ML_JOURNEY_GUIDE.md#module-05-lata-sur-sangam) |
| Silhouette | Is a song closer to its own group than to the next one? | [Guide: metrics](../docs/ML_JOURNEY_GUIDE.md#25-metrics-cheat-sheet) |
| Scaling | Stop one wide column from deciding everything | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| PCA and agglomerative clustering | A map for drawing, and a second opinion | [Guide: module 05](../docs/ML_JOURNEY_GUIDE.md#module-05-lata-sur-sangam) |
| Unsupervised learning | Learning without given answers | [Guide: ML types](../docs/ML_JOURNEY_GUIDE.md#23-the-map-of-ml-types) |

## Limitations and honest notes

- **The clusters are unsupervised.** Nobody labelled these songs, so there is no accuracy to report. The silhouette of 0.225 says the moods **overlap**: Lata's songs form one continuous cloud, and many sit on a border. A second method (agglomerative) agreed only partly (ARI 0.256).
- **The mood names are our interpretation.** K-Means returns cluster numbers. We named each cluster from its average features, and one name ("Modern studio sound") describes production rather than feeling. Nothing here reads the lyrics or knows what a song is about, so a "romantic" cluster is a guess from the sound.
- **Spotify's features are approximations.** Danceability, energy, valence and acousticness are estimates from Spotify's own models, trained mostly on Western pop. The tempo of a 3/4 or rubato film song can be measured at double speed.
- **Release dates are often re-issue dates**, so the career chart only uses decades up to the 1980s, and two of those decades have about 10 songs each.
- **A small, hand-picked sample.** 176 songs from a singer who recorded thousands, chosen by the dataset's author. The results describe this dataset, not her whole career. One song appears twice (original and re-issue).

## Tech stack

| Area | Tools |
|---|---|
| Model and data | scikit-learn, pandas, NumPy, joblib |
| App | Streamlit, Plotly, Streamlit Community Cloud |
| Notebooks | Jupyter, Matplotlib, Seaborn |

## Run locally

Requires Python 3.12.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r 05-clustering/requirements.txt
streamlit run 05-clustering/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 05-clustering/requirements.txt
streamlit run 05-clustering/app.py
```

**Retrain:** also run `pip install -r requirements-dev.txt`, then run the notebooks in `05-clustering/notebooks/` top to bottom with the virtual environment active. Notebook 02 writes the scaler, model, PCA and `mood_card.json` to `05-clustering/models/`. Both notebooks run from the committed CSVs; nothing needs downloading.

### Tests

They need no browser and no network. `test_app.py` also runs the app with every remote connection blocked. The same commands work in PowerShell and bash:

```bash
python 05-clustering/tests/test_src.py
python 05-clustering/tests/test_app.py
```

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

## Credits

- **Curriculum, lesson structure and Nigerian songs dataset:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License); the songs were originally [shared on Kaggle](https://www.kaggle.com/sootersaalu/nigerian-songs-spotify).
- **Lata Mangeshkar songs:** [Lata Mangeshkar Songs on Spotify](https://www.kaggle.com/datasets/rprkh15/lata-mangeshkar-songs-on-spotify) by Rahil Parikh (CC0: Public Domain), with the lyrics column removed. Audio features by Spotify.
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
- **Author:** [Bhavesh Patil](https://github.com/bhaveshvinodpatil20)
- Built with [Raj Patil](https://github.com/rajpatil1390) (pair programming)
