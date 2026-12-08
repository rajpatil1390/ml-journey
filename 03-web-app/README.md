# Fasal Salah

> Which crop suits this field? Indian farmers enter soil nutrients (N, P, K), pH and weather, and get the three crops that suit it best, named in English and Hindi (Rice / चावल). *Fasal salah* (फ़सल सलाह) means "crop advice".

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://fasal-salah.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.1-000000?logo=flask&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 03: Web App**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://fasal-salah.streamlit.app/)

<img src="screenshot.png" width="460" alt="Screenshot of the Fasal Salah app recommending rice for a wet kharif field">

_Screenshot of the Streamlit app running locally._

## Highlights

- **Strong on held-out rows:** the random forest reaches 0.993 test accuracy and macro F1, with 3 of 440 held-out fields wrong.
- **Honest about why:** the dataset is synthetic, so the score says how well the model separates *this* dataset, not how it would do on new farms.
- **One model, two web apps:** the same saved model runs in Flask (as in the lesson) and in Streamlit (deployed).
- **A version bug caught by the model card:** the first training run silently used scikit-learn 1.9.0 instead of 1.9.1.

## How it works

```mermaid
flowchart LR
    D["Crop dataset<br/>2,200 rows, 22 crops"] --> S["Stratified 80/20 split"]
    S --> CV["5-fold CV:<br/>logistic regression, KNN, random forest"]
    CV --> B["Random forest wins"]
    B --> T["One check on 440 test rows"]
    T --> R["Refit on all rows"]
    R --> J["crop_model.joblib<br/>+ label encoder + model card"]
    J --> ST["Streamlit app, deployed"]
    J --> FL["Flask app, local"]
    ST --> O["Top 3 crops<br/>English + Hindi"]
```

## Problem and why it matters

Choosing a crop that suits the soil and climate is one of the biggest decisions an Indian farmer makes each season, and soil test values are increasingly available through Soil Health Cards. Given the soil test and the season's temperature, humidity and rainfall, which crop should the farmer sow? This is a **multi-class classification** problem (22 crops), and the module's real topic is the **web app** around it: saving a trained model and serving it to users through a form.

## Dataset

| | India track | Lesson track |
|---|---|---|
| **Dataset** | [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset/data) (`data/Crop_recommendation.csv`, committed) | UFO sightings ([`ufos.csv`](https://github.com/microsoft/ML-For-Beginners/blob/main/3-Web-App/1-Web-App/data/ufos.csv), 80,332 reports; not committed, see below) |
| **Origin** | Atharva Ingle on Kaggle, built by augmenting public Indian rainfall, climate and fertiliser data; [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0) | [NUFORC](https://nuforc.org), the National UFO Reporting Center |
| **Provided by** | Kaggle (downloaded, unchanged) | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/3-Web-App/1-Web-App) (MIT License) |
| **Size** | 2,200 rows × 8 columns; no missing values or duplicates; 22 crops × 100 rows each | 25,863 rows × 4 columns after cleaning (sightings of 1–60 seconds with a country) |
| **Target** | `label`, one of 22 crops (rice, maize, chickpea, … coffee) | `Country`, one of 5 (au, ca, de, gb, us) |
| **In this repo?** | Yes, unchanged | No. The notebook loads it from the source (see below) |

Inputs of the India track: `N`, `P`, `K` (ratios of nitrogen, phosphorus and potassium content in the soil, as the dataset states; no unit given), `temperature` (°C), `humidity` (relative, %), `ph` (soil pH) and `rainfall` (mm).

**Credit and license:** the crop dataset is the [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset/data) by Atharva Ingle, published on Kaggle under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0). That license allows redistribution with attribution and a copy of or link to the license, so the unchanged CSV is committed in `data/`.

<details>
<summary><b>Where the UFO data comes from</b></summary>

**Where the UFO data comes from:** `ufos.csv` (14 MB) is not committed; `data/ufos.csv` is git-ignored (`03-web-app/.gitignore`). `notebooks/01_ufo_lesson.ipynb` reads it from the read-only ML-For-Beginners clone next to this repo (`../ML-For-Beginners/3-Web-App/1-Web-App/data/ufos.csv`, seen from the repo root) when that exists. Otherwise it downloads the same file from [GitHub](https://raw.githubusercontent.com/microsoft/ML-For-Beginners/main/3-Web-App/1-Web-App/data/ufos.csv), so the notebook also runs without the clone, given an internet connection. Dataset and lesson material credited to the [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) curriculum by Microsoft.

</details>

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | The ML-For-Beginners [Web App lesson](https://github.com/microsoft/ML-For-Beginners/tree/main/3-Web-App/1-Web-App): clean UFO sightings, train a logistic regression, pickle it, and serve it from a web app | The same notebook → saved model → web app pattern for a crop recommender, once in Flask and once in Streamlit |
| **Models compared** | Logistic regression against "always us" and the official solution | Logistic regression, KNN (k=5), random forest (300 trees) |
| **In the app** | Not used | Random forest |

<details>
<summary><b>India track, step by step</b></summary>

**India track** (`notebooks/02_crop_model.ipynb`, reusable code in `src/`):

1. **Explore and clean:** the data is already clean and perfectly balanced. Boxplots per crop show the signal: apple and grapes need very high P (about 135) and K (about 200), chickpea and kidney beans grow below 25% humidity, rice has the most rain (median about 230 mm). Only P and K are correlated (0.74).
2. **Features:** all seven numeric inputs as they are. Crop names become numbers 0–21 with a `LabelEncoder`, saved with the model so every app decodes predictions the same way.
3. **Models:** Logistic Regression and KNN (k=5), each with a `StandardScaler` inside a `Pipeline`, and a Random Forest (300 trees, no scaling needed).
4. **Evaluate:** stratified 80/20 split (20 test rows per crop), then stratified 5-fold cross-validation on the training part to choose the model, accuracy and macro F1. The winner is scored once on the test set, with a confusion matrix, impurity importance and permutation importance.
5. **Ship:** the Random Forest is refitted on all 2,200 rows and saved with joblib to `models/crop_model.joblib`, with `models/label_encoder.joblib` and a `models/model_card.json` (scores and scikit-learn version). `app.py` serves it on Streamlit Community Cloud; `flask_app/` serves it locally with Flask.

</details>

<details>
<summary><b>Lesson track, step by step</b></summary>

**Lesson track** (`notebooks/01_ufo_lesson.ipynb`): same cleaning as the lesson (drop gaps, keep 1–60 second sightings), `LabelEncoder` for the country, 80/20 split, logistic regression, then `pickle` to `models/ufo-model.pkl` and a test prediction from the reloaded model. The notebook ends with a "Differences vs official solution" section.

</details>

## Results

### India track: crop recommender

22 balanced classes (chance level 4.5%).

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline:_ Logistic Regression (scaled) | 5-fold CV accuracy / macro F1 | 0.968 ± 0.007 / 0.968 | linear boundaries only |
| KNN, k=5 (scaled) | 5-fold CV accuracy / macro F1 | 0.965 ± 0.012 / 0.965 | most variable across folds |
| Random Forest, 300 trees | 5-fold CV accuracy / macro F1 | **0.994 ± 0.006 / 0.994** | best CV score, chosen |
| _Final model:_ Random Forest | test accuracy / macro F1 | **0.993 / 0.993** | 3 of 440 held-out fields wrong; refitted on all rows for the app |

**In plain English:** the forest's three test mistakes are between crops that grow in similar conditions: rice taken for jute (both need heavy rain and warmth), lentil for moth bean, and one black gram field for maize. Permutation importance (accuracy drop when a feature is shuffled) ranks humidity (0.31), N (0.21), rainfall (0.17), K (0.16) and P (0.12) far above pH (0.01) and temperature (0.005). The lesson has no crop solution to compare with; the comparison below is for the lesson track.

### Lesson track: UFO country

Compared with the lesson's `/solution` on the same cleaning and split.

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline:_ always "us" | test accuracy | 0.917 | the US has 91% of the sightings |
| Logistic regression, official `/solution` | test accuracy / macro F1 | 0.951 / 0.60 | 2019, scikit-learn 0.21, `liblinear` one-vs-rest; Canada recall 0.02 |
| _Final model:_ logistic regression, ours | test accuracy / macro F1 | **0.970 / 0.92** | `lbfgs` multinomial, `max_iter=1000`; Canada recall 0.46 |

**In plain English:** the baseline row shows why accuracy alone flatters this model: Canada, right above the US on the map, is still missed half the time. Our gain over the solution comes from the newer multinomial solver, not a different model.

Other differences: we keep the fitted `LabelEncoder` and decode with `inverse_transform` instead of a hard-coded country list, predict from a DataFrame with the training column names, close the pickle file with `with`, and read the form fields by name in our Flask app instead of by their order.

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| Random forest, KNN | Many trees vote, or copy the most similar fields | [Guide: module 03](../docs/ML_JOURNEY_GUIDE.md#module-03-fasal-salah) |
| Permutation importance | Shuffle a column and see how much the score drops | [Guide: module 03](../docs/ML_JOURNEY_GUIDE.md#module-03-fasal-salah) |
| Cross-validation and scaling | Compare models fairly; put features on the same footing | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| Accuracy and macro F1 | When accuracy is fair, and when it flatters | [Guide: metrics](../docs/ML_JOURNEY_GUIDE.md#25-metrics-cheat-sheet) |
| Deployment | From a saved model to a live app | [Guide: deployment](../docs/ML_JOURNEY_GUIDE.md#44-deployment-on-streamlit-community-cloud) |

## Limitations and honest notes

- **Small dataset.** 2,200 rows, 100 per crop, is little for 22 classes and 7 inputs. The scores come from rows drawn from the same source, so they say how well the model separates *this* dataset, not how it would do on new farms.
- **Synthetic, not real-field data.** The dataset was built by augmenting public rainfall, climate and fertiliser data for India, not by measuring real fields and recording what grew well. Real fields are messier: soil tests vary, seasons overlap, and many fields suit several crops. That is why the probabilities here are so confident (often 98–100%) and the test accuracy is near perfect.
- **Unclear units.** N, P and K are only described as "ratios" in the soil; they do not match Soil Health Card values in kg/ha, and the rainfall period is not stated. Users cannot simply type in their own soil report.
- **Missing context.** The model ignores season (kharif, rabi, zaid), irrigation, region, market prices and what neighbours grow. It is a learning project, not agronomic advice: farmers should check with their Soil Health Card and local Krishi Vigyan Kendra.

## Tech stack

| Area | Tools |
|---|---|
| Model and data | scikit-learn, pandas, NumPy, joblib, pickle |
| Apps | Streamlit (deployed on Streamlit Community Cloud), Flask (local) |
| Notebooks | Jupyter, Matplotlib |

## Run locally

Requires Python 3.12.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r 03-web-app/requirements.txt
streamlit run 03-web-app/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 03-web-app/requirements.txt
streamlit run 03-web-app/app.py
```

**The Flask version** (lesson pattern, local only):

```bash
pip install -r 03-web-app/flask_app/requirements.txt
python 03-web-app/flask_app/app.py      # then open http://127.0.0.1:5000
```

**Retrain:** also run `pip install -r requirements-dev.txt`, then run the notebook in `03-web-app/notebooks/` top to bottom with the virtual environment active. It writes the model to `03-web-app/models/`. The lesson notebook needs either the `../ML-For-Beginners` clone or an internet connection for `ufos.csv` (see [Dataset](#dataset)).

### Tests

Streamlit AppTest and the Flask test client, no browser needed. The same commands work in PowerShell and bash:

```bash
python 03-web-app/tests/test_app.py
python 03-web-app/tests/test_flask_app.py
```

## Project structure

```text
03-web-app/
├── app.py             # Streamlit app (deployed); loads the saved model from models/
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── .streamlit/        # config.toml: saffron and green theme
├── flask_app/         # Flask version: app.py, templates/, static/css/, requirements.txt
├── notebooks/         # 01_ufo_lesson (lesson track), 02_crop_model (India track)
├── data/              # Crop_recommendation.csv (Kaggle); ufos.csv is git-ignored, see Dataset
├── src/               # crops.py (inputs, ranges, English + Hindi names), model.py (models, save/load)
├── models/            # crop_model, label_encoder, model_card.json; ufo-model.pkl from the lesson
└── tests/             # AppTest tests for app.py, Flask test-client tests for flask_app/
```

## What I learned

- **The hand-over is the hard part.** A web app only works if it builds the input row exactly as the model was trained: same columns, same order, same label encoding. Saving the `LabelEncoder` and keeping the input definitions in `src/crops.py` lets the notebook, Flask and Streamlit all agree.
- **High accuracy can hide problems.** The UFO model's 97% sounds great until you see that always answering "us" already gets 92% and Canada is missed half the time. On the crop data, 99% says more about a tidy, augmented dataset than about real farms.
- **A pickle must load in the same scikit-learn version.** The first training run silently used the system Python (scikit-learn 1.9.0) instead of the project's virtual environment (1.9.1), because the Jupyter kernel started a bare `python`. The model card's version field caught it; re-running with the environment active fixed it.

## Credits

- **Curriculum, lesson structure and UFO dataset:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License). UFO sightings originally from [NUFORC](https://nuforc.org).
- **Crop dataset:** [Crop Recommendation Dataset](https://www.kaggle.com/datasets/atharvaingle/crop-recommendation-dataset/data) by Atharva Ingle (Apache License 2.0).
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
- **Author:** [Bhavesh Patil](https://github.com/bhaveshvinodpatil20)
- Built with [Raj Patil](https://github.com/rajpatil1390) (pair programming)
