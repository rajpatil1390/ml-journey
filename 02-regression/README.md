# Pumpkin Price Predictor

> What will a bushel of pumpkins cost? This app predicts the wholesale price from the date, variety, city and package, and guesses whether a pumpkin is white or orange. Every Indian mandi asks the same question; this module answers it on the lesson's US data.

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://ml-journey-pumpkin.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 02: Regression**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://ml-journey-pumpkin.streamlit.app/)

## Highlights

- **Accurate on unseen data:** the final model misses by US$ 1.49 per bushel on average and explains 96% of the price variance on held-out rows.
- **Chosen by cross-validation, not by luck:** CV shows the polynomial models overfitting with the middle feature sets, which a single test split hides.
- **Leakage checked:** encoders are fitted on training rows only, and we report that `Package` is both an input and part of the target's conversion.
- **Compared with the official solution:** RMSE 2.26 vs 2.23, with R² measured on held-out rows instead of training rows.

## How it works

```mermaid
flowchart LR
    A["USDA market reports<br/>1,757 rows"] --> B["Clean: bushel packages only<br/>price per bushel"]
    B --> C["415 rows<br/>date, variety, city, package"]
    C --> D["Ten models compared<br/>5-fold CV"]
    D --> E["Polynomial model<br/>lowest CV RMSE"]
    A --> F["991 rows<br/>with every field"]
    F --> G["Logistic regression<br/>white or orange"]
    E --> H["joblib bundles"]
    G --> H
    H --> I["Streamlit app<br/>two tabs"]
```

## Problem and why it matters

Someone stocking a pumpkin patch or a farm shop wants to know what a bushel of pumpkins will cost, depending on when, where and what they buy. Price is a number, so this is a **regression** problem: we predict US$ per bushel from the sale date, variety, city and package. The app's second tab answers a smaller question from lesson 4, white or orange, with logistic regression, a classification method that the curriculum teaches with the regression lessons.

## Dataset

| | |
|---|---|
| **Dataset** | [US pumpkin prices](https://www.kaggle.com/usda/a-year-of-pumpkin-prices) (`US-pumpkins.csv`) |
| **Origin** | USDA Specialty Crops Terminal Markets Standard Reports (public domain) |
| **Provided by** | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/2-Regression) (MIT License) |
| **Size** | 1,757 raw rows × 26 columns. Price model: 415 rows × 8 columns (bushel packages only). Color model: 991 rows × 6 columns (rows with every field). |
| **Target** | `Price`, US$ per bushel (average of the low and high price). Color model: `Color`, white (1) or orange (0). |
| **In this repo?** | Yes. The data is public domain, so nothing needs downloading |

`data/US-pumpkins.csv` is copied unchanged from `2-Regression/data/` in ML-For-Beginners. Dataset and lesson material credited to the [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) curriculum by Microsoft.

## Approach

This module has only the **lesson track** (lessons 1–4); the India tracks start with module 03. We compare ten price models, from "date only" to "date + variety + city + package", each linear and polynomial, plus two color models.

<details>
<summary><b>Step by step</b></summary>

1. **Explore and clean:** keep only bushel packages (bins and per-pound sales can't be compared), average the low and high price, convert every price to US$ per bushel (1 1/9 bushel cartons ÷ 1.111, half-bushels × 2), add `Month` and `DayOfYear`, and drop rows with gaps. That leaves 415 reports from late August to mid December. Price barely correlates with the date (r ≈ −0.17), but it clusters clearly by variety, and half-bushel cartons cost about twice as much per bushel because they hold miniature pumpkins. The cleaning lives in `src/data.py`, so the notebooks, the training script and the app share it.
2. **Features:** `DayOfYear` as a number, and `Variety`, `City` and `Package` one-hot encoded with scikit-learn's `OneHotEncoder` inside the pipeline, so the app encodes a typed-in row exactly as the training data was. For the color model, `Item Size` is ordinal-encoded (sml < … < exjbo) and `City Name`, `Package`, `Variety` and `Origin` are one-hot encoded.
3. **Models:** a simple linear regression on the date first (the lesson's baseline), then a degree-2 polynomial version. We then add Variety, City and Package step by step, ten models in all. For color, a logistic regression, compared with a class-balanced version.
4. **Evaluate:** one 80/20 train/test split (`random_state=0`). MAE, RMSE and R² on the test rows, plus 5-fold cross-validated RMSE on the training rows, which is what we use to pick the model. The color model uses a stratified split and is scored with a classification report, a confusion matrix and ROC AUC.
5. **Ship:** `python -m src.train` picks the price model with the lowest CV RMSE and refits both models on all their rows. It saves each one to `models/` with joblib as a bundle: the pipeline plus the app's dropdown options, the date range, the test scores and the scikit-learn version. `app.py` serves them in two tabs on Streamlit Community Cloud.

</details>

## Results

Price models, scored on the same 20% test split (MAE and RMSE in US$ per bushel):

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline:_ date only, linear (pie pumpkins, as in the lesson) | MAE / RMSE / R² | 2.19 / 2.76 / 0.10 | 144 pie-type rows |
| Date only, linear (all varieties) | MAE / RMSE / R² | 9.44 / 10.66 / 0.03 | the date alone explains almost nothing |
| Date + one-hot Variety, linear | MAE / RMSE / R² | 3.37 / 5.26 / 0.77 | variety is the biggest single driver |
| Date + one-hot Variety + City, linear | MAE / RMSE / R² | 2.57 / 4.03 / 0.86 | |
| Date + one-hot Variety + City + Package, linear | MAE / RMSE / R² | 1.91 / 2.85 / 0.93 | |
| _Final price model:_ date + Variety + City + Package, polynomial (degree 2) | MAE / RMSE / R² | **1.49 / 2.26 / 0.96** | lowest 5-fold CV RMSE (2.39); used in the app |
| _Color model:_ logistic regression | accuracy / white F1 / ROC AUC | **0.945 / 0.807 / 0.977** | white precision 0.885, recall 0.742; used in the app |
| Color, `class_weight="balanced"` | accuracy / white F1 / ROC AUC | 0.910 / 0.769 / 0.974 | finds 97% of white pumpkins, but only 64% of its white calls are right |

**In plain English:** the final price model misses by US$ 1.49 per bushel on average and explains 96% of the price variance on reports it never saw during training. Its RMSE is within a few cents of the lesson's `/solution` (2.26 vs 2.23). The solution prints R² on its *training* rows (0.97), while ours comes from held-out rows.

<details>
<summary><b>Other differences from the official solution</b></summary>

Details are in the last cell of each notebook.

- **Per-bushel price:** the 3-Linear solution divides 1 1/9 bushel prices by 1.1, while the lesson text uses 1.111, as we do.
- **Model choice:** we choose by cross-validation. CV shows the polynomial models overfitting with the middle feature sets, which a single test split hides.
- **Encoding:** we use `OneHotEncoder` and `DayOfYear` inside a pipeline, where the solution uses `pd.get_dummies` and `Month`.
- **Color model:** the encoders and the model sit in one pipeline fitted on training rows only, with a stratified split. The solution encodes all rows before splitting. Its scores are 0.92 accuracy, 0.75 white F1 and 0.975 AUC on a different, unstratified split.

</details>

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| Linear and polynomial regression | A straight line, or a curve with cross terms, through the data | [Guide: module 02](../docs/ML_JOURNEY_GUIDE.md#module-02-pumpkin-price-predictor) |
| One-hot encoding and pipelines | Turn words into 0/1 columns, the same way in training and in the app | [Guide: module 02](../docs/ML_JOURNEY_GUIDE.md#module-02-pumpkin-price-predictor) |
| Cross-validation and overfitting | Test on several splits to catch a model that learns noise | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| Data leakage | The model sees information it should not have | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| MAE, RMSE, R², precision, recall, ROC AUC | How to score numbers and yes/no answers | [Guide: metrics](../docs/ML_JOURNEY_GUIDE.md#25-metrics-cheat-sheet) |

## Limitations and honest notes

- **Package is both a feature and part of the target's conversion.** The per-bushel price is computed from the package size (÷ 1.111 for 1 1/9 bushel, × 2 for half-bushels), and `Package` is also a model input. So part of Package's effect, and of the R² gain when it is added (0.86 → 0.93 for the linear model), comes from that conversion rather than from what buyers actually pay.
- **The dataset is small and US-only.** There are 1,757 raw rows, of which 415 are used for price and 991 for color, all from USDA reports for US city markets in 2016–2017. The price model only saw late August to mid December. Expect weaker results for other countries, years or seasons, and for rare variety, city and package combinations.

## Tech stack

| Area | Tools |
|---|---|
| Model and data | scikit-learn, pandas, NumPy, joblib |
| App | Streamlit, Streamlit Community Cloud |
| Notebooks | Jupyter, Matplotlib |

## Run locally

Requires Python 3.12.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r 02-regression/requirements.txt
streamlit run 02-regression/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 02-regression/requirements.txt
streamlit run 02-regression/app.py
```

**Retrain:** also run `pip install -r requirements-dev.txt`. The notebooks in `02-regression/notebooks/` run top to bottom and explore the data and models. Then run `cd 02-regression` and `python -m src.train`, which writes `models/price_model.joblib` and `models/color_model.joblib`.

### Tests

Unit tests and Streamlit AppTest, no browser and no network needed. CI runs them on every pull request that changes this module. The same commands work in PowerShell and bash:

```bash
python 02-regression/tests/test_src.py
python 02-regression/tests/test_app.py
```

## Project structure

```text
02-regression/
├── app.py             # Streamlit app: "Price predictor" and "Color classifier" tabs
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── notebooks/
│   ├── 01_tools.ipynb                 # lesson 1: scikit-learn basics, diabetes data, simple linear regression
│   ├── 02_pumpkin_regression.ipynb    # lessons 2–3: cleaning, linear vs polynomial, one-hot feature comparison
│   └── 03_pumpkin_logistic.ipynb      # lesson 4: logistic regression, confusion matrix, ROC curve
├── data/
│   └── US-pumpkins.csv                # raw USDA data from ML-For-Beginners
├── src/
│   ├── data.py        # loading, cleaning, one-row input frames for the app
│   ├── models.py      # pipelines, metrics, the price-model comparison
│   └── train.py       # `python -m src.train`: trains and saves both models
├── models/
│   ├── price_model.joblib   # polynomial regression bundle
│   └── color_model.joblib   # logistic regression bundle
└── tests/             # unit tests for src/ and models/, offline AppTest tests for app.py
```

## What I learned

- **Polynomial features on one-hot columns are interactions.** Squaring a 0/1 column gives the same column, so "Variety, polynomial" scored exactly like "Variety, linear". The real gain came from cross terms such as "this variety in this city".
- **Packaging mattered as much as the date didn't.** Half-bushel cartons cost about US$ 34 per bushel against about US$ 16 for 1 1/9 bushel cartons, because they hold miniature pumpkins. The date on its own explained only 3% of the price variance.
- **One lucky test split can mislead.** For two feature sets the polynomial model beat the linear one on the test rows but lost in 5-fold cross-validation: it was fitting noise. We now choose models by CV and report test scores separately, instead of the training-row R² the lesson prints.
- **A mistake we fixed:** the first version of the app opened on a variety, city and package combination that never appears in the data. We now save the most common real combination with the model and start the app from it, and the app flags any unseen combination.

## Credits

- **Curriculum, lesson structure and dataset:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License). Data: USDA Specialty Crops Terminal Markets Standard Reports (public domain).
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
- **Author:** [Raj Patil](https://github.com/rajpatil1390)
- Built with [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) (pair programming)
