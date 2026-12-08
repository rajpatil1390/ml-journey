# Desi Dish Detective

> Give it your ingredients, in English or Hindi, and it guesses the cuisine (Indian, Chinese, Japanese, Korean or Thai). If the dish is Indian, it also guesses the region and whether it is vegetarian, and shows which ingredients pushed each guess.

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://desi-dish-detective.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-1.32-005CED?logo=onnx&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 04: Classification**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://desi-dish-detective.streamlit.app/)

<img src="screenshot.png" width="420" alt="Screenshot of Desi Dish Detective: paneer butter masala ingredients typed in Hindi, predicted Indian 99%, North 98%, vegetarian, with the ingredients behind each guess">

_Screenshot of the Streamlit app running locally._

## Highlights

- **Found a leak in the lesson's method:** SMOTE before the split inflates macro F1 by 0.05 to 0.09 for every model except AdaBoost, and it changes the winner.
- **Indian dishes are recognised best:** recall 0.96, F1 0.94 on real recipes.
- **Honest about a tie:** the veg model (0.966 macro F1) is not measurably better than a one-line keyword rule (0.958), and the app says so.
- **Licence respected:** Indian Food 101 is not openly licensed, so only the trained models are in this repo, never the data.

## How it works

```mermaid
flowchart TD
    U["Your ingredients<br/>English, Hindi or Devanagari"] --> N["Normalise<br/>dahi to yogurt, haldi to turmeric"]
    N --> S1["Stage 1: cuisine model, ONNX<br/>trained on 2,448 lesson recipes"]
    S1 -->|not Indian| R1["Show the cuisine"]
    S1 -->|Indian| S2["Stage 2: two models<br/>trained on 241 and 255 dishes"]
    S2 --> REG["Region<br/>logistic regression"]
    S2 --> VEG["Veg or non-veg<br/>random forest + meat, fish, egg flag"]
    REG --> W["Why this prediction?<br/>read from the models"]
    VEG --> W
```

## Problem and why it matters

"I have paneer, tomato, cream and garam masala: what am I making, and is it veg?" Cuisine and region are **multi-class classification** (five cuisines, six regions); veg vs non-veg is **binary classification**. The app also shows the limits of the data honestly: the cuisine data has no column for staples like sugar, salt or jaggery, and Indian Food 101 has only 255 dishes.

## Dataset

| | Lesson track | India track |
|---|---|---|
| **Dataset** | Asian and Indian cuisines: `data/cuisines.csv` (raw), `data/cleaned_cuisines.csv` (the lesson's SMOTE output, used only to check our cleaning) | [Indian Food 101](https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101) (`indian_food.csv`, **not committed**, see below) |
| **Origin** | Recipes from [Kaggle](https://www.kaggle.com/hoandan/asian-and-indian-cuisines), as credited by the lesson | Neha Prabhavalkar on Kaggle (version 2, 30 Sep 2020), compiled from Wikipedia, Hebbar's Kitchen and Archana's Kitchen; licence **"Data files © Original Authors"** |
| **Provided by** | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/4-Classification) (MIT License), copied unchanged | Kaggle, downloaded by hand and used only to train the models locally; not redistributed |
| **Size** | 2,448 recipes × 380 ingredient columns after cleaning (Korean 799, Indian 598, Chinese 442, Japanese 320, Thai 289) | 255 dishes × 9 columns; 365 raw ingredient spellings → 190 canonical ingredients; 14 dishes have no region |
| **Target** | `cuisine`: chinese, indian, japanese, korean, thai | `diet` (226 vegetarian, 29 non vegetarian) and `region` (West 74, South 59, North 49, East 31, North East 25, Central 3) |
| **In this repo?** | Yes, both files | **No, download only.** Only the trained models are committed |

### Licence of Indian Food 101

Its [Kaggle page](https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101) gives the licence as **"Data files © Original Authors"** (Kaggle's licence id `copyright-authors`). That is not an open licence: it grants no right to redistribute the data. So:

- **The data is not redistributed.** `data/indian_food.csv` is git-ignored (`04-classification/.gitignore`) and has never been committed.
- **The models are trained locally on it.** Notebook 02 (or `python -m src.train indian`) reads your local copy and saves only the results of training in `models/`:
  - `veg_model.joblib` and `region_model.joblib`: the trained models.
  - `indian_card.json`: cross-validation scores, class names and the 190 canonical ingredient names the models know.

  No dish names, rows or lookup tables are saved. An earlier version of this branch committed a small dish lookup; it has been removed from the branch and its history.
- **The app ships nothing from the dataset.** It needs only those models, so it runs offline with no dataset file and no network. Its "Why this prediction?" panel is read from the models' coefficients and importances, not from dishes.
- **Notebook 02's saved outputs show aggregates only** (counts, crosstabs, scores, model weights), never a row of the dataset.

<details>
<summary><b>Download the data and rebuild the models</b></summary>

1. Download the dataset from its [Kaggle page](https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101) (Download button, free Kaggle account), or from PowerShell:

   ```powershell
   curl.exe -L -o indian-food-101.zip https://www.kaggle.com/api/v1/datasets/download/nehaprabhavalkar/indian-food-101
   ```

2. Unzip it so that `indian_food.csv` sits in `04-classification/data/` (`*.zip` is git-ignored).
3. Run `notebooks/02_indian_food.ipynb` top to bottom, or, inside `04-classification/`, run `python -m src.train indian`. Either one rewrites `veg_model.joblib`, `region_model.joblib` and `indian_card.json` in `models/`.
4. Run the tests, then commit those three files. Never commit `data/indian_food.csv`, and before committing the notebook, check that its outputs still show aggregates only.

</details>

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | ML-For-Beginners [4-Classification](https://github.com/microsoft/ML-For-Beginners/tree/main/4-Classification), lessons 1–4: clean, balance with SMOTE, compare, export to ONNX | Two more classifiers on Indian Food 101: veg vs non-veg, and region (North, South, East, West, North East, Central) |
| **Models compared** | Logistic regression, linear SVC, KNN, RBF SVC, random forest, AdaBoost | Majority class, keyword rule, Bernoulli Naive Bayes, logistic regression, random forest, KNN |
| **In the app** | Stage 1: the ONNX cuisine model | Stage 2: region and veg |

Both tracks share one ingredient vocabulary: Hindi and English names map to the same word (dahi → yogurt, jeera → cumin, haldi → turmeric, adrak → ginger, and so on).

<details>
<summary><b>Ingredient normalisation</b></summary>

**Shared: ingredient normalisation** (`src/ingredients.py`). Each name is converted to Unicode NFC and lower case, then:
- digits and punctuation are dropped
- spellings are fixed (chili → chilli, daal → dal)
- the last word is made singular (green chillies → green chilli)
- descriptive words are removed ("a pinch of", "fresh", "chopped")
- a synonym table maps about 500 Hindi, Devanagari and English variants to 126 canonical names

`src/features.py` then maps canonical names onto the lesson's 380 columns. Most names match directly. Ghee goes to butter and green chilli to cayenne. Spice blends switch on the spices they contain (garam masala → cardamom, clove, cinnamon, cumin, coriander, black pepper).

</details>

<details>
<summary><b>Lesson track, step by step</b></summary>

**Lesson track** (`notebooks/01_cuisine_classifiers.ipynb`, code in `src/cuisine.py`):

1. **Explore and clean:** we drop the index column and the three ingredients every cuisine uses (rice, garlic, ginger), as in lesson 1. Our 2,448 rows match the real rows of the lesson's `cleaned_cuisines.csv` exactly. Two side effects the lesson doesn't mention: 10 recipes end up with no ingredients, and 38 rows are duplicates.
2. **Balance:** SMOTE (`random_state=42`) brings every cuisine up to 799 rows.
3. **Models:** the lesson's six classifiers with its settings:
   - logistic regression, one-vs-rest with liblinear
   - `SVC(kernel="linear", C=10)`
   - KNN with k = 10
   - RBF SVC
   - random forest with 100 trees
   - AdaBoost with 100 estimators
4. **Evaluate:** stratified 70/30 split under two protocols:
   - **Lesson protocol:** SMOTE on all rows first, then the split.
   - **Leak-free protocol:** split the real recipes first, SMOTE the training part only.

   We report accuracy, macro F1 and the Indian class F1. The model is chosen on the leak-free protocol.
5. **Ship:** the winner is refitted on all recipes (balanced with SMOTE), converted with `skl2onnx` (`zipmap=False`, class names kept), and checked against scikit-learn on all 2,448 recipes. It is saved as `models/cuisine_model.onnx` (21 KB) with `models/cuisine_card.json`, and the app runs it with `onnxruntime`.

</details>

<details>
<summary><b>India track, step by step</b></summary>

**India track** (`notebooks/02_indian_food.ipynb`, code in `src/indian.py`):

1. **Explore:** dishes per region and state, diet, flavour and course. North East is the only region where most dishes are non-veg (13 of 25). East is mostly desserts (21 of 31).
2. **Features:** multi-hot ingredients: one 0/1 column per canonical ingredient, 190 columns, about 4.3 ingredients per dish. For veg vs non-veg we also try one extra feature, `has_non_veg_ingredient`, which is true when any ingredient contains meat, fish or egg.
3. **Models:** majority-class baseline, a keyword-rule baseline (veg only), Bernoulli Naive Bayes, logistic regression (class-balanced), random forest (class-balanced), and KNN with cosine distance (region only).
4. **Evaluate:** repeated stratified k-fold cross-validation, 10 repeats. k is 5 for veg, and 3 for region because Central has only 3 dishes. We report mean ± std of macro F1, plus out-of-fold errors and per-region F1.
5. **Ship:** the best model by mean macro F1 for each task is refitted on all dishes and saved with joblib to `models/veg_model.joblib` and `models/region_model.joblib`, with `models/indian_card.json`.
6. **Explain:** "Why this prediction?" (`src/explain.py`) reads each guess straight from the models:
   - **Region:** the region model's logistic-regression coefficients for your ingredients. It adds them up per region, so a positive coefficient pushes towards the region and a negative one pulls away.
   - **Veg:** the random forest's feature importances. Importances have no direction, so we add one: how the probability changes when that ingredient is left out. The meat/fish/egg flag alone carries 36% of the forest's importance.

`python -m src.train` (run inside `04-classification/`) rebuilds every model without the notebooks.

</details>

## Results

### Lesson track: cuisine, five classes

The test set is 735 real recipes for the leak-free protocol, and 1,199 rows (some synthetic) for the lesson protocol.

| Model | Lesson protocol accuracy / macro F1 | Leak-free accuracy / macro F1 | Leak-free **Indian F1** | Lesson reports (accuracy) |
|---|---|---|---|---|
| _Baseline:_ majority class (always Korean) | – | 0.327 / 0.098 | **0.000** | – |
| **Logistic Regression (one-vs-rest)** | 0.808 / 0.808 | **0.786 / 0.761** | **0.937** | 0.80 |
| Random Forest | 0.827 / 0.828 | 0.778 / 0.752 | **0.926** | 0.84 |
| SVC (RBF) | 0.815 / 0.815 | 0.770 / 0.745 | **0.920** | 0.83 |
| Linear SVC (`SVC(kernel="linear")`) | 0.785 / 0.785 | 0.747 / 0.717 | **0.927** | 0.79 |
| AdaBoost | 0.654 / 0.660 | 0.682 / 0.658 | **0.865** | 0.72 |
| KNN (k = 10) | 0.725 / 0.726 | 0.657 / 0.639 | **0.845** | 0.74 |
| _Final model:_ logistic regression → ONNX | ONNX vs scikit-learn on 2,448 recipes | 100% identical labels | max probability gap 9.3e-7 | 21 KB file |

**What this shows:**
- **We reproduce the lessons.** Under the lesson protocol our accuracy is within about 0.02 of the lessons' numbers for five of the six models. AdaBoost is lower (0.65 vs 0.72): current scikit-learn has only the SAMME algorithm, while the lesson's version used SAMME.R, which has since been removed.
- **SMOTE before the split leaks.** It inflates macro F1 by 0.05 to 0.09 for every model except AdaBoost, and it changes the winner: random forest under the lesson protocol, logistic regression once the leak is gone.
- **Indian is the easiest cuisine:** recall 0.96, F1 0.94 on real recipes.
- **East Asian cuisines are the hardest to separate.** 17% of Japanese test recipes are predicted Korean.

<details>
<summary><b>Compared with the official solution notebooks</b></summary>

- `LogisticRegression(multi_class='ovr')` now raises `TypeError` (scikit-learn 1.9 removed `multi_class`), so we use `OneVsRestClassifier`.
- The solution's KNN passes `C` as k.
- The solution exports the linear SVC with `nocl=True`. We export the leak-free winner with class names kept, and check the export.

The full table is in notebook 01, "Differences vs official solution".

</details>

### India track: veg vs non-veg

255 dishes, stratified 5-fold × 10 repeats.

| Model | Metric | Score (mean ± std) | Notes |
|---|---|---|---|
| _Baseline:_ majority class (always vegetarian) | macro F1 / accuracy | 0.470 ± 0.002 / 0.886 | the 89% accuracy is why we don't rank by accuracy |
| _Baseline:_ keyword rule (meat, fish or egg present) | macro F1 / accuracy | 0.958 ± 0.045 / 0.984 | no training; its errors are data errors |
| Bernoulli Naive Bayes | macro F1 / accuracy | 0.563 ± 0.098 / 0.899 | |
| Logistic Regression | macro F1 / accuracy | 0.835 ± 0.071 / 0.935 | misses beef, pork, prawn: each in 1–2 dishes |
| Random Forest | macro F1 / accuracy | 0.828 ± 0.084 / 0.942 | |
| Logistic Regression + non-veg flag | macro F1 / accuracy | 0.960 ± 0.030 / 0.984 | |
| _Final model:_ Random Forest + non-veg flag | macro F1 / accuracy | **0.966 ± 0.034 / 0.986** | best mean, but within noise of the rule |

**The deployed veg model is not measurably better than the keyword rule.** It scores 0.966 ± 0.034 macro F1 against the rule's 0.958 ± 0.045. The gap of 0.008 is about a quarter of the fold-to-fold spread, so it is within noise. Logistic regression + flag (0.960) is level with both. We deploy the random forest only because it had the highest mean. In practice the meat/fish/egg rule does almost all the work, and the app says so next to its answer.

### India track: region

241 dishes with a region, stratified 3-fold × 10 repeats.

| Model | Metric | Score (mean ± std) | Notes |
|---|---|---|---|
| _Baseline:_ majority class (always West) | macro F1 / accuracy | 0.078 ± 0.001 / 0.307 | |
| Bernoulli Naive Bayes | macro F1 / accuracy | 0.350 ± 0.030 / 0.523 | |
| KNN (k = 5, cosine) | macro F1 / accuracy | 0.374 ± 0.039 / 0.495 | |
| Random Forest | macro F1 / accuracy | 0.431 ± 0.034 / 0.534 | |
| _Final model:_ Logistic Regression | macro F1 / accuracy | **0.439 ± 0.033 / 0.542** | per region (out of fold): North 0.69, South 0.63, West 0.58, North East 0.41, East 0.36, Central 0.00 |

On ingredients alone, **veg vs non-veg is easy**, but only once the model is told what meat is. The plain models learn from 29 non-veg dishes and pick up spurious signals instead (mustard oil, garam masala). **Region is hard.** Logistic regression is 5–6× better than the baseline on macro F1, but still wrong almost half the time, and it never gets Central right. The app shows the top regions with their probabilities and calls the result a hint.

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| Multi-class classification | One answer out of several categories | [Guide: module 04](../docs/ML_JOURNEY_GUIDE.md#module-04-desi-dish-detective) |
| SMOTE and data leakage | Balance only the training part, after the split | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| Class imbalance and macro F1 | Why 89% accuracy can mean nothing | [Guide: metrics](../docs/ML_JOURNEY_GUIDE.md#25-metrics-cheat-sheet) |
| ONNX export | Run a model without its training library | [Guide: module 04](../docs/ML_JOURNEY_GUIDE.md#module-04-desi-dish-detective) |
| Data licences | When to commit the data, and when only the model | [Guide: licences](../docs/ML_JOURNEY_GUIDE.md#45-data-licences-commit-the-data-or-only-the-model) |

## Limitations and honest notes

- **Small, uneven dataset.** Indian Food 101 has 255 dishes, 3 of them Central and 29 non-veg. The CV spread (± 0.03 macro F1) is as large as the gaps between the top models.
- **The veg model ties with a one-line rule.** Its edge over "non-veg if any ingredient is meat, fish or egg" (0.966 vs 0.958 macro F1) is within noise, so don't read the model as smarter than the rule.
- **Ingredient-name mismatches between the datasets.** The lesson's cuisine data has no column for 52 of Indian Food 101's 190 ingredients, including sugar, salt, jaggery, spinach, eggplant, poha and sago. The cuisine model ignores those, and the app lists them under "not in the lesson's cuisine data". Other names only match approximately (ghee → butter, gram flour → chickpea, green chilli → cayenne). Rice, garlic and ginger are dropped as in the lesson, so a rice-heavy South Indian dish loses its main signal.
- **Cuisine confusions follow shared ingredients.** Kerala fish curry (fish, coconut, tamarind, curry leaf, mustard, turmeric, chilli) comes out Thai 58%, Indian 31%: coconut, tamarind and chilli are strong Thai signals in the lesson data.
- **Short, sometimes incomplete ingredient lists.** About 4.3 per dish, usually only the signature ingredients. Some lists miss the main one: "Tandoori Chicken" lists no chicken. Some labels disagree with Indian convention: "Bebinca" contains egg but is labelled vegetarian.
- **One region per dish.** Many dishes are cooked all over India, and the dataset's region isn't always where a dish is best known. Dhokla ingredients come out East (61%) rather than West.
- **Synonyms are hand-written.** They cover common Hindi and English names and a few South Indian ones, not every regional language. Unknown names are kept as typed, and the models ignore them.

## Tech stack

| Area | Tools |
|---|---|
| Models and data | scikit-learn, imbalanced-learn (SMOTE), pandas, NumPy, joblib |
| Export and serving | skl2onnx, ONNX, ONNX Runtime |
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
pip install -r 04-classification/requirements.txt
streamlit run 04-classification/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 04-classification/requirements.txt
streamlit run 04-classification/app.py
```

**Retrain:** also run `pip install -r requirements-dev.txt`, then run both notebooks in `04-classification/notebooks/` top to bottom with the virtual environment active. They write the models to `04-classification/models/`. As a shortcut, `cd 04-classification` and run `python -m src.train` to retrain everything without the notebooks. The India track needs `data/indian_food.csv` first (see [Dataset](#dataset)); the lesson track needs nothing extra.

### Tests

They need no browser, no dataset file and no network. `test_app.py` also runs the app with every remote connection blocked. The same commands work in PowerShell and bash:

```bash
python 04-classification/tests/test_ingredients.py
python 04-classification/tests/test_indian.py
python 04-classification/tests/test_explain.py
python 04-classification/tests/test_app.py
```

## Project structure

```text
04-classification/
├── app.py             # Streamlit app: ONNX cuisine model, then region, veg and "Why this prediction?"
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── .gitignore         # keeps indian_food.csv out (licence), keeps the ONNX model in
├── notebooks/         # 01_cuisine_classifiers (lesson track), 02_indian_food (India track)
├── data/              # cuisines.csv, cleaned_cuisines.csv (lesson); indian_food.csv is git-ignored
├── src/               # ingredients.py (normalisation, Hindi synonyms), features.py (multi-hot,
│                      #   cuisine columns), cuisine.py, indian.py, explain.py (why this
│                      #   prediction?), train.py (retrain everything)
├── models/            # cuisine_model.onnx, veg_model.joblib, region_model.joblib + model cards
│                      #   (trained models only, no data from Indian Food 101)
└── tests/             # AppTest tests for app.py, unit tests for src/
```

## What I learned

- **Where SMOTE goes matters.** Balancing before the split puts synthetic copies of test recipes into training, which inflates the scores (up to 0.09 macro F1 here) and changes which model looks best. Split first, then balance only the training part.
- **Domain knowledge beats a small dataset.** A one-line rule ("meat, fish or egg present") beat every trained veg model until we gave the models that rule as a feature, and even then they only tie with it. With 29 examples, a model can't learn every meat word; it learned mustard oil instead.
- **Vocabulary is half the work.** The same yogurt is "Curd", "dahi", "दही" and "Greek yogurt". Normalisation shrank 365 spellings to 190 ingredients, and it showed us how many of them the lesson data simply doesn't have.
- **Check an export, don't trust it.** Converting to ONNX is one call. Comparing labels and probabilities on every recipe is what tells you the app will show the same numbers as the notebook. Lesson code also ages: `multi_class` no longer exists, and `SVC(probability=True)` is deprecated.

## Credits

- **Curriculum, lesson structure and cuisine dataset:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License); the cuisine recipes originally come from [Kaggle](https://www.kaggle.com/hoandan/asian-and-indian-cuisines).
- **Indian dishes:** [Indian Food 101](https://www.kaggle.com/datasets/nehaprabhavalkar/indian-food-101) by Neha Prabhavalkar (Data files © Original Authors). The dataset is not redistributed here; the region and veg models were trained on it locally.
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
- **Author:** [Raj Patil](https://github.com/rajpatil1390)
- Built with [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) (pair programming)
