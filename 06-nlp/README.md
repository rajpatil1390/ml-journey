# Review Radar

> Paste an Indian product review in English, Hinglish or Hindi and see whether it is positive, neutral or negative, which words decided it, and how the reviewer felt about the battery, camera, delivery, price and more.

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://review-radar-india.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 06: Natural Language Processing**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://review-radar-india.streamlit.app/)

![Screenshot of Review Radar: the Hinglish review "Camera bahut accha hai lekin battery bekar hai, ek din bhi nahi chalti. Delivery fast thi." scored positive (67%), with the Hinglish words it understood, the words that drove the answer, and three aspects: camera positive, battery negative, delivery positive](screenshot.png)

_Screenshot of the deployed app on Streamlit Community Cloud._

## Highlights

- **Beats the word lists:** macro F1 0.709 against 0.596 (VADER) and 0.577 (TextBlob) on identical folds of 189,856 reviews.
- **Understands Hinglish:** a small hand-made lexicon lifts accuracy on our Hinglish and Hindi test reviews from 0.40 to 0.63.
- **Leak caught:** the `Review` column is a stock title that gives away the label 96.6% of the time, so we do not use it.
- **Licence respected:** the review texts belong to their authors. No review from the dataset is committed or shown.

## How it works

```mermaid
flowchart TD
    R["Review text<br/>English, Hinglish or Hindi"] --> P["Clean: lower case,<br/>no URLs or punctuation"]
    P --> H["Hinglish layer<br/>accha to good, bekar to useless<br/>moves nahi in front"]
    H --> T["TF-IDF<br/>36,330 words and word pairs"]
    T --> M["Linear SVC, calibrated"]
    M --> S["Positive, neutral or negative<br/>+ the words that decided"]
    R --> C["Split into clauses<br/>at commas, but, lekin"]
    C --> A["Find aspects<br/>battery, camera, delivery and more"]
    A -->|each clause| H
    M --> AS["Sentiment per aspect"]
```

## Problem and why it matters

Indian shoppers review products in English, in Hinglish ("battery backup bekar hai") and sometimes in Hindi. A seller, or a buyer scrolling through hundreds of reviews, wants two answers quickly: is this review happy or unhappy, and is it about the product's battery or the courier? We treat it as three-class classification (positive, neutral, negative) plus **aspect-based sentiment**: one sentiment per aspect the review mentions.

## Dataset

| | Lesson track | India track |
|---|---|---|
| **Dataset** | [515K Hotel Reviews Data in Europe](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe) (`Hotel_Reviews.csv`, about 230 MB, **not committed**) | [Flipkart Product Review Dataset](https://www.kaggle.com/datasets/mansithummar67/flipkart-product-review-dataset) by mansithummar67 on Kaggle (`flipkart_product.csv`, 30 MB, **not committed**, see below) |
| **Origin** | Jiashen Liu, scraped from Booking.com; CC0: Public Domain | Product reviews from Flipkart, an Indian e-commerce site; licence **ODbL 1.0 for the database, contents © their original authors** |
| **Provided by** | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/6-NLP) (MIT License): lesson 4 links the Kaggle download | Kaggle, downloaded by hand and used only to train the model locally; not redistributed |
| **Size** | 515,738 reviews × 17 columns. Lesson 4's checks use every row; lesson 5's VADER part uses a random 50,000 | 189,874 rows × 5 columns (`ProductName`, `Price`, `Rate`, `Review`, `Summary`); 189,856 reviews after dropping 5 invalid ratings and 13 empty texts |
| **Target** | none: VADER's scores are compared with `Reviewer_Score` | sentiment from the 1–5 star `Rate`: 1–2 negative (13.6%), 3 neutral (8.3%), 4–5 positive (78.1%) |
| **In this repo?** | No, download only | **No, download only.** Only the trained model is committed |

We also wrote **`data/handwritten_reviews.csv`**: 52 reviews (33 in Hinglish, 2 in Hindi written in Devanagari, 17 in English), each with the sentiment and the aspects we meant. It is the Hinglish test set in notebook 03 and the sample in the app's batch mode. Notebook 01 uses only sentences we wrote.

### Licence of the review dataset

Its [Kaggle page](https://www.kaggle.com/datasets/mansithummar67/flipkart-product-review-dataset) gives the licence as the Open Database License (ODbL 1.0) for the database, with the contents (the review texts) © their original authors. So:

- **No review text is committed.** `data/flipkart_product.csv` is git-ignored (`06-nlp/.gitignore`) and has never been committed.
- **Notebook outputs are aggregates only:** counts, shares, scores and model weights, never a review from the dataset. The only full sentences shown are our own.
- **`models/` holds what training produced:** the TF-IDF vocabulary (36,330 words and word pairs, each found in at least 5 reviews, none longer than two words), the model's weights, and a model card with the scores. As the ODbL asks for anything produced from the database: *Contains information from the Flipkart Product Review Dataset, which is made available here under the Open Database License (ODbL).*
- **The app ships nothing from the dataset.** It needs only `models/`, so it runs with no dataset file and no network.

<details>
<summary><b>Download the data and rebuild the model</b></summary>

**Review dataset (India track):**

1. Download the dataset from its [Kaggle page](https://www.kaggle.com/datasets/mansithummar67/flipkart-product-review-dataset) (Download button, free Kaggle account), or from PowerShell:

   ```powershell
   curl.exe -L -o flipkart-product-review-dataset.zip https://www.kaggle.com/api/v1/datasets/download/mansithummar67/flipkart-product-review-dataset
   ```

2. Unzip it so that `flipkart_product.csv` sits in `06-nlp/data/` (`*.zip` is git-ignored).
3. Run `notebooks/03_review_radar.ipynb` top to bottom, or, inside `06-nlp/`, run `python -m src.train` (same model, shorter model card). Either one rewrites the three files in `models/`.
4. Run the tests, then commit those three files. Never commit the CSV, and before committing the notebook, check that its outputs still show aggregates only.

**Get the hotel reviews for notebook 02:** download the dataset from its [Kaggle page](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe) and unzip `Hotel_Reviews.csv` into the lessons' own data folder, `ML-For-Beginners/6-NLP/data/` (where lesson 4 puts it, next to this repo), or into `06-nlp/data/raw/` (git-ignored). The notebook looks in both places.

</details>

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | ML-For-Beginners [6-NLP](https://github.com/microsoft/ML-For-Beginners/tree/main/6-NLP), lessons 1–5: text basics on our own sentences, then 515K European hotel reviews | About 190,000 reviews from an Indian e-commerce site, labelled by their star rating |
| **Models compared** | VADER against the reviewer's score | Two word lists (TextBlob, VADER) against TF-IDF + logistic regression, Multinomial NB and Linear SVC |
| **In the app** | Not used | Linear SVC, a Hinglish layer and aspect extraction |

<details>
<summary><b>Lesson track, step by step</b></summary>

- **Notebook 01 (lessons 1–3):** "Gappu", a chat bot that first answers at random and then reacts to TextBlob's polarity and asks about the first noun phrase. Tokenisation, part-of-speech tags, two noun-phrase extractors, word counts, n-grams, inflection, lemmas and WordNet, all on our own sentences. Lesson 3's translation exercise no longer runs (`TextBlob.translate()` was removed), so a word-by-word Hindi example shows the same point. The "absolutely positive or negative sentences" challenge runs on a short diary we wrote instead of *Pride and Prejudice*, followed by a sarcasm, negation and Hinglish check with VADER.
- **Notebook 02 (lessons 4–5):** the lesson's checks on all 515,738 rows: nationalities, reviews per hotel and our own average score against the dataset's. Then lesson 5's filtering (city from the address, tag columns) and VADER on a random sample of 50,000 reviews, with and without stop words, compared with the reviewer's score.

</details>

<details>
<summary><b>India track, step by step</b></summary>

**India track** (`notebooks/03_review_radar.ipynb`, code in `src/`):

1. **Explore and clean:** we read the file as latin-1 (it isn't valid UTF-8) and keep the review body (`Summary`). The `Review` column is a stock title picked from the star rating: guessing the label from the title alone is right 96.6% of the time, so using it would leak the answer. We drop 18 rows with no rating or no text. The data exploration shows aggregates only: label mix, review length, price, distinctive words, Hinglish use (0.18% of reviews) and aspect mentions.
2. **Features:** every text goes through `prepare()` (`src/text.py`): lower case; URLs and punctuation removed; stretched letters shortened; Devanagari kept; then the Hinglish layer. TF-IDF then covers words and word pairs found in at least 5 reviews, with log-scaled term frequency. There is no stop-word list, because "not" and "very" matter. That gives 36,330 features.
3. **Hinglish layer** (`src/hinglish.py`): a small hand-made lexicon maps spelling variants to the English words the model knows: accha/achha/acha → good, bekar/bekaar → useless, bakwas → rubbish, mast → awesome, zabardast → excellent, paisa vasool → value for money, ghatiya → terrible, theek → okay, kharab → bad, plus a few more and their Devanagari forms. Hindi puts "nahi" after the word it negates, so the layer moves it in front ("bahut accha nahi" → "not very good").
4. **Models:**
   - **Word-list baselines:** TextBlob and VADER; a polarity within ±0.05 of zero counts as neutral.
   - **Trained models:** logistic regression and Linear SVC with balanced class weights, and Multinomial Naive Bayes with equal class priors.
   - **Light tuning:** one setting per model (C or alpha), three values each.
5. **Evaluate:** stratified 5-fold cross-validation (`StratifiedGroupKFold`, seed 42), ranked by macro F1, so neutral counts as much as positive. Copies of a review of 5+ words stay in one fold: 14% of such reviews appear twice (one review listed under several product variants), and they would otherwise be tested on text seen in training. Short texts like "nice product" are not grouped: they are written independently by thousands of people, and grouping them made the scores swing. Word lists and models are scored on the same folds. A confusion matrix shows the errors.
6. **Aspects** (`src/aspects.py`): eight aspects (battery, camera, display, delivery, packaging, price/value, quality, service), each with a hand-picked word list; phrases win over words ("picture quality" is display, "value for money" is price). The review is split into clauses at sentence ends, commas and "but / lekin / magar", and each clause that names an aspect is scored by the same model.
7. **Ship:** the winner, Linear SVC with C = 0.05, is refitted on all reviews with sigmoid calibration (3 folds) so the app can show a confidence. It is saved with joblib to `models/vectorizer.joblib` and `models/model.joblib`, with `models/radar_card.json`. `app.py` loads them, and explains each answer from the model's own weights: each word pushes towards the sentiment it is weighted for.

</details>

## Results

### India track: sentiment, three classes

189,856 reviews, 5-fold cross-validation (mean ± std over folds).

| Model | Metric | Score | Notes: F1 negative / neutral / positive |
|---|---|---|---|
| _Baseline:_ TextBlob (word list) | macro F1 / accuracy | 0.577 ± 0.004 / 0.811 | 0.703 / 0.120 / 0.908 |
| _Baseline:_ VADER (word list) | macro F1 / accuracy | 0.596 ± 0.002 / 0.817 | 0.718 / 0.160 / 0.911 |
| Logistic Regression (C = 0.5, balanced) | macro F1 / accuracy | 0.670 ± 0.005 / 0.786 | 0.838 / 0.301 / 0.872; balancing pushes many positives to neutral |
| Multinomial NB (alpha = 1.0) | macro F1 / accuracy | 0.676 ± 0.004 / 0.842 | 0.800 / 0.311 / 0.916 |
| _Final model:_ **Linear SVC (C = 0.05, balanced)** | macro F1 / accuracy | **0.709 ± 0.004 / 0.889** | **0.850 / 0.332 / 0.946** |

- **Trained beats word lists.** Linear SVC reaches a macro F1 of 0.709, against 0.596 for VADER and 0.577 for TextBlob, on the same five folds of 189,856 reviews. Neutral gains the most: F1 0.332 against VADER's 0.160. The two words that point most strongly to neutral are "but" and "average" (notebook 03, section 8).
- **Neutral is the hard class.** Out of fold, 87% of negative and 96% of positive reviews are recognised, but only 28% of 3-star reviews; 52% of them are called positive. Many 3-star reviews just say "good" or "nice".
- **Tuning barely matters:** the three settings per model are within 0.005 of each other.

### India track: does the Hinglish layer help?

Our 52 hand-written reviews (written before testing, lexicon not changed afterwards), accuracy:

| Method | Hinglish + Devanagari (n = 35) | English (n = 17) |
|---|---|---|
| Model, no Hinglish layer | 0.40 | 0.71 |
| **Model + Hinglish layer** | **0.63** | 0.71 |
| VADER / VADER + Hinglish layer | 0.40 / 0.66 | 0.65 / 0.65 |
| TextBlob / TextBlob + Hinglish layer | 0.34 / 0.66 | 0.59 / 0.59 |

The layer fixes 9 of the 35 Hinglish reviews and breaks 1. It changes nothing on English, nor on the dataset's cross-validation (macro F1 0.7094 with it, 0.7093 without). Word lists gain as much as the model, so the gain comes from vocabulary. What it can't fix: neutral, mixed reviews, words outside the lexicon ("late hui", "tuta hua"), and a "nahi" that belongs to another word ("isse accha kuch nahi milega", "you won't find anything better").

### India track: aspects

On our hand-written reviews, aspect detection has precision 0.98 and recall 1.00, and the aspect's sentiment matches ours 78% of the time. On the dataset, the model rates quality, service and battery clauses most negative and delivery the least, the same ranking as the star labels of the reviews that mention them.

### Lesson track: VADER against the reviewer's score

Notebook 02, on 50,000 sampled reviews:

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline:_ VADER on the positive box | Spearman correlation with `Reviewer_Score` | 0.388 | mean sentiment rises from 0.16 (score 2.5–5) to 0.68 (score 8.6–10) |
| VADER on the negative box | Spearman correlation | 0.228 | 0.108 with stop words removed |
| _Final:_ VADER, sum of both boxes | Spearman correlation | 0.398 | 0.326 with stop words removed |

VADER follows the reviewer's score only moderately. The positive box tracks it; the negative box barely moves above a score of 7, because many guests write "nothing" or "all good" there. Lesson 4's checks reproduce the lesson's numbers exactly (127,890 "No Negative", 127 reviews with no text). The dataset's `Average_Score` is within 0.5 of our own average for all but 18 of 1,492 hotels, but `Total_Number_of_Reviews` is about four times the number of reviews the data really holds. Couples (8.51) and leisure travellers (8.49) give the highest scores, business travellers the lowest (7.97).

<details>
<summary><b>Compared with the official solution notebooks and scripts</b></summary>

- Two lines of the lesson 4–5 solutions fail under pandas 3.1: `nationality_freq[0]` (positional lookup on a text index) raises `KeyError`, and assigning `groupby("Hotel_Name").transform("count")` to one column raises `ValueError`. We use `.iloc[0]` and `transform("size")`.
- The lesson removes stop words before VADER to make it faster, assuming they carry no sentiment. But NLTK's list contains "not", "no", "nor", "but" and "very", which VADER uses: removing them flips the sign of 7.9% of negative-box scores and halves that box's correlation with the score (0.23 → 0.11), to save 0.3 seconds. We keep them.
- The solutions print reviews sorted by sentiment, and save filtered CSV files next to the data. We print aggregates only and keep everything in memory.
- `TextBlob.translate()` no longer exists (TextBlob 0.20.1), and lesson 2's bot pluralises every word of a noun phrase ("vadas pavs"). We pluralise only the last word, and add a neutral band so that a polarity of 0 isn't answered with "not great".

The full tables are at the end of notebooks 01 and 02, "Differences vs official solution".

</details>

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| TF-IDF and n-grams | Turn words and word pairs into numbers | [Guide: module 06](../docs/ML_JOURNEY_GUIDE.md#module-06-review-radar) |
| Linear SVC and calibration | Separate the classes, then turn scores into probabilities | [Guide: module 06](../docs/ML_JOURNEY_GUIDE.md#module-06-review-radar) |
| Macro F1 vs accuracy | Small classes count as much as big ones | [Guide: metrics](../docs/ML_JOURNEY_GUIDE.md#25-metrics-cheat-sheet) |
| Data leakage and grouped CV | Keep giveaway columns and repeated reviews out of the test | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| Data licences | When to commit the data, and when only the model | [Guide: licences](../docs/ML_JOURNEY_GUIDE.md#45-data-licences-commit-the-data-or-only-the-model) |

## Limitations and honest notes

- **Rating-based labels are noisy.** We never had human sentiment labels: the stars stand in for them. People write "good" and give 3 stars, or praise the product and give 1 star because of the delivery. The neutral class suffers most (F1 0.33), and so does every score above: part of the "error" is in the labels.
- **Stars rate the product, not the courier.** Many 4–5 star reviews say "delivery was a bit late but the product is great", so the model learned "late" as a harmless word: "late delivery" on its own comes out positive. Complaints about delivery or packaging alone are often missed. The app shows this openly: its "Known limitation" example, "Product is great but delivery was very late", comes out positive, delivery included, with a note explaining why.
- **Hinglish coverage is a small lexicon.** About 30 words and phrases with their common spellings and Devanagari forms. Anything else is passed through unchanged, and the model learned from reviews of which only 0.18% contain a word from the lexicon. Hindi word order beyond "nahi" is not handled, so the layer can attach a negation to the wrong word.
- **Sarcasm.** "Great, it stopped working on day one" contains "great". Neither the word lists nor the model reads tone; they read words.
- **Aspects come from word lists.** An aspect named in words outside the list is missed, and two aspects in one clause ("camera and battery are bad") share its sentiment. The model almost never calls a clause neutral.
- **One shop, a few product types.** The reviews are mostly about TVs, kitchen and home appliances, laptops and electronics accessories; reviews of clothes or books may use words the model has never seen.
- **Small hand-written test set.** 35 Hinglish reviews are enough to show a clear effect, not to measure it precisely: one review is about 3 percentage points.

## Tech stack

| Area | Tools |
|---|---|
| Model and data | scikit-learn, pandas, NumPy, joblib |
| Language | TextBlob, NLTK (VADER), our own Hinglish lexicon |
| App | Streamlit, Altair, Streamlit Community Cloud |
| Notebooks | Jupyter, Matplotlib |

## Run locally

Requires Python 3.12.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r 06-nlp/requirements.txt
streamlit run 06-nlp/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 06-nlp/requirements.txt
streamlit run 06-nlp/app.py
```

**Rerun the notebooks:** also run `pip install -r requirements-dev.txt`, then run the notebooks in `06-nlp/notebooks/` top to bottom with the virtual environment active.

- **Notebook 01** needs nothing else. On first use it downloads the small NLTK data packages that TextBlob needs (tokeniser, tagger, corpora); `src/nltk_data.py` fetches only what is missing.
- **Notebook 02** needs the hotel reviews, and **notebook 03** the review dataset (see [Dataset](#dataset)). Notebook 03 writes the model to `06-nlp/models/`.
- **The app** itself needs no NLTK data: TextBlob's word list ships with the pip package.

### Tests

They need no browser, no dataset file and no network. `test_app.py` also runs the app with every remote connection blocked. The same commands work in PowerShell and bash:

```bash
python 06-nlp/tests/test_src.py
python 06-nlp/tests/test_app.py
```

## Project structure

```text
06-nlp/
├── app.py             # Streamlit app: one review, batch mode, how it works
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── .gitignore         # keeps the review dataset and the hotel CSV out of git
├── .streamlit/        # config.toml: saffron and navy theme, Hind and Baloo 2 fonts
├── notebooks/         # 01_nlp_basics, 02_hotel_reviews_lesson (lesson track), 03_review_radar (India track)
├── data/              # handwritten_reviews.csv (ours); the review dataset is downloaded here, git-ignored
├── src/               # text.py (cleaning, clauses), hinglish.py (Hinglish layer), aspects.py,
│                      #   lexicon.py (TextBlob, VADER), nltk_data.py (safe corpus download),
│                      #   train.py (TF-IDF, CV, saving), radar.py (the model at work), charts.py
├── models/            # vectorizer.joblib, model.joblib, radar_card.json (no review text)
└── tests/             # unit tests for src/, AppTest tests for app.py
```

## What I learned

- **A model trained on the reviews beats a fixed word list.** Macro F1 is 0.709 against VADER's 0.596, and about half of that gap comes from the neutral class (F1 0.332 against 0.160).
- **Check what a column really is before you use it.** The `Review` column looked like review text, but it was a stock title picked from the stars, and it predicted the label 96.6% of the time. Training on it would have produced a great score and a useless model.
- **Duplicates and cross-validation are subtle.** Grouping every repeated text made the scores jump around (one fold's accuracy went from 0.85 to 0.52 when only C changed), because a single one-word review was 8.6% of the data. Grouping only long repeated reviews keeps the real leak out without that side effect.
- **Normalisation can matter more than the model.** A list of about 30 Hinglish words and phrases lifted every method by 0.23 to 0.31 accuracy on Hinglish text, the word lists as much as the model. For code-mixed text, the vocabulary is the bottleneck.

## Credits

- **Curriculum, lesson structure and the hotel reviews link:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License). Hotel reviews by Jiashen Liu on [Kaggle](https://www.kaggle.com/jiashenliu/515k-hotel-reviews-data-in-europe) (CC0).
- **Product reviews:** the review dataset credited under [Dataset](#dataset) (ODbL 1.0; contents © their original authors). It is not redistributed here; the model was trained on it locally.
- **Sentiment word lists:** [TextBlob](https://github.com/sloria/TextBlob) and VADER (Hutto & Gilbert, 2014, via [NLTK](https://www.nltk.org/)).
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
- **Author:** [Raj Patil](https://github.com/rajpatil1390)
- Built with [Bhavesh Patil](https://github.com/bhaveshvinodpatil20) (pair programming)
