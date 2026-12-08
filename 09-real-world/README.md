# Nyay Lens

> A fairness audit of a home-loan approval model: who gets approved, who gets left out, and what it costs to repair the gap. *Nyay* (न्याय) means justice.

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://nyay-lens.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Fairlearn](https://img.shields.io/badge/Fairlearn-0.15-0F2747)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 09: ML in the Real World**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://nyay-lens.streamlit.app/)

![Screenshot of Nyay Lens: the Fairness audit tab by property area at the strict 0.70 cut-off. After ThresholdOptimizer the approval gap is 3.6 points (31.0 points lower) and accuracy 73.6%; the bars show approvals going from 51% to 70% for rural, 86% to 73% for semiurban and 66% to 74% for urban applicants](screenshot.png)

_Screenshot of the deployed app: the Fairness audit tab, by property area at the strict cut-off._

## Highlights

- **The cut-off is a fairness decision:** moving it from 0.50 to 0.70 turns a 15-point gap in past decisions (semiurban vs rural) into 35 points.
- **Deleting the gender column did not help:** co-applicant income gives gender away. Merging two income columns cut the gender gap to 0.03.
- **Repairs measured, not just claimed:** at the strict cut-off the gaps shrink a lot, accuracy moves between −2 and +3 points, and we show who pays.
- **Privacy first:** the data has no licence, so we publish only trained models and group averages, never an applicant.

## How it works

```mermaid
flowchart TD
    D["614 loan applications<br/>stay on our machine"] --> C["Clean<br/>missing credit record = Unknown"]
    C --> M["Models<br/>A: with sensitive columns<br/>B: without them<br/>C: B + one household income"]
    M --> AU["Audit per group<br/>at cut-offs 0.50 and 0.70"]
    AU --> G{"Is there a gap?"}
    G -->|yes| MI["Repair with fairlearn"]
    MI --> AG["Audit again:<br/>who gains, who pays?"]
    G -->|no| PUB["Publish models and<br/>group averages only"]
    AG --> PUB
    PUB --> APP["Streamlit app"]
```

## Problem and why it matters

A bank wants a model that says yes or no to home loans. It learns from past decisions, so if the past was unfair to some people, the model can repeat that, and hide it behind a good accuracy score. It is a **real-world ML** problem because a wrong answer here is not a bad number but a family without a home.

## Dataset

| | |
|---|---|
| **Dataset** | [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) on Kaggle, uploaded by altruistdelhite04 |
| **Origin** | Practice data for a home-loan approval exercise. Who collected it, when, and whether the rows are real people is not documented. **Licence: unknown** |
| **Provided by** | Kaggle. The lessons come from Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/9-Real-World) (MIT License) and have no dataset |
| **Size** | 614 rows × 13 columns. Missing: Credit_History 50, Self_Employed 32, LoanAmount 22, Dependents 15, Loan_Amount_Term 14, Gender 13, Married 3 |
| **Target** | `Loan_Status`: did the lender approve the loan? 422 yes (69%), 192 no |
| **In this repo?** | **No, download only.** Only trained models and group averages are committed |

**The data is not in this repo.** Without a licence we may not share it, so `data/` is git-ignored. We publish only the trained models (weights, no rows) and group averages. No notebook output, picture or file shows a single applicant.

<details>
<summary><b>Download the data to run the notebooks</b></summary>

1. Sign in to Kaggle and open the [dataset page](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset).
2. Click **Download** and unzip the file. (Downloading from the table preview can leave out columns; you need all 13.)
3. Put `train_u6lujuX_CVtuZ9i.csv` in `09-real-world/data/`. The test file has no `Loan_Status` and is not used.

</details>

The app and the tests do not need it.

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | ML-For-Beginners [9-Real-World](https://github.com/microsoft/ML-For-Beginners/tree/main/9-Real-World). Both lessons are reading lessons, so we wrote notes in our own words: [where ML is used, with Indian examples](notes/01_applications.md), and [the Responsible AI tools, simply explained](notes/02_rai_concepts.md) | Train a loan approval model, audit it by gender, marital status and property area, remove the sensitive columns, repair the gaps with fairlearn, and look at the model in Microsoft's Responsible AI dashboard |
| **Models compared** | None | Two rules that learn nothing, logistic regression (A, B, C) and a random forest |

<details>
<summary><b>India track, step by step</b></summary>

1. **Explore and clean** (`src/data.py`). A missing **credit history** becomes its own category, "Unknown". Filling it with "good" would invent a clean record, and filling it with "bad" would punish people for an empty file. The data agrees: 74% of the unknowns were approved, against 80% with a good record and 8% with a bad one. A missing gender or marital status is never guessed; those rows train the model but are left out of that audit.
2. **Features** (`src/model.py`). Credit record, dependents, education, self-employment, both incomes, loan amount and term. **Model A** also sees gender, marital status and property area. **Model B** does not ("fairness through unawareness"). **Model C** is B with the two incomes added into one household income.
3. **Models.** Logistic regression and a random forest, against two rules that learn nothing: "approve everybody" and "approve unless the credit record is bad".
4. **Evaluate** (`src/fairness.py`). Stratified 5-fold cross-validation, repeated 5 times; everybody is scored by models that never saw them. fairlearn's `MetricFrame` then compares the groups at two cut-offs: **standard 0.50** and **strict 0.70** ([why 0.70?](#why-audit-at-070)).
5. **Mitigate** (`src/mitigation.py`). fairlearn's `ThresholdOptimizer` (a **separate cut-off for each group**, which is a [legal and policy question](#group-specific-cut-offs-a-legal-and-policy-question)) and `ExponentiatedGradient` (retrain under a fairness rule), each aiming at demographic parity or equalized odds.
6. **Ship:** two models plus JSON files with group averages are saved to `models/` and served by `app.py` on Streamlit Community Cloud.

</details>

The words we use:

| Word | Meaning |
|---|---|
| Selection rate | Share of a group that the model approves |
| TPR | Of the people the lender approved, the share the model approves |
| FPR | Of the people the lender rejected, the share the model approves |
| DP gap (demographic parity difference) | Highest minus lowest selection rate; 0 is equal |
| EO gap (equalized odds difference) | The larger of the TPR gap and the FPR gap; 0 is equal |

### Why audit at 0.70?

0.50 is the usual default, but it is not how a careful lender would use this model:

- **It matches how many loans the lender gave.** At 0.70 model A approves 69% of applicants, the same share as the lender did. At 0.50 it approves 85%.
- **It matches the cost of mistakes.** A cut-off of 0.70 is the best choice when a wrong approval costs 0.7 / 0.3 ≈ 2.3 times as much as a wrong rejection. An unpaid loan usually costs a bank more than a missed customer.
- **It shows what 0.50 hides.** At 0.50 the credit record decides nearly everything, so the groups look alike. At 0.70 the other columns start to matter, and so do their gaps.

0.70 is our choice, not a law of nature. We tried a few cut-offs while exploring and then fixed this one, it is less accurate than 0.50 (73% against 80%), and the size of the gaps depends on it. That is why every audit shows both, and the app's slider shows every cut-off from 0.30 to 0.90.

### Group-specific cut-offs: a legal and policy question

`ThresholdOptimizer` closes a gap by giving each group its own cut-off. Two people with the same score can then get different answers only because one is a woman and the other a man, or because one lives in a village. That makes the group results more equal and treats the individuals differently.

Whether a lender may do that is a question of law and policy, not of code. Group-specific thresholds can raise legal and policy questions; any real lender would need to review this with its compliance team and the applicable regulations (for India, e.g. RBI guidelines). `ExponentiatedGradient` sets no cut-offs per group, but our version still has the sensitive columns as inputs, so the same question applies. We use both to **measure** what a repair would cost; the app never uses them to judge an applicant.

## Results

### Models

Cut-off 0.50, out-of-fold:

| Model | Accuracy | Balanced accuracy | ROC AUC | Notes |
|---|---|---|---|---|
| _Baseline:_ approve everybody | 0.687 | 0.500 | 0.500 | |
| _Baseline:_ approve unless the credit record is bad | 0.809 | 0.705 | 0.705 | one line, no learning |
| **A:** logistic regression, with sensitive columns | 0.805 | 0.702 | 0.745 | "before" in the audit |
| **B:** logistic regression, without them | 0.808 | 0.704 | 0.714 | the app's default |
| **C:** B with one household income | 0.809 | 0.705 | 0.695 | |
| Random forest, with / without | 0.809 / 0.809 | 0.705 / 0.705 | 0.743 / 0.731 | no better, harder to explain |

**No model beats the one-line credit rule on accuracy.** The lesson has no `/solution` notebook, so there is no official result to compare with.

### Does the model treat groups alike?

Approval gap in favour of the first group, with a 95% bootstrap interval:

| Gap | Past decisions | A at 0.50 | A at 0.70 | B at 0.70 | C at 0.70 |
|---|---|---|---|---|---|
| Male − Female | 0.02 [−0.07, 0.12] | 0.02 | **0.10** [0.01, 0.19] | **0.11** [0.02, 0.19] | 0.03 [−0.05, 0.10] |
| Married − Not married | 0.09 [0.00, 0.16] | 0.02 | **0.24** [0.17, 0.31] | 0.04 [−0.02, 0.11] | 0.00 [−0.06, 0.06] |
| Semiurban − Rural | 0.15 [0.06, 0.24] | 0.03 | **0.35** [0.27, 0.42] | 0.04 [−0.03, 0.12] | 0.03 [−0.04, 0.10] |

- **At 0.50 the groups look alike**, because the credit record decides nearly everything.
- **At 0.70 model A amplifies the past:** a 15-point gap between semiurban and rural applicants becomes 35 points.
- **Deleting the columns closes the area gap but not the gender gap.** The columns that are left can guess gender (ROC AUC 0.71) and marriage (0.78), but not the area (0.52). The proxy is co-applicant income: 61% of men and 32% of women have one, and the model rewards it.
- **A better feature helps where deleting did not:** with one household income the gender gap falls to 0.03. At 0.70 the models approve different shares of people, so we also let each approve its top 69% (a side check outside the notebooks): the gender gap is then 0.10 for A, 0.15 for B and 0.04 for C.

### Group metrics before and after mitigation

Strict cut-off (0.70). Before: model A, one cut-off for everybody. After: `ThresholdOptimizer` with the demographic parity goal, so a separate cut-off for each group, one attribute at a time.

| Group | People | Selection rate | TPR | FPR | Accuracy |
|---|---|---|---|---|---|
| Female | 112 | 0.61 → 0.71 | 0.71 → 0.83 | 0.42 → 0.46 | 0.67 → 0.73 |
| Male | 489 | 0.71 → 0.71 | 0.83 → 0.83 | 0.44 → 0.45 | 0.75 → 0.74 |
| Not married | 213 | 0.53 → 0.70 | 0.62 → 0.82 | 0.38 → 0.50 | 0.62 → 0.70 |
| Married | 398 | 0.77 → 0.71 | 0.89 → 0.83 | 0.47 → 0.42 | 0.79 → 0.76 |
| Rural | 179 | 0.51 → 0.70 | 0.59 → 0.81 | 0.39 → 0.52 | 0.59 → 0.68 |
| Semiurban | 233 | 0.86 → 0.73 | 0.96 → 0.82 | 0.50 → 0.44 | 0.85 → 0.76 |
| Urban | 202 | 0.66 → 0.74 | 0.79 → 0.88 | 0.42 → 0.47 | 0.71 → 0.76 |

Somebody pays for the repair: semiurban applicants are approved less often than before.

### The trade-off: accuracy against fairness

<details>
<summary><b>Full table: every method, at both cut-offs</b></summary>

| Attribute | Method | 0.50: accuracy | DP gap | EO gap | 0.70: accuracy | DP gap | EO gap |
|---|---|---|---|---|---|---|---|
| Gender | _before (model A)_ | 0.804 | 0.017 | 0.017 | 0.733 | 0.097 | 0.119 |
| Gender | ThresholdOptimizer, DP goal | 0.796 | 0.001 | 0.012 | 0.742 | 0.007 | 0.015 |
| Gender | ThresholdOptimizer, EO goal | 0.793 | 0.011 | 0.002 | 0.761 | 0.013 | 0.005 |
| Gender | ExponentiatedGradient, DP goal | 0.802 | 0.002 | 0.010 | 0.721 | 0.008 | 0.057 |
| Gender | ExponentiatedGradient, EO goal | 0.799 | 0.008 | 0.015 | 0.723 | 0.010 | 0.022 |
| Marital status | _before (model A)_ | 0.804 | 0.022 | 0.097 | 0.732 | 0.239 | 0.270 |
| Marital status | ThresholdOptimizer, DP goal | 0.795 | 0.004 | 0.116 | 0.738 | 0.014 | 0.071 |
| Marital status | ThresholdOptimizer, EO goal | 0.782 | 0.045 | 0.023 | 0.728 | 0.050 | 0.043 |
| Marital status | ExponentiatedGradient, DP goal | 0.803 | 0.011 | 0.100 | 0.725 | 0.015 | 0.075 |
| Marital status | ExponentiatedGradient, EO goal | 0.795 | 0.050 | 0.068 | 0.716 | 0.047 | 0.084 |
| Property area | _before (model A)_ | 0.805 | 0.038 | 0.105 | 0.733 | 0.346 | 0.378 |
| Property area | ThresholdOptimizer, DP goal | 0.796 | 0.010 | 0.150 | 0.736 | 0.036 | 0.084 |
| Property area | ThresholdOptimizer, EO goal | 0.789 | 0.050 | 0.030 | 0.738 | 0.077 | 0.057 |
| Property area | ExponentiatedGradient, DP goal | 0.805 | 0.031 | 0.112 | 0.733 | 0.037 | 0.096 |
| Property area | ExponentiatedGradient, EO goal | 0.796 | 0.072 | 0.043 | 0.732 | 0.070 | 0.087 |

</details>

- **Strict cut-off:** the gaps shrink a lot, and accuracy moves between −2 and +3 points.
- **Standard cut-off:** there is little to repair, and it costs 0 to 2 points.
- **The two kinds of fairness conflict.** For property area at 0.50, the demographic parity goal shrinks the DP gap (0.038 → 0.010) and widens the EO gap (0.105 → 0.150). The equalized odds goal does the opposite (0.050 and 0.030).
- **Repairing one attribute does not repair the others.** After the area repair at 0.70, the gender gap is 0.13 (before: 0.10).

### The Responsible AI dashboard

Model A on a 30% test set (185 people), in `notebooks/02_rai_dashboard.ipynb`. The model is wrong most often for loans above ₹200 thousand (10 of 27 people):

![Error analysis tree: 33 of 185 test predictions are wrong; the worst branch is loans above 200 thousand, with 10 of 27 wrong](images/rai_error_tree.png)

More views: [group metrics by property area](images/rai_model_overview.png) and [feature importance](images/rai_feature_importance.png). The dashboard's counterfactual view draws one dot per applicant, so we publish only its summary: the credit record was changed in 94% of the flipped decisions, every other column in fewer than 30%.

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| Demographic parity and equalized odds | Two definitions of fair that can conflict | [Guide: module 09](../docs/ML_JOURNEY_GUIDE.md#module-09-nyay-lens) |
| Proxies | A column that gives a deleted one away | [Guide: module 09](../docs/ML_JOURNEY_GUIDE.md#module-09-nyay-lens) |
| Mitigation | Repair a gap with group cut-offs or by retraining | [Guide: module 09](../docs/ML_JOURNEY_GUIDE.md#module-09-nyay-lens) |
| Baselines | A one-line rule that no model beats on accuracy | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| ROC AUC | How well the model ranks, without a cut-off | [Guide: metrics](../docs/ML_JOURNEY_GUIDE.md#25-metrics-cheat-sheet) |

## Limitations and honest notes

- **Small data.** 614 rows, 112 of them women. The intervals are wide: the gender gap at 0.70 could be anywhere from about 0 to 0.19.
- **Unknown origin and licence.** We do not know who collected the rows, when, or whether they describe real people in India. The amounts have no stated currency; we read them as rupees. Nothing here says anything about a real Indian bank.
- **The label is a past decision, not the truth.** "Accurate" means "agrees with the old lender". If the lender was unfair, accuracy rewards copying that. We cannot see who would have repaid.
- **A binary gender field.** The data knows only Male and Female. Everybody else is invisible to the audit. Caste, religion, language and disability are not in the data at all.
- **One attribute at a time.** Combinations, such as unmarried rural women, are too few to audit.
- **Fairness metrics conflict.** Demographic parity and equalized odds cannot both hold for a useful model when past approval rates differ. Choosing one is a decision for people.
- **The repairs use the group itself.** Different cut-offs for women and men [may be illegal](#group-specific-cut-offs-a-legal-and-policy-question), and `ThresholdOptimizer` also decides some cases near the cut-off by a coin toss.
- **Counterfactuals describe the model, not a bank.** "Add a co-applicant income of ₹750" moves our model; it promises nothing in real life.

## Tech stack

| Area | Tools |
|---|---|
| Model and data | scikit-learn, pandas, NumPy, joblib |
| Fairness | Fairlearn, Microsoft's Responsible AI dashboard (notebook 02) |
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
pip install -r 09-real-world/requirements.txt
streamlit run 09-real-world/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 09-real-world/requirements.txt
streamlit run 09-real-world/app.py
```

**Retrain:** download the data (see [Dataset](#dataset)), run `pip install -r requirements-dev.txt`, and run `notebooks/01_nyay_lens.ipynb` top to bottom (about 4 minutes). It rewrites `09-real-world/models/`.

<details>
<summary><b>Notebook 02: the Responsible AI dashboard (Python 3.11)</b></summary>

Notebook 02 needs an older scikit-learn, so it gets its own environment with Python 3.11:

```bash
py -3.11 -m venv 09-real-world/.venv-rai
09-real-world\.venv-rai\Scripts\activate
pip install -r 09-real-world/requirements-notebooks.txt
jupyter nbconvert --to notebook --execute --inplace 09-real-world/notebooks/02_rai_dashboard.ipynb
```

To click through the dashboard, open the notebook in an editor such as VS Code with that environment as its kernel, and run all cells.

</details>

### Tests

They need no browser, no network and no CSV. The same commands work in PowerShell and bash:

```bash
python 09-real-world/tests/test_src.py
python 09-real-world/tests/test_app.py
```

## Project structure

```text
09-real-world/
├── app.py                     # Streamlit app: applicant check, fairness audit, cut-off slider, checklist
├── requirements.txt           # pinned dependencies for this module only (used by Streamlit Cloud)
├── requirements-notebooks.txt # for notebook 02 only, on your own machine
├── .streamlit/                # config.toml: navy and gold theme
├── notes/                     # 01_applications, 02_rai_concepts (lesson track)
├── notebooks/                 # 01_nyay_lens (audit and mitigation), 02_rai_dashboard (local only)
├── images/                    # dashboard views, aggregates only
├── data/                      # git-ignored; put the Kaggle CSV here
├── src/                       # data.py (cleaning), model.py (model, explanations, counterfactuals),
│                              #   fairness.py (metrics), mitigation.py, train.py, charts.py
├── models/                    # two models, model_card, fairness_metrics, threshold_grid (aggregates)
└── tests/                     # unit tests for src/ and models/, offline AppTest tests for app.py
```

## What I learned

- **Accuracy can hide everything.** 80.5% looked fine, and a one-line rule does as well. Only the numbers per group showed who was paying.
- **Deleting a column does not delete the information.** Without the gender column the gender gap stayed, because co-applicant income carries it. Merging two columns did more than removing three.
- **The cut-off is a fairness decision.** Moving it from 0.50 to 0.70 looks like a technical setting and opens a 35-point gap.
- **Fairness is a choice, not a score.** Two reasonable definitions pulled in opposite directions on the same data.
- **Check the file first.** The first download was the test file without labels, the second one lacked three columns. `load_raw()` now checks that every column is there.

## Credits

- **Curriculum and lesson structure:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License).
- **Dataset:** [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) on Kaggle, uploaded by altruistdelhite04 (licence unknown, not redistributed here).
- **Tools:** [Fairlearn](https://fairlearn.org) and the [Responsible AI Toolbox](https://github.com/microsoft/responsible-ai-toolbox) (both MIT).
- **Notes and code:** our own.
- **Author:** [Bhavesh Patil](https://github.com/bhaveshvinodpatil20)
- Built with [Raj Patil](https://github.com/rajpatil1390) (pair programming)
