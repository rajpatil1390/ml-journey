<!--
  MODULE README TEMPLATE
  ======================
  Every project README (modules 02 to 09) follows this file (see CONTRIBUTING.md). Keep the section order.

  1. Replace every {{TOKEN}}:
       {{TITLE}}          project name, e.g. "Pumpkin Price Predictor"
       {{PITCH}}          one line: the problem, the solution, the India angle
       {{MODULE_NUM}}     two-digit module number, e.g. 02
       {{MODULE_DIR}}     folder name, e.g. 02-regression
       {{TOPIC}}          curriculum topic, e.g. Regression
       {{LIVE_DEMO_URL}}  https://<subdomain>.streamlit.app/
       {{LESSON_URL}}     link to the matching ML-For-Beginners lesson folder
       {{GUIDE_ANCHOR}}   the module's heading in docs/ML_JOURNEY_GUIDE.md, e.g. module-02-pumpkin-price-predictor
       {{AUTHOR}}         [Name](https://github.com/<username>), the module's owner
       {{PARTNER}}        [Name](https://github.com/<username>)
  2. Fill every section marked _TODO_. Results must be real numbers from the notebook.
  3. Add a badge for each main library. Put long details in <details> blocks, so the page stays easy to scan.
  4. At most one emoji per heading.
  5. Delete these comments when the README is final.
-->

# {{TITLE}}

> {{PITCH}}

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)]({{LIVE_DEMO_URL}})
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module {{MODULE_NUM}}: {{TOPIC}}**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app]({{LIVE_DEMO_URL}})

![Screenshot of the {{TITLE}} app](screenshot.png)

## Highlights

- _TODO: 3–4 bullets with the strongest results and decisions_

## How it works

_TODO: a Mermaid flowchart from the data to the app_

## Problem and why it matters

_TODO: 2–3 sentences._

## Dataset

| | |
|---|---|
| **Dataset** | _TODO: name, linked to its original source_ |
| **Origin** | _TODO: who collected it, and its licence_ |
| **Provided by** | Microsoft [ML-For-Beginners]({{LESSON_URL}}) (MIT License) |
| **Size** | _TODO: rows × columns after cleaning_ |
| **Target** | _TODO: the column we predict, or "none (unsupervised)"_ |
| **In this repo?** | _TODO: yes, or download only (with the steps below)_ |

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | _TODO_ | _TODO_ |
| **Models compared** | _TODO_ | _TODO_ |
| **In the app** | _TODO_ | _TODO_ |

## Results

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline_ | _TODO_ | _TODO_ | _TODO_ |
| _Final model_ | _TODO_ | _TODO_ | _TODO_ |

**In plain English:** _TODO: what the numbers mean, and how they compare with the ML-For-Beginners `/solution`._

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| _TODO_ | _TODO_ | [Guide: module {{MODULE_NUM}}](../docs/ML_JOURNEY_GUIDE.md#{{GUIDE_ANCHOR}}) |

## Limitations and honest notes

- _TODO: what the model cannot do, and what the data cannot show_

## Tech stack

| Area | Tools |
|---|---|
| Model and data | _TODO_ |
| App | Streamlit, Streamlit Community Cloud |

## Run locally

Requires Python 3.12.

**Windows (PowerShell)**

```powershell
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r {{MODULE_DIR}}/requirements.txt
streamlit run {{MODULE_DIR}}/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r {{MODULE_DIR}}/requirements.txt
streamlit run {{MODULE_DIR}}/app.py
```

**Retrain:** also run `pip install -r requirements-dev.txt`, then run the notebook in `{{MODULE_DIR}}/notebooks/` top to bottom. It writes the model to `{{MODULE_DIR}}/models/`.

### Tests

```bash
python {{MODULE_DIR}}/tests/test_app.py
```

## Project structure

```text
{{MODULE_DIR}}/
├── app.py             # Streamlit app; loads the saved model from models/
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── notebooks/         # exploration and training; runs top to bottom
├── data/              # small datasets (large or raw files are git-ignored)
├── src/               # reusable code shared by the notebooks and app.py
├── models/            # trained model(s) loaded by app.py
└── tests/             # AppTest tests for app.py, unit tests for src/
```

## What I learned

- _TODO: a concept that finally clicked_
- _TODO: something that surprised us in the data_
- _TODO: a mistake, and how it was fixed_

## Credits

- **Curriculum and lesson structure:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License).
- **Dataset:** _TODO: author, link and licence_
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
- **Author:** {{AUTHOR}}
- Built with {{PARTNER}} (pair programming)
