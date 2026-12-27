<!--
  MODULE README TEMPLATE
  ======================
  Every project README (modules 02 to 09) follows this file (see CONTRIBUTING.md). Keep the section order.
  Replace every {{TOKEN}}. Results must be real numbers from the notebook. Put long details in <details> blocks,
  so that the page stays easy to scan. Delete this comment when the README is final.

  {{TITLE}} project name · {{PITCH}} one line: the problem, the solution, the India angle · {{MODULE_NUM}} e.g. 02 ·
  {{MODULE_DIR}} e.g. 02-regression · {{TOPIC}} e.g. Regression · {{LIVE_DEMO_URL}} https://<subdomain>.streamlit.app/ ·
  {{LESSON_URL}} the lesson folder in ML-For-Beginners · {{GUIDE_ANCHOR}} the module's heading in docs/ML_JOURNEY_GUIDE.md ·
  {{AUTHOR}} and {{PARTNER}} [Name](https://github.com/<username>)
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

- **{{HIGHLIGHT_1}}** the strongest honest number, and what it was measured on
- **{{HIGHLIGHT_2}}** a decision that made the result trustworthy
- **{{HIGHLIGHT_3}}** something surprising in the data or the comparison

## How it works

{{MERMAID_DIAGRAM}} from the data to the app, then the problem and the approach in `<details>`.

The ideas behind it, in simple English: [the guide's chapter on this module](../docs/ML_JOURNEY_GUIDE.md#{{GUIDE_ANCHOR}}).

## Results

| Model | Metric | Score | Notes |
|---|---|---|---|
| _Baseline_ | | | |
| _Final model_ | | | |

**In plain English:** {{MEANING}}, and how it compares with the ML-For-Beginners `/solution`.

## Limitations

- {{LIMITATION}}: what the model cannot do, and what the data cannot show

## Lessons learned

- {{LESSON}}: a surprise in the data, or a mistake and how it was fixed

## Data and licence

| | |
|---|---|
| **Dataset** | {{DATASET}}, linked to its original source |
| **Origin** | who collected it, and its licence |
| **Provided by** | Microsoft [ML-For-Beginners]({{LESSON_URL}}) (MIT License) |
| **Size** | rows × columns after cleaning |
| **Target** | the column we predict, or "none (unsupervised)" |
| **In this repo?** | yes, or download only (with the steps below) |

The code is under the [MIT License](../LICENSE).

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

## Team

| | |
|---|---|
| **Built by** | {{AUTHOR}} |
| **Pair-programmed with and reviewed by** | {{PARTNER}} |

## Credits

- **Curriculum and lesson structure:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License).
- **Dataset:** {{DATASET_AUTHOR}}, link and licence
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
