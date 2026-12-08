# ML Journey

> **8 live machine-learning apps built on Microsoft's [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners), 7 of them with an Indian twist.**

[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![Live apps: 8](https://img.shields.io/badge/Live_apps-8-2ea44f?logo=streamlit&logoColor=white)](#project-gallery)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

<p align="center">
  <a href="https://review-radar-india.streamlit.app/"><img src="06-nlp/screenshot.png" height="135" alt="Review Radar: sentiment of a Hinglish product review"></a>
  <a href="https://urja-drishti.streamlit.app/"><img src="07-timeseries/screenshot.png" height="135" alt="Urja Drishti: the lockdown's impact on India's electricity demand"></a>
  <a href="https://dabbawala-q.streamlit.app/"><img src="08-reinforcement/screenshot.png" height="135" alt="Dabbawala Q: the learned tiffin route on a Mumbai grid"></a>
  <a href="https://nyay-lens.streamlit.app/"><img src="09-real-world/screenshot.png" height="135" alt="Nyay Lens: approval rates per group before and after a fairness repair"></a>
</p>

Each project takes one topic from raw data to a live app, with a write-up of what worked, what it was compared against, and what the model cannot do.

**[📘 Read the full ML Journey guide](docs/ML_JOURNEY_GUIDE.md)**: every concept we used, in simple English, with diagrams and interview questions.

**[🎨 Open the visual guide (PDF, 35 pages)](docs/ML_Journey_Visual_Guide.pdf)**: the same ideas and results in pictures, with one colour per ML type and a QR code for every app.

**[📗 Read the handbook (PDF, 48 pages)](docs/ML_Journey_Handbook.pdf)**: a 12-page tour of the projects, then the theory, formulas, results and limits of each one, with a source for every number.

## Project gallery

| Module | Project | ML type | What it does | Live app | Owner |
|---|---|---|---|---|---|
| [02](02-regression/) | **Pumpkin Price Predictor** | Regression | Predicts the wholesale price of pumpkins and guesses white or orange | [Open app](https://ml-journey-pumpkin.streamlit.app/) | Raj |
| [03](03-web-app/) | **Fasal Salah** | Classification, web app | Suggests three crops for a field, in English and Hindi | [Open app](https://fasal-salah.streamlit.app/) | Bhavesh |
| [04](04-classification/) | **Desi Dish Detective** | Classification | Guesses cuisine, Indian region and veg or non-veg from ingredients | [Open app](https://desi-dish-detective.streamlit.app/) | Raj |
| [05](05-clustering/) | **Lata Sur Sangam** | Clustering | Groups Lata Mangeshkar's songs by musical mood | [Open app](https://lata-sur-sangam.streamlit.app/) | Bhavesh |
| [06](06-nlp/) | **Review Radar** | NLP | Reads the sentiment of English, Hinglish and Hindi product reviews | [Open app](https://review-radar-india.streamlit.app/) | Raj |
| [07](07-timeseries/) | **Urja Drishti** | Time series | Forecasts electricity demand by state and estimates the lockdown's impact | [Open app](https://urja-drishti.streamlit.app/) | Bhavesh |
| [08](08-reinforcement/) | **Dabbawala Q** | Reinforcement learning | A dabbawala learns tiffin routes around jams and monsoon potholes | [Open app](https://dabbawala-q.streamlit.app/) | Raj |
| [09](09-real-world/) | **Nyay Lens** | Responsible AI | Audits a home-loan approval model for fairness | [Open app](https://nyay-lens.streamlit.app/) | Bhavesh |

[Module 01](01-intro/) holds our notes on the introduction lessons and has no live app.

## Meet the team

| | Owns | GitHub |
|---|---|---|
| **Raj Patil** | 02 Pumpkin Price Predictor, 04 Desi Dish Detective, 06 Review Radar, 08 Dabbawala Q | [@rajpatil1390](https://github.com/rajpatil1390) |
| **Bhavesh Patil** | 03 Fasal Salah, 05 Lata Sur Sangam, 07 Urja Drishti, 09 Nyay Lens | [@bhaveshvinodpatil20](https://github.com/bhaveshvinodpatil20) |

## Skills demonstrated

| Skill | Where to see it |
|---|---|
| Regression | [02](02-regression/): ten models compared, chosen by cross-validation |
| Classification | [03](03-web-app/), [04](04-classification/): leak-free evaluation, ONNX export |
| Clustering | [05](05-clustering/): k chosen by elbow, silhouette and stability |
| NLP | [06](06-nlp/): TF-IDF, a Hinglish layer, aspect-based sentiment |
| Time series | [07](07-timeseries/): a data-quality investigation, SARIMA, a tested counterfactual |
| Reinforcement learning | [08](08-reinforcement/): Q-learning checked against the exact optimum |
| Responsible AI | [09](09-real-world/): fairness audit, proxies, mitigation and its cost |
| Deployment | Eight apps on Streamlit Community Cloud, each with its own pinned requirements |
| CI | [GitHub Actions](.github/workflows/ci.yml): lint, pinned requirements, an app smoke run and each changed module's tests on pull requests |
| Testing | Streamlit AppTest and unit tests in modules 02 to 09, run in CI |
| Collaboration | Protected `main`, pull requests, required approval, Conventional Commits |

## How we work

```mermaid
flowchart LR
    B["Branch<br/>from main"] --> PR["Pull request"]
    PR --> R["Review<br/>one approval"]
    PR --> CI["CI<br/>lint + app smoke run + tests"]
    R --> M["Rebase and merge<br/>to main"]
    CI --> M
    M --> D["Streamlit<br/>Community Cloud"]
    D --> L["Live app"]
```

The full rules are in [CONTRIBUTING.md](CONTRIBUTING.md). The [engineering section](docs/ML_JOURNEY_GUIDE.md#4-engineering-and-collaboration) of the guide explains the workflow, CI, deployment and data licences.

<details>
<summary><b>Deploy a module to Streamlit Community Cloud</b></summary>

1. Go to [share.streamlit.io](https://share.streamlit.io) → **Create app** → *Deploy a public app from GitHub*.
2. Repository `rajpatil1390/ml-journey`, branch `main`, main file path `<module>/app.py`
   (e.g. `02-regression/app.py`).
3. **Advanced settings** → Python **3.12**.
4. Pick a custom subdomain such as `ml-journey-regression`, then deploy. Cloud installs the
   `requirements.txt` that sits next to `app.py`, so each module deploys with only its own dependencies.

</details>

## Tech stack

| Area | Tools |
|---|---|
| Language and data | Python 3.12, pandas, NumPy |
| Machine learning | scikit-learn, imbalanced-learn, statsmodels, NLTK, TextBlob, Gymnasium, Fairlearn, ONNX Runtime |
| Visualisation | Matplotlib, Seaborn, Altair, Plotly |
| Apps and hosting | Streamlit, Flask, Streamlit Community Cloud |
| Quality and CI | Ruff, GitHub Actions, branch protection with required reviews |

## Run locally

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

For notebook work and linting: `pip install -r requirements-dev.txt`, then `ruff check .`.

## Repository structure

```text
ml-journey/
├── 01-intro/                    # notes on the introduction lessons
├── 02-regression/ … 09-real-world/   # one mini-project per curriculum module
│   ├── app.py                   #   Streamlit app (loads models/)
│   ├── requirements.txt         #   pinned, module-only dependencies
│   ├── README.md                #   project write-up (from the template)
│   ├── notebooks/  data/  src/  models/  tests/
├── docs/                        # ML_JOURNEY_GUIDE.md, the visual guide (PDF and visual/build.py),
│                                #   the handbook (PDF and handbook/build_handbook.py), README_TEMPLATE.md
├── .github/                     # CI workflow, PR and issue templates
├── CONTRIBUTING.md              # working rules: branches, PRs, commits, modules, deploy
├── requirements-dev.txt         # dev tools: ruff, jupyterlab
└── ruff.toml                    # lint config (CI uses it)
```

## Credits

- **Curriculum, lessons and lesson datasets:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License). The code here is our own.
- **India-track datasets:** Atharva Ingle (crops, 03), Neha Prabhavalkar (Indian Food 101, 04), Rahil Parikh (Lata Mangeshkar songs, 05), mansithummar67 (product reviews, 06), Grid-India daily reports collated by [Robbie Andrew](https://robbieandrew.github.io/india/) (07) and altruistdelhite04 (loan data, 09).
- Not every dataset may be shared. Each module README gives the source, the licence and what is committed.

## License

[MIT](LICENSE)
