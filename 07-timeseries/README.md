# Urja Drishti

> Forecast India's daily electricity demand, state by state, and estimate how much the COVID-19 lockdown cut it, with honest prediction intervals. *Urja Drishti* means "a view of energy".

[![Live Demo](https://img.shields.io/badge/Live_Demo-open_app-2ea44f?logo=streamlit&logoColor=white)](https://urja-drishti.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![statsmodels](https://img.shields.io/badge/statsmodels-0.15-4051B5)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.67-FF4B4B?logo=streamlit&logoColor=white)
[![CI](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml/badge.svg?event=pull_request)](https://github.com/rajpatil1390/ml-journey/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../LICENSE)

**Module 07: Time Series Forecasting**, part of [ML Journey](../README.md), our 10-day run through Microsoft's ML-For-Beginners.

### ▶ [Try the live app](https://urja-drishti.streamlit.app/)

![Screenshot of Urja Drishti: the Lockdown impact tab for All India, with an estimated change of -15.8% (90% interval -19.3% to -8.3%), 313,231 MU actual against 371,789 MU expected, and the chart of actual demand falling far below the no-lockdown counterfactual from 25 March 2020 and recovering by July](screenshot.png)

_Screenshot of the Lockdown impact tab for All India, taken from the same code that runs on Streamlit Community Cloud._

## Highlights

- **A broken dataset exposed:** 502 of 503 days in a public Kaggle file are real, but only 3 date labels are right. We switched to the official grid reports.
- **Lockdown impact with an honest range:** an estimated −15.8% for All India (90% interval −19.3% to −8.3%), 25 March – 30 June 2020.
- **The method was tested first:** a placebo test on 24 windows in 2019, when nothing special happened, gave the correction and the interval.
- **Every model faces a naive baseline:** SARIMA is best in 16 of 34 states, and for All India it is only just ahead.

## How it works

```mermaid
flowchart TD
    K["Kaggle file<br/>looked fine"] --> Q{"Do the dates<br/>make sense?"}
    Q -->|"No: 3 of 503 labels correct"| G["Switch to Grid-India daily reports<br/>2017 to 2021, 34 states and UTs"]
    G --> F["Forecast track<br/>4 models, test on Jan and Feb 2020"]
    G --> L["Lockdown track<br/>train up to 14 March 2020"]
    F --> S["SARIMA chosen"]
    L --> P["Placebo test<br/>24 windows in 2019"]
    P --> C["Counterfactual<br/>25 March to 30 June 2020"]
    C --> D["Actual minus expected<br/>= estimated impact"]
    S --> A["Streamlit app"]
    D --> A
```

## Problem and why it matters

India's grid operator has to match supply and demand every day, state by state, so it needs good short-term forecasts. In spring 2020 the COVID-19 lockdown shut factories, offices and shops almost overnight. **How much electricity did India not use, and where?** Nobody can measure a 2020 without the lockdown, so we forecast it from the years before and compare it with what happened.

## Dataset

| | Lesson track | India track |
|---|---|---|
| **Dataset** | Hourly electricity load and temperature, 2012–2014: `data/energy.csv` | Daily energy met per state, 2017–2021: `data/india_energy_met_2017_2021.csv` |
| **Origin** | GEFCom2014, the Global Energy Forecasting Competition 2014 | Grid-India (POSOCO) Daily Power Supply Position reports, collated into a CSV by [Robbie Andrew](https://robbieandrew.github.io/india/) |
| **Provided by** | Microsoft [ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries) (MIT License), copied unchanged | `python -m src.download`; the raw download stays git-ignored in `data/raw/` |
| **Size** | 26,304 hours × 2 columns, no missing hours | 63,841 rows × 3 columns (date, state, energy met in MU): 34 states and UTs plus the All India total, 1,826 days |
| **Target** | hourly load | daily energy met (MU) per state |
| **In this repo?** | Yes | Yes, a small slice with three columns |

**What "energy met" means.** The electricity a state actually received in a day, in **MU** (million units): 1 unit = 1 kWh, so 1 MU = 1 GWh. **All India** is the report's own national total. The 34 states add up to 97.8% of it; the rest is the Damodar Valley Corporation (DVC), railways and bulk consumers. On 10 June 2019 there is no report at all, and on 30 September 2020 only All India was reported. A few states also have a single zero. The loader fills these 1–3 days per state by interpolation in time.

**Licences and terms.**

- **Grid-India data:** the source page and its GitHub repository state **no licence**. The only stated term is a suggested citation, which we follow under [Credits](#credits). The numbers come from Grid-India's public daily reports. We commit only a small slice with three columns.
- **Kaggle file:** CC0: Public Domain.
- **Lesson data:** comes with the MIT-licensed curriculum.

### Data quality investigation

We started with the Kaggle dataset [Power Consumption In India (2019-2020)](https://www.kaggle.com/datasets/twinkle0705/state-wise-power-consumption-in-india) by twinkle0705 (file `long_data_.csv`, CC0: Public Domain). **Its weeks are real but shuffled, so we did not use it for modelling.** Both files come from the same daily reports, so for every Kaggle day we searched Grid-India for the day with the closest 33 state values (`match_to_reference` in `src/data.py`):

| Check | Result |
|---|---|
| Kaggle days that match a Grid-India day exactly (all 33 states) | **502 of 503** |
| Kaggle date labels that equal the true date | **3 of 503** |
| True dates covered | 7 Jan 2019 – 23 May 2020: 495 distinct days, 8 of them repeated |
| Runs of consecutive true days | 70 runs of 7 days, 2 of 6 and 1 of 1: real Monday–Sunday weeks |

**What happened.** The file is made of real weeks in a shuffled order. The date labels were then written in sequence over them, so a label says nothing about the numbers in its row.

<details>
<summary><b>The red flags, examples and why we switched</b></summary>

The Kaggle file has 16,599 rows: 33 states × 503 days, with the columns `States, Regions, latitude, longitude, Dates, Usage`. Its page says it covers early January 2019 to late May 2020. Before modelling, we checked the dates (`notebooks/02_urja_drishti.ipynb`, section 1).

**Red flags**

1. **Dates past the end of the data.** The labels run from 2 January 2019 to **5 December 2020**, seven months past the dataset's own description.
2. **Lockdown-level weeks labelled 2019.** India's lockdown began on 25 March 2020. During it, Delhi used about 45 MU a day and Maharashtra under 380 MU. The file has 14 days that low, and 11 of them carry 2019 labels. One example is the week labelled 30 January to 6 February 2019: Delhi 42–45 MU, Maharashtra 344–378 MU.
3. **Punjab's paddy-season level in "March 2019".** Punjab's demand more than doubles from mid-June to September, when farmers pump water for rice. The week the file labels 8–14 March 2019 averages **255 MU a day**. Grid-India's real March 2019 averages 115 MU and July 2019 averages 234 MU.

**Examples**

| Week as labelled in the file | Its true dates | What it is |
|---|---|---|
| 30 Jan – 6 Feb 2019 | 29 Mar – 4 Apr 2020 | the first full week of the lockdown |
| 8 – 14 Mar 2019 | 26 Aug – 1 Sep 2019 | Punjab's paddy season |
| 26 May – 2 Jun 2019 | 22 – 28 Mar 2020 | the Janata curfew and the start of the lockdown |
| 2 – 8 Jan 2019 (the first rows) | 30 Dec 2019 – 5 Jan 2020 | a week from the next winter |

**Why we switched.** With shuffled weeks, every date-based result would be wrong: the weekly and yearly patterns, the forecasts and the lockdown estimate. Rebuilding the order from the numbers alone isn't reliable either, because a February 2019 week looks much like a February 2020 week. So the India track uses Grid-India's daily reports, which have correct dates and cover 2017–2021, enough years to learn the yearly cycle and to show the recovery. The Kaggle CSV stays in `data/` unchanged, only to reproduce this check.

</details>

## Approach

| | Lesson track | India track |
|---|---|---|
| **What** | ML-For-Beginners [7-TimeSeries](https://github.com/microsoft/ML-For-Beginners/tree/main/7-TimeSeries), lessons 2–3, on the lesson's hourly `energy.csv`, scored with MAPE | Five years (2017–2021) of daily demand for 34 states and union territories: a forecast comparison, then the lockdown's impact |
| **Models compared** | Naive, SARIMA with walk-forward validation, SVR with a sliding window | Naive, seasonal naive (7-day), SARIMA, SVR; for the lockdown, a harmonic regression against "last year × growth" |
| **In the app** | Not used | SARIMA forecasts and the saved lockdown results |

<details>
<summary><b>Key ideas in plain words</b></summary>

- **Time series:** values in time order. We never shuffle rows, and a test period always comes *after* the training period, so a model never sees the future.
- **Stationary:** the average and spread stay the same over time. Most forecasting models assume it; demand with a trend and seasons isn't.
- **Differencing:** replace each value by its change from yesterday (d = 1), or from the same weekday last week (D = 1, s = 7). Changes are close to stationary.
- **ADF and KPSS tests:** two tests that ask "is it stationary?" from opposite sides. ADF's p < 0.05 says yes, KPSS's p < 0.05 says no. We trust the answer only when both agree.
- **ARIMA(p, d, q):** *AR* uses the last *p* values, *I* differences *d* times, *MA* uses the last *q* forecast errors. **SARIMA** adds the same for a season of length *s*: (P, D, Q, s).
- **AIC:** how well a model fits, minus a penalty for every extra parameter. Lower is better. We use it to pick SARIMA's orders.
- **Naive and seasonal naive forecasts:** "tomorrow = today" and "next Monday = last Monday". Simple baselines every model has to beat.
- **SVR (support vector regression):** learns a smooth function from inputs to a number. It doesn't know about time, so we give it a table: the last few days (lags), the weekday and the time of year. In the lesson, the inputs are a **sliding window** of the last 4 hours.
- **Walk-forward validation and backtests:** stand at a past date, forecast with only what was known then, compare with what happened, step forward and repeat.
- **MAPE:** mean absolute percentage error, "on average the forecast is x% off". **RMSE:** root mean squared error, in MU, where big misses count extra.
- **Fourier terms:** smooth sine and cosine waves with a one-year period. They let a linear model draw "summer high, winter low" with a few numbers.
- **Counterfactual:** a "what would have happened if..." estimate. Here: demand without the lockdown. It is a **model estimate, never a measurement**.
- **Placebo test:** run the counterfactual method on periods when nothing special happened. It should find "no effect"; how far off it is tells us how much to trust it.
- **Prediction interval:** a range that should contain the true value most of the time (90% here).

</details>

<details>
<summary><b>Lesson track, step by step</b> (<code>notebooks/01_lesson_arima_svr.ipynb</code>)</summary>

1. Load `energy.csv`. Train on 1 Nov – 29 Dec 2014 and test on 30–31 Dec 2014, as in the lesson. `MinMaxScaler` is fitted on the training hours only.
2. **Stationarity:** ADF and KPSS on the raw load, the hourly change, the change from the same hour yesterday, and both.
3. **SARIMA(4,1,0)(1,1,0,24)** on the training set. Then **walk-forward validation** with SARIMA(2,1,0)(1,1,0,24): a 720-hour window, 3 hours ahead, 46 refits.
4. **SVR** (RBF kernel, `gamma=0.5`, `C=10`, `epsilon=0.05`) on a 5-step sliding window: 4 hours in, the 5th out.
5. MAPE for each, next to a **naive** baseline the lesson doesn't have, then "Differences vs official solution".

</details>

<details>
<summary><b>India track, step by step</b> (<code>notebooks/02_urja_drishti.ipynb</code>, code in <code>src/</code>)</summary>

1. **Data quality investigation** (above), then load the Grid-India slice and reshape it to one column per state (`src/data.py`).
2. **Explore:** the national series, the six largest states, the weekday profile and a heatmap of state × month (each month relative to the state's own average).
3. **Stationarity:** ADF/KPSS and autocorrelation on log demand, its daily change and its weekly change.
4. **Forecast comparison** on a **pre-lockdown holdout**:
   - Models are trained on 2017–2019.
   - Every Wednesday from 1 Jan to 26 Feb 2020, each model forecasts the next 14 days from the data up to that day (9 × 14 days, before any COVID-19 measures).
   - Four models: naive, seasonal naive (7-day), SARIMA(2,1,1)(1,0,1,7) on log demand (orders picked by AIC), and SVR.
   - The SVR predicts the change from the same weekday last week from lag and calendar features. Its C and epsilon were tuned on a separate validation window (Oct–Dec 2019).
   - One model per state, scored with MAPE and RMSE.
5. **Lockdown impact:**
   - Train on 1 Jan 2017 – 14 Mar 2020.
   - Skip 15–24 March, when states closed one by one.
   - Forecast 25 Mar – 30 Jun 2020 and compare with the actual demand.
   - The counterfactual model is a **harmonic regression**: log demand = trend + yearly Fourier waves + weekday effects, with AR(2) errors.
   - It was chosen over a "same weekday last year × growth" baseline by a **placebo test** on 24 windows in 2019.
   - The placebo misses also give the **90% interval** and a correction for the method's typical bias.
   - Results are national, per state, per region and per month, with the last-year method as a cross-check.
6. **Recovery:** each month of 2020–2021 against the same month of 2019.
7. **Ship:**
   - SARIMA parameters refitted on all of 2017–2021 are saved to `models/sarima_params.json`. The app applies them to the history with a Kalman filter, so a forecast takes milliseconds and needs no refit.
   - Also saved: the holdout scores, the lockdown results and a model card.

</details>

## Results

Every number below is printed by the notebooks and comes from the files in `models/`.

### India track: forecasting 14 days ahead (pre-lockdown holdout, Jan–Feb 2020)

| Model | All India MAPE | All India RMSE (MU) | Median MAPE, 34 states | States where best |
|---|---|---|---|---|
| Naive | 2.71% | 132 | 5.37% | 8 |
| Seasonal naive (7-day) | 2.69% | 123 | 5.66% | 1 |
| **SARIMA(2,1,1)(1,0,1,7)** | **2.66%** | **121** | 5.27% | **16** |
| SVR (week-over-week changes) | 3.78% | 166 | **5.22%** | 9 |

How to read it:

- In a calm stretch, the simple baselines are hard to beat: for All India, SARIMA, the seasonal naive and the naive forecast are within 0.05 points of each other.
- By horizon, the naive forecast wins 1 day ahead (0.47% MAPE), the seasonal naive at 7 days, and SARIMA over the full 14 days.
- The SVR clearly beat the seasonal naive on the bumpier validation months (3.3% vs 5.2% MAPE, Oct–Dec 2019), but trails for All India here. Across states it is level with SARIMA.
- SARIMA is best in the most states, and its 90% intervals held 95% of actual days across all 35 series. **The app uses SARIMA.**
- State MAPEs are higher than All India's because single states are noisier: national totals average out local ups and downs.

### India track: lockdown impact, 25 March – 30 June 2020 (estimate)

**All India: about 16% less electricity than expected.**

| | Value |
|---|---|
| Actual demand | 313,231 MU |
| Expected without the lockdown (counterfactual) | 371,789 MU |
| **Estimated change** | **−15.8%** |
| 90% interval | −19.3% to −8.3% |
| Uncorrected model / cross-check (last year × growth) | −17.8% / −19.5% |
| By month: 25–31 March, April, May, June | −26.1%, −24.0%, −13.8%, −7.5% |
| Placebo test, 24 windows in 2019: daily MAPE, median miss | 5.9%, −2.4% |

**Top-10 states by estimated drop** (all 34 are in the app and in `models/lockdown_impact.csv`):

| # | State | Region | Estimated change | 90% interval | April | June | Cross-check (last year × growth) |
|---|---|---|---|---|---|---|---|
| 1 | Dadra & Nagar Haveli | West | **−63.1%** | −64.0% to −62.3% | −85.2% | −39.2% | −62.2% |
| 2 | Daman & Diu | West | **−50.6%** | −51.3% to −49.4% | −68.8% | −33.0% | −51.2% |
| 3 | Goa | West | **−33.1%** | −35.6% to −29.3% | −42.3% | −28.9% | −22.9% |
| 4 | Delhi | North | **−31.6%** | −33.7% to −27.4% | −42.1% | −20.4% | −30.8% |
| 5 | Chandigarh | North | **−30.7%** | −37.5% to −24.2% | −43.7% | −16.1% | −32.8% |
| 6 | Himachal Pradesh | North | **−30.7%** | −33.8% to −28.6% | −51.8% | −10.8% | −26.2% |
| 7 | Uttarakhand | North | **−29.9%** | −32.2% to −26.5% | −43.9% | −13.2% | −29.9% |
| 8 | Puducherry | South | **−26.3%** | −29.9% to −23.6% | −43.0% | −12.6% | −23.5% |
| 9 | Haryana | North | **−24.0%** | −26.6% to −17.6% | −38.8% | −10.8% | −24.5% |
| 10 | Gujarat | West | **−21.4%** | −25.1% to −9.1% | −28.2% | −14.6% | −24.2% |

Among the 17 large states (at least 50 MU a day), the biggest drops were Delhi (−31.6%), Haryana (−24.0%), Gujarat (−21.4%), West Bengal (−19.1%) and Chhattisgarh (−16.6%). Maharashtra fell −15.6% and Uttar Pradesh −13.4%. By region: West −18.1%, North −17.3%, East −12.1%, South −11.3%, North-East −9.7%.

What the pattern says:

- **Factory territories fell most.** Dadra & Nagar Haveli and Daman & Diu use most of their electricity in factories, and the factories shut.
- **Commercial, tourist and industrial-hub areas fell by 25–33%:** offices, shops, hotels and factory estates closed.
- **Farming states fell less and recovered first.** Farm work was exempt. Punjab fell 38% in April but was 6% above the counterfactual in June, when paddy pumping started.
- **12 states have intervals that include 0%:** Mizoram, Madhya Pradesh, Telangana, Tripura, Andhra Pradesh, Bihar, Odisha, Manipur, Jammu & Kashmir and Ladakh, Karnataka, Nagaland and Sikkim. Their demand swings a lot from year to year with rain and farming, or the series is small and noisy, so the lockdown can't be separated from normal ups and downs there.
- **The two counterfactual methods agree on the ranking** (correlation 0.84 across states).

**Recovery:** All India demand was back above the same month of 2019 from September 2020 (+4.6%), and stayed above it for most of 2021. The exception is May–June 2021, during the second COVID-19 wave (−9.1% in May).

### Lesson track: hourly load, 30–31 December 2014

| Model | Scored on | MAPE | Official solution |
|---|---|---|---|
| Naive: next hours = last hour | 1–3 hours ahead | 6.46% | – |
| SARIMA(2,1,0)(1,1,0,24), walk-forward | 1–3 hours ahead | **1.14%** | 1.15% |
| Naive: next hour = last hour | 1 hour ahead | 3.43% | – |
| SARIMA(2,1,0)(1,1,0,24), walk-forward | 1 hour ahead | **0.56%** | 0.56% |
| SVR, 4-hour sliding window | training hours | 1.72% | 1.72% |
| Naive: next hour = last hour | test, 44 hours | 3.56% | – |
| SVR, 4-hour sliding window | test, 44 hours | **1.26%** | 1.26% |
| SVR, 4-hour sliding window | all of 2012–2014 (not a fair test) | 2.06% | 2.06% |

Our numbers match the official solution, so the reproduction is faithful. Both models beat the naive baseline by a wide margin.

<details>
<summary><b>Compared with the official solution notebooks</b></summary>

- **pandas 3:** the solution uses `freq='H'`, which raises `ValueError: Invalid frequency: H` in pandas 3.1, so its helper no longer runs. We use `freq="h"`.
- **No baseline:** the solution has no naive baseline to put its MAPE in context.
- **Stationarity:** explained, but never tested.
- **Horizon columns:** the lesson README builds the shifted test columns with `range(1, HORIZON+1)`, which makes one column too many for 3 forecasts. The solution notebook uses `range(1, HORIZON)`.
- **Long logs:** the walk-forward loop prints two lines for each of its 46 refits.
- **SVR "full dataset" score:** it includes the training hours, and hours outside the scaler's 0–1 range.

The full table is at the end of notebook 01.

</details>

## Key ML concepts

| Concept | In one line | Learn more |
|---|---|---|
| SARIMA and SVR | Forecast from past values and the season, or from lags and the calendar | [Guide: module 07](../docs/ML_JOURNEY_GUIDE.md#module-07-urja-drishti) |
| Walk-forward validation | Train on the past, test on the future, step forward | [Guide: module 07](../docs/ML_JOURNEY_GUIDE.md#module-07-urja-drishti) |
| Counterfactual and placebo test | Estimate what would have happened, after testing the method | [Guide: module 07](../docs/ML_JOURNEY_GUIDE.md#module-07-urja-drishti) |
| Baselines | Simple forecasts that every model has to beat | [Guide: key ideas](../docs/ML_JOURNEY_GUIDE.md#24-key-ideas) |
| MAPE and RMSE | The average miss in percent, and in MU | [Guide: metrics](../docs/ML_JOURNEY_GUIDE.md#25-metrics-cheat-sheet) |

## Limitations and honest notes

- **Short history.** The counterfactual learns the yearly cycle from just over three years (2017 to mid-March 2020). One unusual year weighs a lot: 2019 had weak growth (+1.3%) and a long, wet monsoon, which is why the method over-forecast by 2.4% in the placebo test.
- **A one-off shock.** The lockdown happened once, so there is no second lockdown to check the method against. The placebo test only shows how the method behaves when *nothing* happens.
- **The counterfactual is a model estimate, not a measurement.** It has no weather data. A cooler or rainier spring 2020 would also lower demand and would be counted as "lockdown". Holidays that move between years (Holi, Eid) aren't modelled either.
- **The interval covers the method's error in normal times**, as seen in 24 placebo windows from one year. It doesn't cover everything that could go wrong, such as a structural break.
- **Short-term forecasts** were compared over 9 weeks of a calm period. In bumpier periods the ranking can change, as the SVR's validation result shows.
- **States are not the whole grid.** The 34 states and UTs are 97.8% of All India; DVC, railways and bulk consumers are left out of the per-state view.

## Tech stack

| Area | Tools |
|---|---|
| Models and data | statsmodels, scikit-learn, pandas, NumPy |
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
pip install -r 07-timeseries/requirements.txt
streamlit run 07-timeseries/app.py
```

**macOS / Linux (bash)**

```bash
git clone https://github.com/rajpatil1390/ml-journey.git
cd ml-journey
python -m venv .venv
source .venv/bin/activate
pip install -r 07-timeseries/requirements.txt
streamlit run 07-timeseries/app.py
```

**Retrain:** also run `pip install -r requirements-dev.txt`, then run the notebooks in `07-timeseries/notebooks/` top to bottom with the virtual environment active.

- Notebook 01 takes about 2 minutes and notebook 02 about 5.
- Notebook 02 writes `sarima_params.json`, `holdout_scores.csv`, `lockdown_impact.csv`, `lockdown_daily.csv` and `model_card.json` to `07-timeseries/models/`.
- Both notebooks run from the committed CSVs.

To rebuild the Grid-India slice from a fresh download (about 4 MB, saved to the git-ignored `data/raw/`):

```bash
cd 07-timeseries
python -m src.download
```

### Tests

They need no browser and no network. `test_app.py` also runs the app with every remote connection blocked. The same commands work in PowerShell and bash:

```bash
python 07-timeseries/tests/test_src.py
python 07-timeseries/tests/test_app.py
```

## Project structure

```text
07-timeseries/
├── app.py             # Streamlit app: state forecast (7/14 days, 90% interval), lockdown impact, drop by state
├── .streamlit/        # config.toml: theme (deep blue and saffron)
├── requirements.txt   # pinned dependencies for this module only (used by Streamlit Cloud)
├── notebooks/         # 01_lesson_arima_svr (lesson track), 02_urja_drishti (India track)
├── data/              # energy.csv (lesson), india_energy_met_2017_2021.csv (Grid-India slice),
│                      #   long_data_.csv (Kaggle, only for the data quality check); raw/ is git-ignored
├── src/               # data.py (loading, reshaping, Kaggle check), download.py (Grid-India download + slice),
│                      #   features.py (sliding window, lags, Fourier terms), models.py (baselines, SARIMA, SVR,
│                      #   counterfactuals), evaluation.py (MAPE, RMSE, tests, backtests, lockdown study),
│                      #   charts.py (Altair charts for the app)
├── models/            # sarima_params.json, holdout_scores.csv, lockdown_impact.csv, lockdown_daily.csv, model_card.json
└── tests/             # unit tests for src/, AppTest tests for app.py
```

## What I learned

- **Check the dates before anything else.** The Kaggle file looked fine and had a free licence, but its weeks were shuffled. Only a comparison with the official reports showed it: 502 of 503 days were real, yet only 3 labels were right. In time series, the dates are the data.
- **A forecast needs a baseline next to it.** The lesson's 0.56% MAPE sounds great, and it is: the naive forecast is 3.4%. In India's calm early 2020, "next Monday = last Monday" was almost as good as SARIMA.
- **Stationarity is something you test, not assume.** ADF and KPSS showed why SARIMA needs d = 1 and a weekly season, and why the SVR works better on week-over-week changes than on raw levels.
- **A counterfactual has to prove itself on placebo periods first.** Running the method on 2019, when nothing happened, showed that it over-forecasts by about 2.4%. That gave us the correction and an honest interval instead of a single, overconfident number.

## Credits

- **Curriculum, lesson structure and hourly load data:** [Microsoft ML-For-Beginners](https://github.com/microsoft/ML-For-Beginners) (MIT License). The load data is from GEFCom2014.
- **India data:** Grid-India (formerly POSOCO), Daily Power Supply Position reports, collated by Robbie Andrew. As the source page suggests: Andrew, R. (2026): "Indian Energy and Emissions Data", available at: https://robbieandrew.github.io/india/ (accessed: 1 December 2026). The data were originally collated for Andrew, R. 2020: "Timely estimates of India's annual and monthly fossil CO₂ emissions", *Earth System Science Data* 12, 2411–2421, [doi:10.5194/essd-12-2411-2020](https://doi.org/10.5194/essd-12-2411-2020).
- **First source examined:** [Power Consumption In India (2019-2020)](https://www.kaggle.com/datasets/twinkle0705/state-wise-power-consumption-in-india) by twinkle0705 on Kaggle (CC0: Public Domain). Its date problem is described above.
- **Code:** our own; we compared it with the lesson's `/solution` afterwards.
- **Author:** [Bhavesh Patil](https://github.com/bhaveshvinodpatil20)
- Built with [Raj Patil](https://github.com/rajpatil1390) (pair programming)
