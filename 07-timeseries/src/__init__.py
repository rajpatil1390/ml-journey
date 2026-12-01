"""Reusable code for module 07 (Time Series Forecasting): Urja Drishti.

    data.py        load and reshape the lesson data, the Grid-India slice and the Kaggle file
    download.py    download the Grid-India (POSOCO) daily data and build the committed slice
    features.py    sliding windows, lag and calendar features, Fourier terms
    models.py      naive, seasonal-naive, SARIMA and SVR forecasters; the lockdown counterfactual
    evaluation.py  MAPE, RMSE, stationarity tests, backtests and the lockdown summary
    charts.py      Altair charts used by app.py

Import from notebooks with:  sys.path.append(".."); from src import ...
Import from app.py with:     from src import ...
"""
