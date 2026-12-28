# rnn-gru-stock-forecasting
Developed a stock market forecasting system using Simple RNN and GRU models with historical Yahoo Finance data. Used 30-day time-series windows to predict stock closing prices and compare model performance using MAE, RMSE, and training efficiency.
# RNN & GRU Stock Forecasting

## Overview

### What It Is
- A time-series exploratory data analysis (EDA) and deep learning forecasting notebook (`Untitled9.ipynb`, run on Google Colab with a T4 GPU) for Apple (`AAPL`) stock data.
- Prepares a TensorFlow/Keras workflow to compare recurrent models (`SimpleRNN` and `GRU`) on historical OHLCV data, with EDA and scaffolding in place and training/evaluation cells still to be completed.

### What It Does
- Downloads daily `AAPL` market data via `yfinance` (`2015-01-01` to `2025-12-31`; returned index `2015-01-02` to `2025-12-30`), normalizes multi-level columns, keeps `Open`, `High`, `Low`, `Close`, and `Volume`, and checks for missing values across 2,765 rows.
- Computes summary stats (`Close`: mean `105.90`, std `74.01`, min `20.53`, median `88.16`, max `285.20`; `Volume`: mean `1.11e8`, std `6.80e7`, min `1.79e7`, max `6.49e8`) and plots historical `Close`, `OHLC`, and `Volume`.
- Imports `MinMaxScaler`, `SimpleRNN`, `GRU`, `Dense`, `EarlyStopping`, `mean_squared_error`, and `mean_absolute_error` for upcoming windowed training and evaluation.

### How It Is Made
- Built in Python with `yfinance`, `tensorflow` (`2.22.0`, GPU detected), `scikit-learn`, `pandas`, `numpy`, and `matplotlib`.
- Structured for chronological train/val/test windowing, scaling, early stopping, and `MAE` / `MSE` / `RMSE` benchmarking on Google Colab.

## Dependencies

- `yfinance`
- `tensorflow`
- `scikit-learn`
- `pandas`
- `numpy`
- `matplotlib`

## Results Summary

| Model | Architecture | Status / Notes |
| :--- | :--- | :--- |
| Dataset & EDA Pipeline | Data / Viz | 2,765 rows, 5 cols, 0 nulls (`AAPL`, `2015-01-02` to `2025-12-30`) |
| SimpleRNN | Recurrent baseline | Imported; training & metrics pending |
| GRU | Gated recurrent | Imported; training & metrics pending |
