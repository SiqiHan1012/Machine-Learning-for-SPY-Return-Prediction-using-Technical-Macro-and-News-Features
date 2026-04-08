# Machine Learning for SPY Return Prediction using Technical, Macro and News Features

This project studies short-horizon return prediction for SPY using a mix of market features and news-based features. The workflow starts from a prepared `dataset.csv`, splits the data into train, validation, and test periods, trains a selected model, and then evaluates the test-period strategy with both prediction and trading metrics.

The repository keeps the notebook workflow in a cleaner Python project structure. Market preprocessing, feature construction, model training, and backtest evaluation are separated into modules so the experiment can be reproduced from the command line.

## What the project does

- reads `dataset.csv`
- splits the sample into train / validation / test by time
- selects features with `SelectKBest`
- trains one model at a time
- generates predictions for the test period
- converts predictions into trading signals using the same backtest logic as the notebook
- reports MSE, Profit Factor, CAGR, Sharpe ratio, and final equity
- plots strategy equity against market equity
- generates news sentiment features with FNSPID dataset and FinBERT (need FNSPID dataset (a file named All_external.csv) in your path)

You can download All_external.csv from https://huggingface.co/datasets/Zihan1004/FNSPID/tree/main/Stock_news

## Project structure

```text
project/
├─ dataset.csv
├─ demo.py
├─ build_dataset.py
├─ requirements.txt
└─ src/
   ├─ __init__.py
   ├─ backtest.py
   ├─ config.py
   ├─ data.py
   ├─ lstm.py
   ├─ market_features.py
   ├─ models.py
   ├─ news_features.py
   └─ train.py
```

## Main files

- `demo.py`: entry point for training, testing, metric calculation, and plotting
- `build_dataset.py`: script for rebuilding `dataset.csv` from market data and FNSPID news data
- `src/data.py`: dataset loading, splitting, and feature selection
- `src/models.py`: tabular model definitions
- `src/lstm.py`: PyTorch implementation of the LSTM model
- `src/backtest.py`: signal generation and performance evaluation
- `src/news_features.py`: FNSPID preprocessing and FinBERT sentiment features
- `src/market_features.py`: market-side feature engineering

## Data

The project assumes `dataset.csv` is already included in the repository. That file is the final modeling dataset used by `demo.py`.

If needed, `build_dataset.py` can be used to reconstruct the dataset from the original market and news sources, but it is not required for the standard run of the project.

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Run

For the best result, run:
```bash
python demo.py --data dataset.csv --model ridge
```

Other models:
```bash
python demo.py --data dataset.csv --model svr
python demo.py --data dataset.csv --model random_forest
```

## Output

For each run, the script prints a summary containing:

- selected model
- MSE
- Profit Factor
- CAGR
- Sharpe ratio
- final equity
- number of selected features
- selected feature names

It also shows an equity curve plot comparing the strategy with the market benchmark.
