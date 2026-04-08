import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error


def build_signal(pred, index):
    pred = np.asarray(pred, dtype=float)
    scale = np.std(pred)
    if scale == 0 or np.isnan(scale):
        pred_scaled = pd.Series(np.zeros_like(pred), index=index)
    else:
        pred_scaled = pd.Series(pred / scale, index=index)

    threshold = np.percentile(np.abs(pred_scaled), 60)
    mask = np.abs(pred_scaled) > threshold

    signal = pred_scaled.copy()
    signal = signal * mask
    signal = signal.clip(-1, 1)
    signal = signal.shift(1).fillna(0)
    return signal


def evaluate_predictions(y_true, pred, ret_1):
    signal = build_signal(pred, ret_1.index)
    strategy_return = signal * ret_1
    market_return = ret_1
    equity = (1 + strategy_return).cumprod()
    market_equity = (1 + market_return).cumprod()

    mse = mean_squared_error(np.asarray(y_true), np.asarray(pred))

    profit = strategy_return[strategy_return > 0].sum()
    loss = -strategy_return[strategy_return < 0].sum()
    profit_factor = profit / loss if loss != 0 else np.nan

    years = len(strategy_return) / 252 if len(strategy_return) > 0 else np.nan
    final_equity = equity.iloc[-1] if len(equity) > 0 else np.nan
    cagr = final_equity ** (1 / years) - 1 if years and years > 0 and final_equity > 0 else np.nan

    std = strategy_return.std()
    sharpe_ratio = (strategy_return.mean() / std) * np.sqrt(252) if pd.notna(std) and std > 0 else np.nan

    return {
        "mse": float(mse),
        "profit_factor": float(profit_factor) if pd.notna(profit_factor) else np.nan,
        "cagr": float(cagr) if pd.notna(cagr) else np.nan,
        "sharpe_ratio": float(sharpe_ratio) if pd.notna(sharpe_ratio) else np.nan,
        "final_equity": float(final_equity) if pd.notna(final_equity) else np.nan,
        "signal": signal,
        "strategy_return": strategy_return,
        "market_return": market_return,
        "equity": equity,
        "market_equity": market_equity,
    }
