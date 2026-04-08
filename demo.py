import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.data import load_dataset
from src.models import list_models
from src.train import run_experiment


def to_printable(result):
    return {
        "model": result["model"],
        "mse": result["mse"],
        "profit_factor": result["profit_factor"],
        "cagr": result["cagr"],
        "sharpe_ratio": result["sharpe_ratio"],
        "final_equity": result["final_equity"],
        "n_features": len(result["selected_features"]),
        "selected_features": result["selected_features"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset.csv")
    parser.add_argument("--model", required=True, choices=list_models())
    parser.add_argument("--save", default=None)
    parser.add_argument("--save-plot", default=None)
    args = parser.parse_args()

    df = load_dataset(args.data)
    result = run_experiment(df, args.model)
    payload = to_printable(result)

    print(json.dumps(payload, indent=2))

    plt.figure(figsize=(10, 5))
    plt.plot(result["equity"], label="Best Strategy")
    plt.plot(result["market_equity"], label="Market")
    plt.legend()
    plt.show()

    if args.save_plot:
        plt.figure(figsize=(10, 5))
        plt.plot(result["equity"], label="Best Strategy")
        plt.plot(result["market_equity"], label="Market")
        plt.legend()
        plt.savefig(args.save_plot, bbox_inches="tight")

    if args.save:
        series = pd.DataFrame({
            "pred": np.asarray(result["pred"]),
            "signal": result["signal"].to_numpy(),
            "strategy_return": result["strategy_return"].to_numpy(),
            "market_return": result["market_return"].to_numpy(),
            "equity": result["equity"].to_numpy(),
            "market_equity": result["market_equity"].to_numpy(),
        }, index=result["index"])
        series.to_csv(args.save)


if __name__ == "__main__":
    main()
