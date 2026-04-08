import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.market_features import build_market_feature_dataset, download_market_data, set_seed
from src.news_features import apply_sentiment_scores, build_daily_news_features, load_fnspid_filtered, merge_news_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fnspid", required=True)
    parser.add_argument("--output", default="dataset.csv")
    parser.add_argument("--no-finbert", action="store_true")
    args = parser.parse_args()

    set_seed()
    market_data = download_market_data()
    df = build_market_feature_dataset(market_data)
    news_raw = load_fnspid_filtered(args.fnspid)
    news_raw = apply_sentiment_scores(news_raw, use_finbert=not args.no_finbert)
    daily_news = build_daily_news_features(news_raw)
    dataset = merge_news_features(df, daily_news)
    dataset.to_csv(args.output)
    print(dataset.shape)
    print(args.output)


if __name__ == "__main__":
    main()
