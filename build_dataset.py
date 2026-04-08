import argparse
import numpy as np
import pandas as pd

from src.market_features import build_market_features, download_market_data, load_market_data_from_csv

MARKET_SYMBOLS = [
    "AAPL", "MSFT", "AMZN", "NVDA", "GOOGL", "META",
    "JPM", "XOM", "UNH", "LLY", "JNJ", "PG", "HD", "COST", "AVGO"
]

FNSPID_START = "2015-01-01"
FNSPID_END = "2023-12-31"
READ_CHUNKSIZE = 300_000
MAX_NEWS_ROWS = 250_000


def normalize_symbol(x):
    if pd.isna(x):
        return None
    return str(x).strip().upper().replace(".", "-")


def load_fnspid_filtered(
    path,
    market_symbols,
    start_date="2015-01-01",
    end_date="2023-12-31",
    chunksize=300_000,
    max_rows=250_000
):
    symbols_set = {normalize_symbol(s) for s in market_symbols}
    wanted_cols = [
        "Date", "Article_title", "Stock_symbol", "Url", "Publisher", "Author",
        "Article", "Lsa_summary", "Luhn_summary", "Textrank_summary", "Lexrank_summary"
    ]

    keep_parts = []
    total_kept = 0

    for chunk in pd.read_csv(
        path,
        usecols=lambda c: c in wanted_cols,
        chunksize=chunksize,
        low_memory=False
    ):
        chunk["Stock_symbol"] = chunk["Stock_symbol"].map(normalize_symbol)
        chunk = chunk[chunk["Stock_symbol"].isin(symbols_set)].copy()
        if chunk.empty:
            continue

        chunk["Date"] = pd.to_datetime(chunk["Date"], errors="coerce", utc=True)
        chunk = chunk[
            chunk["Date"].between(
                pd.Timestamp(start_date, tz="UTC"),
                pd.Timestamp(end_date, tz="UTC")
            )
        ].copy()
        if chunk.empty:
            continue

        preferred_text_cols = [
            "Lsa_summary", "Luhn_summary", "Textrank_summary", "Lexrank_summary",
            "Article", "Article_title"
        ]

        text_col = None
        for c in preferred_text_cols:
            if c in chunk.columns:
                text_col = c
                break

        chunk["text_for_sentiment"] = ""
        if text_col is not None:
            chunk["text_for_sentiment"] = chunk[text_col].fillna("")

        if "Article_title" in chunk.columns:
            title = chunk["Article_title"].fillna("")
            chunk["text_for_sentiment"] = np.where(
                chunk["text_for_sentiment"].astype(str).str.len() > 20,
                chunk["text_for_sentiment"],
                title
            )

        chunk = chunk.rename(
            columns={
                "Date": "datetime",
                "Article_title": "headline",
                "Stock_symbol": "symbol",
                "Publisher": "publisher",
            }
        )

        keep = chunk[["datetime", "headline", "symbol", "publisher", "Url", "text_for_sentiment"]].copy()
        keep = keep.dropna(subset=["datetime", "symbol"])
        keep = keep[keep["text_for_sentiment"].astype(str).str.len() > 5]

        if not keep.empty:
            keep_parts.append(keep)
            total_kept += len(keep)

        if total_kept >= max_rows:
            break

    if not keep_parts:
        raise ValueError("No matching FNSPID rows were found. Check the path, symbol list, or date range.")

    news_raw = pd.concat(keep_parts, ignore_index=True).drop_duplicates()
    news_raw = news_raw.sort_values("datetime").reset_index(drop=True)
    return news_raw


def attach_finbert_scores(news_raw):
    import torch
    from scipy.special import softmax
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    finbert_name = "ProsusAI/finbert"

    tokenizer = AutoTokenizer.from_pretrained(finbert_name)
    model_finbert = AutoModelForSequenceClassification.from_pretrained(finbert_name).to(device)
    model_finbert.eval()

    def score_finbert(texts, batch_size=64):
        sent_scores = []
        labels = []
        id2label = model_finbert.config.id2label

        for i in range(0, len(texts), batch_size):
            batch = [str(x)[:512] for x in texts[i:i + batch_size]]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt"
            )
            enc = {k: v.to(device) for k, v in enc.items()}

            with torch.no_grad():
                logits = model_finbert(**enc).logits.detach().cpu().numpy()

            probs = softmax(logits, axis=1)

            for row in probs:
                prob_map = {id2label[j].lower(): row[j] for j in range(len(row))}
                pos = prob_map.get("positive", 0.0)
                neg = prob_map.get("negative", 0.0)
                sent_scores.append(pos - neg)
                labels.append(max(prob_map, key=prob_map.get))

        return np.array(sent_scores), np.array(labels)

    sent_score, sent_label = score_finbert(news_raw["text_for_sentiment"].tolist(), batch_size=64)
    news_raw["sent_score"] = sent_score
    news_raw["sent_label"] = sent_label
    return news_raw


def attach_simple_scores(news_raw):
    pos_words = {"beat", "upgrades", "surges", "rises", "jumps", "strong", "buy", "bullish"}
    neg_words = {"miss", "downgrade", "drops", "falls", "weak", "sell", "bearish", "cut"}

    def simple_score(text):
        t = str(text).lower()
        p = sum(w in t for w in pos_words)
        n = sum(w in t for w in neg_words)
        return float(p - n)

    news_raw["sent_score"] = news_raw["text_for_sentiment"].map(simple_score).astype(float)
    news_raw["sent_label"] = np.where(
        news_raw["sent_score"] > 0,
        "positive",
        np.where(news_raw["sent_score"] < 0, "negative", "neutral")
    )
    return news_raw


def build_daily_news_features(news_raw):
    news_raw = news_raw.copy()
    news_raw["date"] = news_raw["datetime"].dt.tz_convert(None).dt.normalize()
    news_raw["headline_len"] = news_raw["headline"].fillna("").astype(str).str.len()
    news_raw["abs_sent"] = news_raw["sent_score"].abs()
    news_raw["is_pos"] = news_raw["sent_score"].gt(0).astype(int)
    news_raw["is_neg"] = news_raw["sent_score"].lt(0).astype(int)

    daily_news = news_raw.groupby("date").agg(
        news_count=("headline", "count"),
        symbol_coverage=("symbol", "nunique"),
        sent_mean=("sent_score", "mean"),
        sent_std=("sent_score", "std"),
        sent_median=("sent_score", "median"),
        abs_sent_mean=("abs_sent", "mean"),
        abs_sent_max=("abs_sent", "max"),
        pos_share=("is_pos", "mean"),
        neg_share=("is_neg", "mean"),
        headline_len_mean=("headline_len", "mean")
    ).sort_index()

    daily_news["sent_std"] = daily_news["sent_std"].fillna(0.0)
    daily_news["news_count_z20"] = (
        (daily_news["news_count"] - daily_news["news_count"].rolling(20).mean()) /
        daily_news["news_count"].rolling(20).std()
    ).replace([np.inf, -np.inf], np.nan)

    daily_news["sent_decay_5"] = daily_news["sent_mean"].fillna(0.0).ewm(halflife=5, adjust=False).mean()
    daily_news["neg_pressure"] = daily_news["neg_share"] * daily_news["abs_sent_mean"]
    daily_news["sent_x_attention"] = daily_news["sent_mean"] * np.log1p(daily_news["news_count"])

    return daily_news


def merge_market_and_news(market_df, daily_news):
    df_news = market_df.copy()
    df_news.index = pd.to_datetime(df_news.index).tz_localize(None)
    daily_news = daily_news.copy()
    daily_news.index = pd.to_datetime(daily_news.index)

    df_news = df_news.join(daily_news, how="left")

    news_cols = [
        "news_count", "symbol_coverage", "sent_mean", "sent_std", "sent_median",
        "abs_sent_mean", "abs_sent_max", "pos_share", "neg_share",
        "headline_len_mean", "news_count_z20", "sent_decay_5",
        "neg_pressure", "sent_x_attention"
    ]

    for c in news_cols:
        if c not in df_news.columns:
            df_news[c] = 0.0
        df_news[c] = df_news[c].fillna(0.0)

    df_news["news_x_vix"] = df_news["sent_decay_5"] * df_news["vix_level_z"].fillna(0.0)
    df_news["neg_x_vix"] = df_news["neg_pressure"] * df_news["vix_level_z"].fillna(0.0)
    df_news["attention_x_vol"] = df_news["news_count_z20"].fillna(0.0) * df_news["volatility_10"].fillna(0.0)

    df_news = df_news.loc[: "2023-12-31"].copy()
    return df_news


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fnspid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--yfinance-data", default=None)
    parser.add_argument("--market-start", default="2015-01-01")
    parser.add_argument("--market-end", default="2024-12-31")
    parser.add_argument("--no-finbert", action="store_true")
    args = parser.parse_args()

    if args.yfinance_data:
        raw_market_data = load_market_data_from_csv(args.yfinance_data)
    else:
        raw_market_data = download_market_data(args.market_start, args.market_end)

    market_df = build_market_features(raw_market_data)

    news_raw = load_fnspid_filtered(
        args.fnspid,
        MARKET_SYMBOLS,
        start_date=FNSPID_START,
        end_date=FNSPID_END,
        chunksize=READ_CHUNKSIZE,
        max_rows=MAX_NEWS_ROWS
    )

    if args.no_finbert:
        news_raw = attach_simple_scores(news_raw)
    else:
        news_raw = attach_finbert_scores(news_raw)

    daily_news = build_daily_news_features(news_raw)
    dataset = merge_market_and_news(market_df, daily_news)

    dataset.to_csv(args.output)
    print(dataset.shape)
    print(args.output)


if __name__ == "__main__":
    main()