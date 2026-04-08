import pandas as pd
import yfinance as yf


def load_market_data_from_csv(path):
    data = pd.read_csv(path, header=[0, 1], index_col=0)
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = pd.MultiIndex.from_tuples(
            [(str(a).strip(), str(b).strip()) for a, b in data.columns.to_list()]
        )

    return data


def download_market_data(start="2015-01-01", end="2024-12-31"):
    tickers = ["SPY", "^VIX", "GLD", "TLT"]
    data = yf.download(
        tickers,
        start=start,
        end=end,
        auto_adjust=False,
        progress=False,
        threads=False
    )
    data.index = pd.to_datetime(data.index)
    data = data.sort_index()
    return data


def build_market_features(data):
    close = data["Close"]
    volume = data["Volume"]
    high = data["High"]
    low = data["Low"]

    spy_close = close["SPY"]
    spy_vol = volume["SPY"]

    vix_close = close["^VIX"]
    gold_close = close["GLD"]
    bond_close = close["TLT"]

    spy_ret_1 = spy_close.pct_change(fill_method=None)
    target = spy_ret_1.rolling(3).sum().shift(-3)

    ret_1 = spy_close.pct_change(1, fill_method=None)
    ret_3 = spy_close.pct_change(3, fill_method=None)
    ret_5 = spy_close.pct_change(5, fill_method=None)
    ret_10 = spy_close.pct_change(10, fill_method=None)
    ret_20 = spy_close.pct_change(20, fill_method=None)

    sma_5 = spy_close.rolling(5).mean()
    sma_10 = spy_close.rolling(10).mean()

    ema_10 = spy_close.ewm(span=10, adjust=False).mean()
    ema_20 = spy_close.ewm(span=20, adjust=False).mean()

    sma_ratio_5 = spy_close / sma_5 - 1
    sma_ratio_10 = spy_close / sma_10 - 1
    ema_ratio_10 = spy_close / ema_10 - 1
    ema_ratio_20 = spy_close / ema_20 - 1

    volatility_5 = spy_ret_1.rolling(5).std()
    volatility_10 = spy_ret_1.rolling(10).std()

    hl_range = (high["SPY"] - low["SPY"]) / spy_close

    delta = spy_close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss
    rsi_14 = 100 - (100 / (1 + rs))
    rsi_dev = rsi_14 - 50

    ema_12 = spy_close.ewm(span=12, adjust=False).mean()
    ema_26 = spy_close.ewm(span=26, adjust=False).mean()

    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()
    macd_hist = macd - macd_signal

    ma_20 = spy_close.rolling(20).mean()
    std_20 = spy_close.rolling(20).std()
    bollinger_z = (spy_close - ma_20) / std_20

    vol_ratio_5 = spy_vol / spy_vol.rolling(5).mean() - 1
    vol_chg = spy_vol.pct_change(fill_method=None)

    vix_ret_1 = vix_close.pct_change(fill_method=None)
    gold_ret_1 = gold_close.pct_change(fill_method=None)
    bond_ret_1 = bond_close.pct_change(fill_method=None)

    vix_ret_3 = vix_close.pct_change(3, fill_method=None)
    vix_ret_5 = vix_close.pct_change(5, fill_method=None)

    gold_ret_3 = gold_close.pct_change(3, fill_method=None)
    gold_ret_5 = gold_close.pct_change(5, fill_method=None)

    bond_ret_3 = bond_close.pct_change(3, fill_method=None)
    bond_ret_5 = bond_close.pct_change(5, fill_method=None)

    vix_volatility_5 = vix_ret_1.rolling(5).std()
    gold_volatility_5 = gold_ret_1.rolling(5).std()
    bond_volatility_5 = bond_ret_1.rolling(5).std()

    stock_bond_spread = spy_ret_1 - bond_ret_1
    stock_gold_spread = spy_ret_1 - gold_ret_1
    stock_vix_spread = spy_ret_1 - vix_ret_1

    vix_ma_20 = vix_close.rolling(20).mean()
    vix_std_20 = vix_close.rolling(20).std()
    vix_level_z = (vix_close - vix_ma_20) / vix_std_20

    df = pd.DataFrame(
        {
            "target": target,
            "ret_1": ret_1,
            "ret_3": ret_3,
            "ret_5": ret_5,
            "ret_10": ret_10,
            "ret_20": ret_20,
            "sma_ratio_5": sma_ratio_5,
            "sma_ratio_10": sma_ratio_10,
            "ema_ratio_10": ema_ratio_10,
            "ema_ratio_20": ema_ratio_20,
            "volatility_5": volatility_5,
            "volatility_10": volatility_10,
            "hl_range": hl_range,
            "rsi_dev": rsi_dev,
            "macd": macd,
            "macd_signal": macd_signal,
            "macd_hist": macd_hist,
            "bollinger_z": bollinger_z,
            "vol_ratio_5": vol_ratio_5,
            "vol_chg": vol_chg,
            "vix_ret_1": vix_ret_1,
            "vix_level_z": vix_level_z,
            "gold_ret_1": gold_ret_1,
            "bond_ret_1": bond_ret_1,
            "vix_ret_3": vix_ret_3,
            "vix_ret_5": vix_ret_5,
            "gold_ret_3": gold_ret_3,
            "gold_ret_5": gold_ret_5,
            "bond_ret_3": bond_ret_3,
            "bond_ret_5": bond_ret_5,
            "vix_volatility_5": vix_volatility_5,
            "gold_volatility_5": gold_volatility_5,
            "bond_volatility_5": bond_volatility_5,
            "stock_bond_spread": stock_bond_spread,
            "stock_gold_spread": stock_gold_spread,
            "stock_vix_spread": stock_vix_spread,
        }
    )

    df = df.dropna()
    df.index = pd.to_datetime(df.index)
    return df