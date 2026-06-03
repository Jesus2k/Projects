"""
Feature engineering: indicadores tecnicos + cross-asset + macro.
Output: data/features_daily.csv  (alineado a fechas de plata)
"""
import os
import numpy as np
import pandas as pd
import ta

DATA = "/home/user/Projects/data"

def load(label, interval="1d"):
    df = pd.read_csv(os.path.join(DATA, f"{label}_{interval}.csv"),
                     index_col=0, parse_dates=True)
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None).normalize() if interval == "1d" else pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")]
    return df

# === Silver base ===
sl = load("silver_futures").rename(columns=str.lower)
sl = sl[["open","high","low","close","volume"]].dropna(subset=["close"])
sl["volume"] = sl["volume"].fillna(0)

# Returns
sl["ret_1d"]  = np.log(sl["close"]).diff()
sl["ret_5d"]  = np.log(sl["close"]).diff(5)
sl["ret_20d"] = np.log(sl["close"]).diff(20)
sl["ret_60d"] = np.log(sl["close"]).diff(60)

# Realized vol
sl["rv_5"]   = sl["ret_1d"].rolling(5).std()  * np.sqrt(252)
sl["rv_20"]  = sl["ret_1d"].rolling(20).std() * np.sqrt(252)
sl["rv_60"]  = sl["ret_1d"].rolling(60).std() * np.sqrt(252)

# Parkinson vol (uses H/L) - mejor estimador
sl["park_vol_20"] = (np.log(sl["high"]/sl["low"])**2).rolling(20).mean().apply(lambda x: np.sqrt(x/(4*np.log(2)))) * np.sqrt(252)

# Technical indicators
sl["rsi_14"] = ta.momentum.rsi(sl["close"], window=14)
sl["rsi_28"] = ta.momentum.rsi(sl["close"], window=28)
macd = ta.trend.MACD(sl["close"])
sl["macd"]      = macd.macd()
sl["macd_sig"]  = macd.macd_signal()
sl["macd_hist"] = macd.macd_diff()
bb = ta.volatility.BollingerBands(sl["close"], window=20, window_dev=2)
sl["bb_pct"]    = bb.bollinger_pband()    # 0=lower, 1=upper
sl["bb_width"]  = bb.bollinger_wband()
sl["atr_14"]    = ta.volatility.AverageTrueRange(sl["high"], sl["low"], sl["close"], window=14).average_true_range()
sl["atr_pct"]   = sl["atr_14"] / sl["close"]
sl["obv"]       = ta.volume.OnBalanceVolumeIndicator(sl["close"], sl["volume"]).on_balance_volume()
sl["obv_z"]     = (sl["obv"] - sl["obv"].rolling(60).mean()) / sl["obv"].rolling(60).std()
sl["adx_14"]    = ta.trend.ADXIndicator(sl["high"], sl["low"], sl["close"], window=14).adx()

# Moving averages
for w in (10, 20, 50, 100, 200):
    sl[f"sma_{w}"]   = sl["close"].rolling(w).mean()
    sl[f"px_sma{w}"] = sl["close"] / sl[f"sma_{w}"] - 1
sl["sma_cross_20_50"]   = sl["sma_20"] / sl["sma_50"] - 1
sl["sma_cross_50_200"]  = sl["sma_50"] / sl["sma_200"] - 1

# Distancia a maximos
sl["pct_from_high_252"] = sl["close"] / sl["high"].rolling(252).max() - 1
sl["pct_from_high_60"]  = sl["close"] / sl["high"].rolling(60).max()  - 1

# === Cross-asset ===
def add_xa(df, label, col="close", suffix=None):
    suf = suffix or label
    o = load(label).rename(columns=str.lower)
    s = o[col].reindex(df.index).ffill()
    df[f"{suf}_close"] = s
    df[f"{suf}_ret1"]  = np.log(s).diff()
    df[f"{suf}_ret5"]  = np.log(s).diff(5)
    df[f"{suf}_ret20"] = np.log(s).diff(20)
    return df

sl = add_xa(sl, "gold_futures", suffix="gold")
sl = add_xa(sl, "dxy", suffix="dxy")
sl = add_xa(sl, "copper", suffix="copper")
sl = add_xa(sl, "wti", suffix="wti")
sl = add_xa(sl, "vix", suffix="vix")
sl = add_xa(sl, "platinum", suffix="plat")
sl = add_xa(sl, "ust10y", suffix="ust10")
sl = add_xa(sl, "ust30y", suffix="ust30")

# Gold-silver ratio (clave para plata)
sl["gsr"] = sl["gold_close"] / sl["close"]
sl["gsr_z_60"] = (sl["gsr"] - sl["gsr"].rolling(60).mean()) / sl["gsr"].rolling(60).std()
sl["gsr_ret5"] = np.log(sl["gsr"]).diff(5)

# Real rates proxy
sl["real_rate_proxy"] = sl["ust10_close"] - sl["ust10_close"].rolling(252).mean()  # crude

# Curve
sl["curve_30_10"] = sl["ust30_close"] - sl["ust10_close"]

# Targets (next-day log return — usado para ML drift)
sl["y_ret_1d"] = sl["ret_1d"].shift(-1)
sl["y_ret_5d"] = (np.log(sl["close"]).shift(-5) - np.log(sl["close"]))

sl = sl.dropna(subset=["y_ret_1d"])
sl.to_csv(os.path.join(DATA, "features_daily.csv"))
print(f"Features daily: {sl.shape}  range {sl.index.min().date()}..{sl.index.max().date()}")
print(f"Cols: {list(sl.columns)}")
print(f"\nUltimas 3 filas (subset):")
print(sl[["close","ret_1d","rv_20","rsi_14","gsr","dxy_close","vix_close"]].tail(3))
