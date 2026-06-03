"""
Descarga datos para modelar P(plata >= 90 o 100 antes del 30-jul-2026).

Fuentes:
- yfinance: SI=F (silver futures), SLV (ETF), GC=F (oro), DX-Y.NYB (DXY),
  HG=F (cobre), CL=F (petroleo), ^TNX (10Y), ^VIX, ^TYX (30Y)
- Diario: 15+ años de historia
- Horario: ultimo periodo disponible (~730 dias)
"""
import os
import pandas as pd
import yfinance as yf

OUT = "/home/user/Projects/data"
os.makedirs(OUT, exist_ok=True)

TICKERS = {
    "SI=F":    "silver_futures",
    "SLV":     "slv_etf",
    "GC=F":    "gold_futures",
    "DX-Y.NYB":"dxy",
    "HG=F":    "copper",
    "CL=F":    "wti",
    "^TNX":    "ust10y",
    "^TYX":    "ust30y",
    "^VIX":    "vix",
    "PL=F":    "platinum",
    "PA=F":    "palladium",
}

def fetch(ticker, period, interval, label):
    df = yf.download(ticker, period=period, interval=interval,
                     progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.index.name = "datetime"
    path = os.path.join(OUT, f"{label}_{interval}.csv")
    df.to_csv(path)
    return df, path

print("=== DAILY (max history) ===")
for tk, lab in TICKERS.items():
    try:
        df, p = fetch(tk, "max", "1d", lab)
        print(f"  {tk:10s} {lab:18s} rows={len(df):5d}  range={df.index.min().date()}..{df.index.max().date()}")
    except Exception as e:
        print(f"  {tk}: ERR {e}")

print("\n=== HOURLY (max ~730d) ===")
for tk, lab in TICKERS.items():
    try:
        df, p = fetch(tk, "730d", "1h", lab)
        print(f"  {tk:10s} {lab:18s} rows={len(df):5d}  range={df.index.min()}..{df.index.max()}")
    except Exception as e:
        print(f"  {tk}: ERR {e}")

print("\nDone.")
