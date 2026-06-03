"""
1) Entrena XGBoost + LightGBM para drift (retorno diario esperado)
   - Walk-forward time-series CV
   - Residuos OOS guardados para bootstrap
2) Ajusta GJR-GARCH(1,1) Student-t en residuos
3) Monte Carlo: 100k trayectorias hasta 2026-07-30
   - Drift: ensemble ML (XGB+LGBM)
   - Vol: GJR-GARCH forecast
   - Shocks: bootstrap de innovaciones estandarizadas
   - Correccion de Brownian Bridge para barrier hit intra-dia
4) Output: P(max >= 90), P(max >= 100), P(close >= 90/100), histograma final
"""
import os
import json
import warnings
import numpy as np
import pandas as pd
from numpy.random import default_rng
from sklearn.metrics import r2_score, mean_squared_error
import xgboost as xgb
import lightgbm as lgb
from arch import arch_model

warnings.filterwarnings("ignore")

DATA = "/home/user/Projects/data"
OUT  = "/home/user/Projects/results"
os.makedirs(OUT, exist_ok=True)

# ------------------------------------------------------------------
# LOAD
# ------------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA, "features_daily.csv"),
                 index_col=0, parse_dates=True)
df = df.replace([np.inf, -np.inf], np.nan)

# Use post-2005 for stable feature set
df = df.loc["2005-01-01":].copy()

TARGET = "y_ret_1d"
DROP_COLS = ["y_ret_1d", "y_ret_5d", "open", "high", "low", "close", "volume", "obv",
             "sma_10","sma_20","sma_50","sma_100","sma_200",
             "gold_close","dxy_close","copper_close","wti_close","vix_close",
             "plat_close","ust10_close","ust30_close","gsr"]
FEATURES = [c for c in df.columns if c not in DROP_COLS]
print(f"Total filas: {len(df)} | Features: {len(FEATURES)}")

# Last available "today"
last_date  = df.index.max()
last_price = float(df["close"].iloc[-1])
print(f"Ultima fecha: {last_date.date()} | Precio: ${last_price:.3f}")

# Forecast horizon (trading days) - target Jul 30, 2026
TARGET_DATE = pd.Timestamp("2026-07-30")
# count business days
H = len(pd.bdate_range(last_date + pd.Timedelta(days=1), TARGET_DATE))
print(f"Horizonte: {H} dias habiles hasta {TARGET_DATE.date()}")

# ------------------------------------------------------------------
# Drop rows with NaN in features/target
# ------------------------------------------------------------------
data = df[FEATURES + [TARGET]].dropna()
X = data[FEATURES].values
y = data[TARGET].values
idx = data.index
print(f"Filas validas tras dropna: {len(data)}")

# ------------------------------------------------------------------
# Walk-forward CV: 5 folds, oldest train -> newest test
# ------------------------------------------------------------------
n = len(data)
fold_size = n // 6  # 5 folds, first 1/6 = initial train
folds = []
for k in range(5):
    train_end = fold_size * (k + 1)
    test_end  = min(fold_size * (k + 2), n)
    folds.append((np.arange(train_end), np.arange(train_end, test_end)))

xgb_params = dict(
    n_estimators=400, max_depth=4, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
    reg_lambda=1.0, objective="reg:squarederror", n_jobs=-1,
    tree_method="hist", verbosity=0,
)
lgb_params = dict(
    n_estimators=500, max_depth=-1, num_leaves=31, learning_rate=0.03,
    subsample=0.8, colsample_bytree=0.7, min_child_samples=20,
    reg_lambda=1.0, objective="regression", n_jobs=-1, verbose=-1,
)

oos_pred = np.full(n, np.nan)
fold_metrics = []
for k, (tr, te) in enumerate(folds):
    Xtr, ytr = X[tr], y[tr]
    Xte, yte = X[te], y[te]
    m1 = xgb.XGBRegressor(**xgb_params).fit(Xtr, ytr)
    m2 = lgb.LGBMRegressor(**lgb_params).fit(Xtr, ytr)
    p = 0.5 * m1.predict(Xte) + 0.5 * m2.predict(Xte)
    oos_pred[te] = p
    mse = mean_squared_error(yte, p)
    r2  = r2_score(yte, p)
    dac = float(np.mean(np.sign(p) == np.sign(yte)))  # directional accuracy
    fold_metrics.append(dict(fold=k, n_train=len(tr), n_test=len(te), mse=mse, r2=r2, dir_acc=dac))
    print(f"  fold {k}: train={len(tr):5d} test={len(te):5d} MSE={mse:.5f} R2={r2:+.4f} DirAcc={dac:.3f}")

# OOS residuals
mask_oos = ~np.isnan(oos_pred)
residuals_oos = y[mask_oos] - oos_pred[mask_oos]
print(f"\nResiduos OOS: n={len(residuals_oos)}, mean={residuals_oos.mean():.5f}, std={residuals_oos.std():.5f}")

# ------------------------------------------------------------------
# Final models trained on ALL data (for forecast)
# ------------------------------------------------------------------
m1_final = xgb.XGBRegressor(**xgb_params).fit(X, y)
m2_final = lgb.LGBMRegressor(**lgb_params).fit(X, y)

# Drift forecast for the LAST observation (today's features)
x_last = X[-1:].copy()
drift_today = 0.5 * float(m1_final.predict(x_last)[0]) + 0.5 * float(m2_final.predict(x_last)[0])
print(f"Drift ML para 'hoy' (1d): {drift_today:.5f}  ({drift_today*100:.3f}%)")

# Feature importance (XGB)
fi = pd.Series(m1_final.feature_importances_, index=FEATURES).sort_values(ascending=False)
print("\nTop 15 features (XGB importance):")
print(fi.head(15).to_string())

# ------------------------------------------------------------------
# GJR-GARCH(1,1) on OOS residuals (Student-t)
# Use in-sample returns for stability of vol estimation
# ------------------------------------------------------------------
ret_series = df["ret_1d"].dropna() * 100  # in pct for arch
am = arch_model(ret_series, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t")
res = am.fit(disp="off")
print("\nGJR-GARCH(1,1) Student-t:")
print(res.summary().tables[1])

# Forecast variance H steps ahead
fcast = res.forecast(horizon=H, reindex=False)
var_path = fcast.variance.values[-1] / 1e4  # back to decimal
sigma_path = np.sqrt(var_path)              # daily sigma
print(f"\nSigma forecast t+1: {sigma_path[0]*100:.3f}%/day  ->  ann ~ {sigma_path[0]*np.sqrt(252)*100:.1f}%")
print(f"Sigma forecast t+{H}: {sigma_path[-1]*100:.3f}%/day  ->  ann ~ {sigma_path[-1]*np.sqrt(252)*100:.1f}%")

# Standardized residuals for bootstrap (heavy tails)
std_resid = res.std_resid.dropna().values
print(f"Innovaciones estandarizadas: n={len(std_resid)}, kurt={pd.Series(std_resid).kurt():.2f}")

# ------------------------------------------------------------------
# Monte Carlo simulation
# Modelo: r_t = drift_ML(t) + sigma_t * z_t,  z_t ~ bootstrap from std_resid
# - drift_ML(t) = degrades from drift_today to long-run drift over H days
# - sigma_t = GARCH forecast path
# Barrier hit: usar correccion Brownian Bridge en cada paso
# ------------------------------------------------------------------
rng = default_rng(42)
N_PATHS = 100_000

# Long-run drift: media de retornos historicos
mu_long = float(ret_series.mean()) / 100
# Drift path: decae exponencialmente desde drift_today hacia mu_long
alpha = 0.85
drift_path = np.zeros(H)
drift_path[0] = drift_today
for t in range(1, H):
    drift_path[t] = alpha * drift_path[t-1] + (1-alpha) * mu_long

print(f"\nMonte Carlo: N={N_PATHS}, H={H} dias")
print(f"  drift inicial={drift_today:.5f}, drift_long={mu_long:.5f}")

# Sample shocks: bootstrap standardized residuals
shocks = rng.choice(std_resid, size=(N_PATHS, H), replace=True)
# Log returns per path
log_rets = drift_path[None, :] + sigma_path[None, :] * shocks  # (N, H)

# Cumulative log price
log_prices = np.log(last_price) + np.cumsum(log_rets, axis=1)
prices = np.exp(log_prices)
# Add t0 column
prices = np.concatenate([np.full((N_PATHS,1), last_price), prices], axis=1)

# Path-max for barrier hit (close-to-close)
path_max_close = prices.max(axis=1)

# Brownian bridge correction:
# For each step, given S_t and S_{t+1}, with daily sigma sigma_t:
#   P(no hit) = 1 - exp(-2 * ln(B/S_t) * ln(B/S_{t+1}) / (sigma_t^2))
# only valid when both S_t < B and S_{t+1} < B. For path with min above barrier => hit.
def barrier_prob(prices, sigma_path, B):
    """P(hit barrier B) for each path using BB correction (vectorized)."""
    N, Hp1 = prices.shape
    # close-to-close hit
    hit_close = (prices.max(axis=1) >= B)
    # For paths where close-to-close didn't hit, compute BB intra-step survival prob
    # log(B/S_t) and log(B/S_{t+1}) per step
    p = prices  # alias
    s_t   = p[:, :-1]
    s_tp1 = p[:, 1:]
    # sigma per step (broadcast)
    sig = sigma_path[None, :]  # (1, H)
    # ln(B/S) terms
    a = np.log(B / s_t)
    b = np.log(B / s_tp1)
    # bridge no-hit prob: 1 - exp(-2 a b / sig^2), valid when a>0 & b>0
    # otherwise (a<=0 or b<=0): close-to-close already says hit
    with np.errstate(divide="ignore", invalid="ignore"):
        bridge_no_hit = 1.0 - np.exp(-2.0 * a * b / (sig**2))
    # invalid (a<=0 or b<=0) -> step had a hit at boundary -> no_hit = 0
    invalid = (a <= 0) | (b <= 0)
    bridge_no_hit = np.where(invalid, 0.0, bridge_no_hit)
    # P(no hit across path) = prod over steps
    # But: where invalid, P=0 -> path is hit (good)
    log_no_hit = np.log(np.clip(bridge_no_hit, 1e-12, 1.0)).sum(axis=1)
    p_no_hit_path = np.exp(log_no_hit)
    # Simulate hit using uniform: hit if u > p_no_hit
    u = rng.random(N)
    hit_bridge = (u > p_no_hit_path)
    hit_any = hit_close | hit_bridge
    return hit_any, hit_close

hit90, close90 = barrier_prob(prices, sigma_path, 90.0)
hit100, close100 = barrier_prob(prices, sigma_path, 100.0)

P_hit_90  = float(hit90.mean())
P_hit_100 = float(hit100.mean())
P_close_90  = float(close90.mean())
P_close_100 = float(close100.mean())

# Final-date distribution stats
final = prices[:, -1]
qs = np.quantile(final, [0.05, 0.25, 0.5, 0.75, 0.95])

# Probability that any close >= barrier (touch via close)
P_any_close_ge_90  = float((prices.max(axis=1) >= 90).mean())
P_any_close_ge_100 = float((prices.max(axis=1) >= 100).mean())

result = {
    "as_of_date": str(last_date.date()),
    "spot": last_price,
    "target_date": str(TARGET_DATE.date()),
    "horizon_business_days": int(H),
    "drift_today_ml": drift_today,
    "drift_long_run": mu_long,
    "sigma_t1_daily": float(sigma_path[0]),
    "sigma_tH_daily": float(sigma_path[-1]),
    "sigma_t1_ann_pct": float(sigma_path[0]*np.sqrt(252)*100),
    "n_paths": N_PATHS,
    "P_touch_90":  P_hit_90,
    "P_touch_100": P_hit_100,
    "P_close_above_90":  P_any_close_ge_90,
    "P_close_above_100": P_any_close_ge_100,
    "final_price_q05": float(qs[0]),
    "final_price_q25": float(qs[1]),
    "final_price_q50": float(qs[2]),
    "final_price_q75": float(qs[3]),
    "final_price_q95": float(qs[4]),
    "fold_metrics": fold_metrics,
    "top_features": fi.head(20).to_dict(),
}

with open(os.path.join(OUT, "result.json"), "w") as f:
    json.dump(result, f, indent=2)

# Save sample paths and final distribution for plotting
np.save(os.path.join(OUT, "final_prices.npy"), final)
np.save(os.path.join(OUT, "sample_paths.npy"), prices[:500])

print("\n" + "="*60)
print("RESULTADOS")
print("="*60)
print(f"As of: {last_date.date()}  spot=${last_price:.3f}")
print(f"Target: {TARGET_DATE.date()}  ({H} dias habiles)")
print()
print(f"P(plata TOCA $90 antes del 30-jul)    = {P_hit_90*100:6.2f}%   [{P_any_close_ge_90*100:.2f}% via close]")
print(f"P(plata TOCA $100 antes del 30-jul)   = {P_hit_100*100:6.2f}%   [{P_any_close_ge_100*100:.2f}% via close]")
print()
print("Distribucion final (30-jul):")
print(f"  q05={qs[0]:6.2f}  q25={qs[1]:6.2f}  q50={qs[2]:6.2f}  q75={qs[3]:6.2f}  q95={qs[4]:6.2f}")
print()
print("Resultado guardado en results/result.json")
