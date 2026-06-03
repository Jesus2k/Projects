"""
Version robusta:
- ML drift mostro R2<0 OOS -> NO confiamos en su nivel, lo usamos solo como
  pequena correccion sobre el drift historico (shrinkage agresivo).
- 3 escenarios de drift:
    (A) Drift cero (martingala, neutral al riesgo aprox)
    (B) Drift = mu historico
    (C) Drift = mu hist + 0.2 * (mu_ML - mu_hist)   (shrinking 80%)
- Volatilidad: GJR-GARCH Student-t (sin cambios, esta bien calibrada)
- Innovaciones: bootstrap de residuos estandarizados (colas reales)
- 200k trayectorias por escenario
- Brownian Bridge correction para barrier hit intra-dia
"""
import os, json, warnings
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

df = pd.read_csv(os.path.join(DATA, "features_daily.csv"),
                 index_col=0, parse_dates=True).replace([np.inf,-np.inf], np.nan)
df = df.loc["2005-01-01":].copy()

TARGET = "y_ret_1d"
DROP_COLS = ["y_ret_1d","y_ret_5d","open","high","low","close","volume","obv",
             "sma_10","sma_20","sma_50","sma_100","sma_200",
             "gold_close","dxy_close","copper_close","wti_close","vix_close",
             "plat_close","ust10_close","ust30_close","gsr"]
FEATURES = [c for c in df.columns if c not in DROP_COLS]

last_date  = df.index.max()
last_price = float(df["close"].iloc[-1])
TARGET_DATE = pd.Timestamp("2026-07-30")
H = len(pd.bdate_range(last_date + pd.Timedelta(days=1), TARGET_DATE))

data = df[FEATURES + [TARGET]].dropna()
X = data[FEATURES].values
y = data[TARGET].values
n = len(data)

# Walk-forward CV
fold_size = n // 6
folds = [(np.arange(fold_size*(k+1)), np.arange(fold_size*(k+1), min(fold_size*(k+2), n))) for k in range(5)]

xgb_params = dict(n_estimators=400, max_depth=4, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.7, min_child_weight=5,
                  reg_lambda=1.0, objective="reg:squarederror", n_jobs=-1,
                  tree_method="hist", verbosity=0)
lgb_params = dict(n_estimators=500, num_leaves=31, learning_rate=0.03,
                  subsample=0.8, colsample_bytree=0.7, min_child_samples=20,
                  reg_lambda=1.0, objective="regression", n_jobs=-1, verbose=-1)

oos = np.full(n, np.nan)
for tr, te in folds:
    m1 = xgb.XGBRegressor(**xgb_params).fit(X[tr], y[tr])
    m2 = lgb.LGBMRegressor(**lgb_params).fit(X[tr], y[tr])
    oos[te] = 0.5*m1.predict(X[te]) + 0.5*m2.predict(X[te])

mask = ~np.isnan(oos)
r2_oos = r2_score(y[mask], oos[mask])
print(f"R2 OOS ensemble: {r2_oos:+.5f}  (negativo -> sin alpha real en drift)")

# Final models -> drift_today prediction
m1f = xgb.XGBRegressor(**xgb_params).fit(X, y)
m2f = lgb.LGBMRegressor(**lgb_params).fit(X, y)
drift_ml = 0.5*float(m1f.predict(X[-1:])[0]) + 0.5*float(m2f.predict(X[-1:])[0])

# Historical mean drift
ret_full = df["ret_1d"].dropna()
mu_hist  = float(ret_full.mean())
print(f"drift_ML(hoy)   = {drift_ml*1e4:+.1f} bps/dia  ({drift_ml*252*100:+.1f}%/y)")
print(f"drift_historico = {mu_hist*1e4:+.1f} bps/dia  ({mu_hist*252*100:+.1f}%/y)")

# GJR-GARCH Student-t
am = arch_model(ret_full*100, mean="Zero", vol="GARCH", p=1, o=1, q=1, dist="t")
res = am.fit(disp="off")
fcast = res.forecast(horizon=H, reindex=False)
sigma_path = np.sqrt(fcast.variance.values[-1]/1e4)  # decimal daily
print(f"Sigma diaria: t+1={sigma_path[0]*100:.2f}%  t+{H}={sigma_path[-1]*100:.2f}%")
print(f"Sigma anual proyectada: t+1={sigma_path[0]*np.sqrt(252)*100:.1f}%  t+{H}={sigma_path[-1]*np.sqrt(252)*100:.1f}%")

# Standardized residuals (heavy-tail bootstrap)
std_resid = res.std_resid.dropna().values
# Center & scale to unit variance to be safe
std_resid = (std_resid - std_resid.mean()) / std_resid.std()
print(f"Innovaciones: n={len(std_resid)}  kurt={pd.Series(std_resid).kurt():.2f}  skew={pd.Series(std_resid).skew():.2f}")

# --------------------------------------------------------------
# Monte Carlo
# --------------------------------------------------------------
N = 200_000
rng = default_rng(7)

def simulate(drift_today, mu_long, alpha=0.85, seed=None):
    r = default_rng(seed if seed is not None else rng.integers(1<<31))
    drift_path = np.zeros(H)
    drift_path[0] = drift_today
    for t in range(1, H):
        drift_path[t] = alpha*drift_path[t-1] + (1-alpha)*mu_long
    shocks = r.choice(std_resid, size=(N, H), replace=True)
    log_r  = drift_path[None,:] + sigma_path[None,:]*shocks
    log_p  = np.log(last_price) + np.cumsum(log_r, axis=1)
    prices = np.concatenate([np.full((N,1), last_price), np.exp(log_p)], axis=1)
    return prices

def barrier_probs(prices, B, seed):
    r = default_rng(seed)
    hit_close = (prices.max(axis=1) >= B)
    s_t, s_tp1 = prices[:,:-1], prices[:,1:]
    sig = sigma_path[None,:]
    a = np.log(B/s_t); b = np.log(B/s_tp1)
    with np.errstate(invalid="ignore", divide="ignore"):
        no_hit = 1.0 - np.exp(-2*a*b/(sig**2))
    no_hit = np.where((a<=0)|(b<=0), 0.0, no_hit)
    log_no_hit = np.log(np.clip(no_hit, 1e-12, 1.0)).sum(axis=1)
    p_no_hit = np.exp(log_no_hit)
    u = r.random(len(prices))
    hit_bridge = u > p_no_hit
    return hit_close, hit_close|hit_bridge

scenarios = {
    "A_zero_drift":        dict(drift_today=0.0,                              mu_long=0.0,   alpha=0.85),
    "B_historic_drift":    dict(drift_today=mu_hist,                          mu_long=mu_hist, alpha=0.85),
    "C_ml_shrunk_20pct":   dict(drift_today=mu_hist + 0.2*(drift_ml-mu_hist), mu_long=mu_hist, alpha=0.85),
    "D_ml_full":           dict(drift_today=drift_ml,                         mu_long=mu_hist, alpha=0.85),
}

results = {}
final_dist = {}
for name, sc in scenarios.items():
    prices = simulate(sc["drift_today"], sc["mu_long"], sc["alpha"], seed=hash(name)&0xFFFFFFFF)
    hit_close_90,  hit_90  = barrier_probs(prices, 90.0,  seed=(hash(name+"90")&0xFFFFFFFF))
    hit_close_100, hit_100 = barrier_probs(prices, 100.0, seed=(hash(name+"100")&0xFFFFFFFF))
    qs = np.quantile(prices[:,-1], [0.05,0.25,0.5,0.75,0.95])
    results[name] = dict(
        drift_today_daily=sc["drift_today"],
        P_touch_90=float(hit_90.mean()),
        P_touch_100=float(hit_100.mean()),
        P_close_ge_90=float(hit_close_90.mean()),   # any-day close above
        P_close_ge_100=float(hit_close_100.mean()),
        final_q05=float(qs[0]), final_q25=float(qs[1]), final_q50=float(qs[2]),
        final_q75=float(qs[3]), final_q95=float(qs[4]),
        prob_final_above_90=float((prices[:,-1]>=90).mean()),
        prob_final_above_100=float((prices[:,-1]>=100).mean()),
    )
    final_dist[name] = prices[:,-1]

# ---------------- Print summary ----------------
print("\n" + "="*78)
print(f"As of {last_date.date()}  spot=${last_price:.3f}  ->  target {TARGET_DATE.date()}  ({H} dias habiles)")
print("="*78)
hdr = f"{'Scenario':24s} {'driftBP':>9s} {'P(toca90)':>11s} {'P(toca100)':>11s} {'q50':>7s} {'q95':>7s}"
print(hdr); print("-"*len(hdr))
for n, r in results.items():
    print(f"{n:24s} {r['drift_today_daily']*1e4:+8.1f}  "
          f"{r['P_touch_90']*100:9.2f}%  {r['P_touch_100']*100:9.2f}%  "
          f"{r['final_q50']:7.2f} {r['final_q95']:7.2f}")

# Save
with open(os.path.join(OUT, "scenarios.json"), "w") as f:
    json.dump({
        "as_of": str(last_date.date()),
        "spot": last_price,
        "target_date": str(TARGET_DATE.date()),
        "horizon_bdays": int(H),
        "n_paths_per_scenario": N,
        "sigma_t1_daily": float(sigma_path[0]),
        "sigma_tH_daily": float(sigma_path[-1]),
        "drift_ml": drift_ml,
        "drift_historic": mu_hist,
        "r2_oos_ml": float(r2_oos),
        "scenarios": results,
    }, f, indent=2)

for k, v in final_dist.items():
    np.save(os.path.join(OUT, f"final_{k}.npy"), v)

print("\nGuardado en results/scenarios.json")
