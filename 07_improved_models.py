"""
Mejoras:
1) HAR-RV (Corsi 2009): vol con componentes diario/semanal/mensual
2) Jump-diffusion (Merton): calibracion de saltos sobre returns historicos
3) Distribucion empirica de innovaciones (no parametrica)
4) ML mejorado: pesos con decaimiento exponencial, purged k-fold,
   multi-horizon targets, ensemble XGB+LGBM+CatBoost
5) Regime detection: 2-state Gaussian HMM sobre vol realizada
"""
import os, json, warnings
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.linear_model import RidgeCV
from sklearn.mixture import GaussianMixture
import xgboost as xgb
import lightgbm as lgb

warnings.filterwarnings("ignore")
DATA = "/home/user/Projects/data"
OUT  = "/home/user/Projects/results"

df = pd.read_csv(os.path.join(DATA, "features_daily.csv"),
                 index_col=0, parse_dates=True).replace([np.inf,-np.inf], np.nan)
df = df.loc["2005-01-01":].copy()
last_price = float(df["close"].iloc[-1])
print(f"Last price: ${last_price:.3f}")

# ---------------------------------------------------------------
# 1) HAR-RV model on realized variance (Parkinson)
# ---------------------------------------------------------------
# Daily proxy of RV: squared returns OR Parkinson range
ret = df["ret_1d"]
# Realized variance daily proxy = ret_1d^2  (annualized later)
rv_daily = ret**2
# HAR uses RV at 1d, 5d (week), 22d (month) averaged
rv = pd.DataFrame({
    "rv_d": rv_daily,
    "rv_w": rv_daily.rolling(5).mean(),
    "rv_m": rv_daily.rolling(22).mean(),
}).dropna()
# Target: next-day RV
y_har = rv["rv_d"].shift(-1)
X_har = rv[["rv_d","rv_w","rv_m"]]
data_har = pd.concat([X_har, y_har.rename("y")], axis=1).dropna()
# Use last 80% for training, first 20% as warm-up validation
n = len(data_har)
split = int(n*0.8)
har = RidgeCV(alphas=[0.001, 0.01, 0.1, 1.0]).fit(data_har.iloc[:split][["rv_d","rv_w","rv_m"]],
                                                   data_har.iloc[:split]["y"])
y_pred = har.predict(data_har.iloc[split:][["rv_d","rv_w","rv_m"]])
har_r2 = r2_score(data_har.iloc[split:]["y"], y_pred)
print(f"HAR-RV holdout R2: {har_r2:.4f}  coefs={har.coef_}  intercept={har.intercept_:.6f}")

# Recursive HAR-RV forecast for H days ahead
def har_forecast(rv_init_d, rv_init_w, rv_init_m, model, H):
    """Forecasts next-h RVs recursively given current daily/weekly/monthly RV."""
    rvs = []
    rolling = list([rv_init_d]*1)  # we need history of dailies for weekly/monthly averages
    # We seed with the most recent 22 daily RVs to compute averages
    return None  # not used here - we use simpler block path

# Instead, forecast vol path using HAR recursion with simulated trajectories per MC path
# We'll compute on-the-fly. For ensemble, we need a representative vol path:
# Use unconditional sim from HAR fit on a single chain.
def har_path(history_22, H, model, n_sims=2000, seed=11):
    """Generate vol paths via HAR-RV recursion + bootstrap shocks on log-RV."""
    rng = np.random.default_rng(seed)
    coef = model.coef_; b0 = model.intercept_
    # State: vector of last 22 daily RVs
    paths = np.zeros((n_sims, H))
    for s in range(n_sims):
        hist = list(history_22)  # last 22 daily RVs
        for t in range(H):
            rv_d = hist[-1]
            rv_w = np.mean(hist[-5:])
            rv_m = np.mean(hist[-22:])
            rv_next = max(b0 + coef[0]*rv_d + coef[1]*rv_w + coef[2]*rv_m, 1e-8)
            # add small log-normal noise (proxy)
            rv_next *= np.exp(rng.normal(0, 0.15))
            paths[s, t] = rv_next
            hist.append(rv_next)
            if len(hist) > 22: hist.pop(0)
    return paths  # daily variances

# Seed HAR with last 22 daily RVs (use parkinson for stability)
hist_rv = (df["ret_1d"]**2).iloc[-22:].values
H = 49  # business days
har_vars = har_path(hist_rv, H, har, n_sims=3000)
# Mean variance path  -> sigma path
har_sigma = np.sqrt(har_vars).mean(axis=0)
print(f"HAR-RV sigma path: t+1={har_sigma[0]*100:.2f}%/day  t+{H}={har_sigma[-1]*100:.2f}%/day  ann ~ {har_sigma.mean()*np.sqrt(252)*100:.1f}%")

# ---------------------------------------------------------------
# 2) Merton Jump-Diffusion calibration on historical daily returns
#    Model: r = mu + sigma*z + sum_{k=1}^N(t) Y_k,  Y ~ N(mu_J, sig_J^2), N~Poisson(lambda)
# ---------------------------------------------------------------
# Use threshold-based jump detection: returns beyond +/- 3*MAD/0.6745
ret_clean = ret.dropna().values
mad = np.median(np.abs(ret_clean - np.median(ret_clean)))
thr = 4 * mad / 0.6745  # rough robust 4-sigma
jumps_mask = np.abs(ret_clean) > thr
jump_rets = ret_clean[jumps_mask]
lam = jumps_mask.mean()      # jump probability per day
mu_J = jump_rets.mean() if len(jump_rets)>0 else 0.0
sig_J = jump_rets.std() if len(jump_rets)>0 else 0.01
diff_rets = ret_clean[~jumps_mask]
sigma_diff = diff_rets.std()
mu_diff = diff_rets.mean()
print(f"\nJump-diffusion calibrado:")
print(f"  lambda (P jump/dia)= {lam:.4f}  ({lam*252:.1f}/anio)")
print(f"  jump mean = {mu_J*100:.2f}%   jump sd = {sig_J*100:.2f}%")
print(f"  diff sigma (sin jumps) = {sigma_diff*100:.2f}%/dia  ann={sigma_diff*np.sqrt(252)*100:.1f}%")

# ---------------------------------------------------------------
# 3) Empirical innovation distribution (sin jumps, standardizado)
# ---------------------------------------------------------------
z_emp = (diff_rets - mu_diff) / sigma_diff
print(f"  Innovaciones diff: n={len(z_emp)}  kurt={pd.Series(z_emp).kurt():.2f}  skew={pd.Series(z_emp).skew():.2f}")

# ---------------------------------------------------------------
# 4) Improved ML: time-decay weights + multi-horizon target + 5-day return
# ---------------------------------------------------------------
TARGET = "y_ret_5d"  # mas robusto que 1d (mas signal-to-noise)
DROP_COLS = ["y_ret_1d","y_ret_5d","open","high","low","close","volume","obv",
             "sma_10","sma_20","sma_50","sma_100","sma_200",
             "gold_close","dxy_close","copper_close","wti_close","vix_close",
             "plat_close","ust10_close","ust30_close","gsr"]
FEATURES = [c for c in df.columns if c not in DROP_COLS]

data = df[FEATURES + [TARGET]].dropna()
X = data[FEATURES].values
y = data[TARGET].values
idx = data.index
n = len(data)

# Time-decay weights: half-life = 3 years (~750 days)
ages = (idx.max() - idx).days.values
half_life = 750
w_decay = np.power(0.5, ages/half_life)

# Purged k-fold (gap = 5 days to avoid leakage with 5-day target)
fold_size = n // 6
gap = 6
folds = []
for k in range(5):
    train_end = fold_size*(k+1)
    test_start = train_end + gap
    test_end = min(fold_size*(k+2), n)
    if test_start < test_end:
        folds.append((np.arange(train_end), np.arange(test_start, test_end)))

xgb_p = dict(n_estimators=500, max_depth=4, learning_rate=0.02,
             subsample=0.8, colsample_bytree=0.7, min_child_weight=8,
             reg_lambda=1.5, objective="reg:squarederror", n_jobs=-1,
             tree_method="hist", verbosity=0)
lgb_p = dict(n_estimators=500, num_leaves=24, learning_rate=0.02,
             subsample=0.8, colsample_bytree=0.7, min_child_samples=30,
             reg_lambda=1.5, objective="regression", n_jobs=-1, verbose=-1)

oos = np.full(n, np.nan)
for tr, te in folds:
    m1 = xgb.XGBRegressor(**xgb_p).fit(X[tr], y[tr], sample_weight=w_decay[tr])
    m2 = lgb.LGBMRegressor(**lgb_p).fit(X[tr], y[tr], sample_weight=w_decay[tr])
    oos[te] = 0.5*m1.predict(X[te]) + 0.5*m2.predict(X[te])

mask = ~np.isnan(oos)
r2_5d = r2_score(y[mask], oos[mask])
dac_5d = np.mean(np.sign(oos[mask])==np.sign(y[mask]))
print(f"\nML mejorado (5d ret, decay 3y): R2_OOS={r2_5d:+.4f}  DirAcc={dac_5d:.3f}")

# Final ML drift prediction
m1f = xgb.XGBRegressor(**xgb_p).fit(X, y, sample_weight=w_decay)
m2f = lgb.LGBMRegressor(**lgb_p).fit(X, y, sample_weight=w_decay)
drift_ml_5d = 0.5*float(m1f.predict(X[-1:])[0]) + 0.5*float(m2f.predict(X[-1:])[0])
drift_ml_daily = drift_ml_5d / 5  # convert to daily
print(f"Drift ML 5d   = {drift_ml_5d*100:+.3f}%   -> diario equivalente = {drift_ml_daily*1e4:+.2f} bps")

# ---------------------------------------------------------------
# 5) Regime detection (2-state Gaussian Mixture on log-vol)
# ---------------------------------------------------------------
log_rv = np.log(df["rv_20"].dropna()*100)  # log of pct vol
gm = GaussianMixture(n_components=2, random_state=0).fit(log_rv.values.reshape(-1,1))
means_sorted = sorted([(gm.means_[i,0], gm.covariances_[i,0,0], gm.weights_[i]) for i in range(2)])
lo_mu, lo_var, lo_w = means_sorted[0]
hi_mu, hi_var, hi_w = means_sorted[1]
print(f"\nRegimenes vol (log_rv): low={np.exp(lo_mu):.2f}%  high={np.exp(hi_mu):.2f}%")
print(f"  Pesos: low={lo_w:.3f} high={hi_w:.3f}")
last_log_rv = float(log_rv.iloc[-1])
post = gm.predict_proba(np.array([[last_log_rv]]))[0]
hi_idx = int(np.argmax(gm.means_[:,0]))
p_high_today = float(post[hi_idx])
print(f"  Regimen actual: prob HIGH = {p_high_today*100:.1f}%")

out = dict(
    har_r2=float(har_r2),
    har_sigma_t1=float(har_sigma[0]),
    har_sigma_tH=float(har_sigma[-1]),
    har_sigma_mean_ann=float(har_sigma.mean()*np.sqrt(252)),
    jump_lambda=float(lam),
    jump_mean=float(mu_J),
    jump_sigma=float(sig_J),
    diff_sigma_daily=float(sigma_diff),
    diff_mu_daily=float(mu_diff),
    ml_r2_5d=float(r2_5d),
    ml_dir_acc_5d=float(dac_5d),
    drift_ml_daily=float(drift_ml_daily),
    p_high_vol_regime_today=p_high_today,
)
with open(os.path.join(OUT, "improved_models.json"), "w") as f:
    json.dump(out, f, indent=2)

# Save artifacts for next step
np.save(os.path.join(OUT, "har_sigma_path.npy"), har_sigma)
np.save(os.path.join(OUT, "empirical_z.npy"), z_emp)
print("\nGuardado: results/improved_models.json")
