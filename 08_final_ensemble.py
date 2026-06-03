"""
Ensemble final:
- Vol path: blend ponderado de (IV mercado, HAR-RV, GARCH)
  con pesos 50/30/20 (IV es forward-looking, le doy mayor peso)
- Innovations: bootstrap de residuos diff (sin jumps) + jumps explicitos Merton
- Drift: 0 (neutral) y comparar con drift historico
- 500k trayectorias
- Brownian Bridge para barrier hits intra-dia
- Reporta probabilidad ensemble y bandas por sub-modelo
"""
import os, json, warnings
import numpy as np
import pandas as pd
from numpy.random import default_rng

warnings.filterwarnings("ignore")
DATA = "/home/user/Projects/data"
OUT  = "/home/user/Projects/results"

# ----- Load inputs -----
with open(os.path.join(OUT, "scenarios.json")) as f: garch_scn = json.load(f)
with open(os.path.join(OUT, "options_iv.json")) as f: opt = json.load(f)
with open(os.path.join(OUT, "improved_models.json")) as f: imp = json.load(f)

har_sigma_path = np.load(os.path.join(OUT, "har_sigma_path.npy"))
z_emp_diff = np.load(os.path.join(OUT, "empirical_z.npy"))  # diff-only innovations

spot   = garch_scn["spot"]
H      = garch_scn["horizon_bdays"]
sig_g  = garch_scn["sigma_t1_daily"]  # GARCH t+1
sig_g_H= garch_scn["sigma_tH_daily"]

# Vol paths in DAILY decimal sigma
# GARCH: roughly linear interp (we don't have full path saved; use t1 and tH)
garch_path = np.linspace(sig_g, sig_g_H, H)
# IV path: flat at interpolated IV (48% ann -> daily)
iv_daily = opt["iv_atm_interp_to_target"] / np.sqrt(252)
iv_path  = np.full(H, iv_daily)
# HAR-RV path
har_path = har_sigma_path[:H]

print(f"Vol paths (daily, avg over horizon):")
print(f"  GARCH: {garch_path.mean()*100:.2f}%  -> ann {garch_path.mean()*np.sqrt(252)*100:.1f}%")
print(f"  IV:    {iv_path.mean()*100:.2f}%   -> ann {iv_path.mean()*np.sqrt(252)*100:.1f}%")
print(f"  HAR:   {har_path.mean()*100:.2f}%   -> ann {har_path.mean()*np.sqrt(252)*100:.1f}%")

# Ensemble weights
W_IV, W_HAR, W_GARCH = 0.50, 0.30, 0.20
ens_path = W_IV*iv_path + W_HAR*har_path + W_GARCH*garch_path
print(f"  ENSEMBLE: {ens_path.mean()*100:.2f}%   -> ann {ens_path.mean()*np.sqrt(252)*100:.1f}%  (50% IV, 30% HAR, 20% GARCH)")

# Jump-diffusion params (Merton)
lam   = imp["jump_lambda"]      # jump prob/dia
muJ   = imp["jump_mean"]
sigJ  = imp["jump_sigma"]
sig_diff = imp["diff_sigma_daily"]
mu_diff  = imp["diff_mu_daily"]
print(f"\nMerton jump params: lambda={lam:.4f}/dia ({lam*252:.1f}/y)  muJ={muJ*100:.2f}%  sigJ={sigJ*100:.2f}%")

# ----- Monte Carlo -----
N = 500_000

def simulate(vol_path, drift_daily, with_jumps=True, seed=42):
    rng = default_rng(seed)
    # Diffusion shocks: bootstrap empirical z (already centered, unit var) scaled by vol_path
    z = rng.choice(z_emp_diff, size=(N, H), replace=True)
    rets = drift_daily + vol_path[None,:] * z
    if with_jumps:
        # Compensate drift so E[jump component] doesn't add bias (Merton correction)
        k = np.exp(muJ + 0.5*sigJ**2) - 1  # E[Y]-1 where Y=exp(J)
        # Number of jumps per day per path ~ Poisson(lambda)
        N_jumps = rng.poisson(lam, size=(N, H))
        # For low lambda, max jumps per day is mostly 0 or 1. Cap at 3 for speed.
        # Aggregate jump return per cell = sum of N_jumps normal draws
        # Vectorized: total jump = N_jumps*muJ + sqrt(N_jumps)*sigJ*Z
        Zj = rng.standard_normal(size=(N, H))
        jump_rets = N_jumps*muJ + np.sqrt(N_jumps)*sigJ*Zj - lam*k  # Merton correction
        rets = rets + jump_rets
    log_p = np.log(spot) + np.cumsum(rets, axis=1)
    prices = np.concatenate([np.full((N,1), spot), np.exp(log_p)], axis=1)
    return prices

def barrier_probs(prices, vol_path, B, seed=11):
    rng = default_rng(seed)
    hit_close = (prices.max(axis=1) >= B)
    s_t, s_tp1 = prices[:,:-1], prices[:,1:]
    sig = vol_path[None,:]
    a = np.log(B/s_t); b = np.log(B/s_tp1)
    with np.errstate(invalid="ignore", divide="ignore"):
        no_hit = 1.0 - np.exp(-2*a*b/(sig**2))
    no_hit = np.where((a<=0)|(b<=0), 0.0, no_hit)
    log_no_hit = np.log(np.clip(no_hit, 1e-12, 1.0)).sum(axis=1)
    p_no_hit = np.exp(log_no_hit)
    u = rng.random(len(prices))
    return float((hit_close | (u > p_no_hit)).mean())

# Cases:
# 1) GARCH-only, no jumps, drift=0 (replica original)
# 2) GARCH-only + jumps, drift=0
# 3) HAR-only + jumps, drift=0
# 4) IV-only + jumps, drift=0
# 5) ENSEMBLE vol + jumps, drift=0     <- principal
# 6) ENSEMBLE vol + jumps + drift_historico

mu_hist = garch_scn["scenarios"]["B_historic_drift"]["drift_today_daily"]

cases = [
    ("1_GARCH_only_no_jumps",  garch_path, 0.0,    False),
    ("2_GARCH_with_jumps",     garch_path, 0.0,    True ),
    ("3_HAR_with_jumps",       har_path,   0.0,    True ),
    ("4_IV_with_jumps",        iv_path,    0.0,    True ),
    ("5_ENSEMBLE_with_jumps",  ens_path,   0.0,    True ),
    ("6_ENSEMBLE_jumps_drift_hist", ens_path, mu_hist, True),
]

results = {}
for name, vol, mu, with_j in cases:
    prices = simulate(vol, mu, with_jumps=with_j, seed=hash(name)&0xFFFFFFFF)
    p90  = barrier_probs(prices, vol, 90.0,  seed=(hash(name+"90")&0xFFFFFFFF))
    p100 = barrier_probs(prices, vol, 100.0, seed=(hash(name+"100")&0xFFFFFFFF))
    qs = np.quantile(prices[:,-1], [0.05, 0.25, 0.5, 0.75, 0.95])
    results[name] = dict(
        vol_avg_ann=float(vol.mean()*np.sqrt(252)),
        drift_daily=mu,
        with_jumps=with_j,
        P_touch_90=p90,
        P_touch_100=p100,
        q05=float(qs[0]), q50=float(qs[2]), q95=float(qs[4]),
    )

print("\n" + "="*92)
print(f"As of {garch_scn['as_of']}  spot=${spot:.3f}  ->  target 2026-07-30  ({H} dias)")
print("="*92)
hdr = f"{'caso':32s} {'vol_ann':>8s} {'jumps':>5s} {'P(90)':>8s} {'P(100)':>8s} {'q05':>7s} {'q50':>7s} {'q95':>7s}"
print(hdr); print("-"*len(hdr))
for k, r in results.items():
    print(f"{k:32s} {r['vol_avg_ann']*100:6.1f}%  {('Y' if r['with_jumps'] else 'N'):>4s}  "
          f"{r['P_touch_90']*100:6.2f}%  {r['P_touch_100']*100:6.2f}%  "
          f"{r['q05']:7.2f} {r['q50']:7.2f} {r['q95']:7.2f}")

# Final ensemble: average of cases 4, 5 (IV + ensemble), drift 0
final_p90  = (results["4_IV_with_jumps"]["P_touch_90"]  + results["5_ENSEMBLE_with_jumps"]["P_touch_90"]) / 2
final_p100 = (results["4_IV_with_jumps"]["P_touch_100"] + results["5_ENSEMBLE_with_jumps"]["P_touch_100"]) / 2

# Also a "market consistent" version: IV-only + jumps, drift=0
market_p90  = results["4_IV_with_jumps"]["P_touch_90"]
market_p100 = results["4_IV_with_jumps"]["P_touch_100"]

# Cross check vs implied from RND
print("\n--- Cross-check vs RND-implied ---")
print(f"P(touch 90) ensemble: {final_p90*100:.2f}%   vs RND-approx-touch: {opt['rnd_P_touch_approx_SLV_807']*100:.1f}%")
print(f"P(touch 100) ensemble: {final_p100*100:.2f}%   vs RND-approx-touch: {opt['rnd_P_touch_approx_SLV_897']*100:.1f}%")

with open(os.path.join(OUT, "final_ensemble.json"), "w") as f:
    json.dump({
        "as_of": garch_scn["as_of"],
        "spot": spot,
        "target_date": "2026-07-30",
        "horizon_bdays": H,
        "vol_weights": {"IV":W_IV,"HAR":W_HAR,"GARCH":W_GARCH},
        "ensemble_vol_avg_ann": float(ens_path.mean()*np.sqrt(252)),
        "cases": results,
        "FINAL_P_touch_90":  final_p90,
        "FINAL_P_touch_100": final_p100,
        "market_consistent_P_touch_90": market_p90,
        "market_consistent_P_touch_100": market_p100,
        "rnd_implied_touch_90": opt["rnd_P_touch_approx_SLV_807"],
        "rnd_implied_touch_100": opt["rnd_P_touch_approx_SLV_897"],
    }, f, indent=2)
print("\nGuardado: results/final_ensemble.json")
