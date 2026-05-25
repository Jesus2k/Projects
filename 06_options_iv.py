"""
Extrae volatilidad implicita y densidad neutral-riesgo (RND) de opciones SLV.
- Pull chain de SLV para vencimientos cerca de 2026-07-30
- ATM IV term structure
- Risk-neutral density via Breeden-Litzenberger:  q(K) = exp(rT) * d2C/dK2
- P(SLV >= K) implicita = integral RND
- Convertir thresholds de silver a SLV usando ratio actual
"""
import os, json, warnings
import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

warnings.filterwarnings("ignore")

OUT = "/home/user/Projects/results"
os.makedirs(OUT, exist_ok=True)

TARGET_DATE = pd.Timestamp("2026-07-30")
AS_OF = pd.Timestamp("2026-05-25")  # today

# Silver thresholds -> SLV
SI_SPOT  = 75.893
SLV_SPOT = 68.360
RATIO = SLV_SPOT / SI_SPOT  # SLV per $/oz silver
K_SI = {90: 90, 100: 100}
K_SLV = {k: v*RATIO for k, v in K_SI.items()}
print(f"Conversion SLV/SI = {RATIO:.4f}")
print(f"Strikes:  SI $90 -> SLV ${K_SLV[90]:.2f}    SI $100 -> SLV ${K_SLV[100]:.2f}")

# Risk-free rate (rough): 10Y yield in decimal
RF = 0.045  # ~4.5%
DIV_YIELD = 0.0  # SLV no paga dividendo

# Black-Scholes price
def bs_call(S, K, T, r, q, sigma):
    if T <= 0 or sigma <= 0:
        return max(0.0, S*np.exp(-q*T) - K*np.exp(-r*T))
    d1 = (np.log(S/K) + (r-q+0.5*sigma**2)*T)/(sigma*np.sqrt(T))
    d2 = d1 - sigma*np.sqrt(T)
    return S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)

def iv_call(price, S, K, T, r, q):
    if price < max(0.0, S*np.exp(-q*T) - K*np.exp(-r*T)) - 1e-6:
        return np.nan
    try:
        return brentq(lambda s: bs_call(S,K,T,r,q,s) - price, 1e-4, 5.0, xtol=1e-6)
    except Exception:
        return np.nan

# Load chain for key expirations
t = yf.Ticker("SLV")
spot = t.history(period="2d")["Close"].iloc[-1]
print(f"SLV spot (yf): ${spot:.3f}")

# Two expirations bracketing target
exp_before = "2026-07-17"
exp_after  = "2026-08-21"

def parse_chain(expiry):
    T = (pd.Timestamp(expiry) - AS_OF).days / 365.0
    ch = t.option_chain(expiry)
    calls = ch.calls.copy()
    puts  = ch.puts.copy()
    calls = calls[(calls["bid"]>0) & (calls["ask"]>0)]
    calls["mid"] = (calls["bid"] + calls["ask"]) / 2
    calls["spread"] = (calls["ask"] - calls["bid"]) / calls["mid"].clip(lower=0.01)
    calls = calls[calls["spread"] < 0.5]   # filter wide
    calls["iv_calc"] = calls.apply(
        lambda r: iv_call(r["mid"], spot, r["strike"], T, RF, DIV_YIELD), axis=1)
    calls = calls.dropna(subset=["iv_calc"]).sort_values("strike")
    return T, calls

T1, c1 = parse_chain(exp_before)
T2, c2 = parse_chain(exp_after)
print(f"\n{exp_before}: T={T1*365:.0f}d  {len(c1)} calls validas")
print(f"{exp_after}: T={T2*365:.0f}d  {len(c2)} calls validas")

def atm_iv(calls, S):
    # nearest 5 strikes to ATM, then median IV
    calls = calls.iloc[(calls["strike"] - S).abs().argsort()[:7]]
    return float(calls["iv_calc"].median())

iv_atm_1 = atm_iv(c1, spot)
iv_atm_2 = atm_iv(c2, spot)
print(f"\nIV ATM {exp_before}: {iv_atm_1*100:.2f}%")
print(f"IV ATM {exp_after}:  {iv_atm_2*100:.2f}%")

# Linear interpolate in variance to target date
T_target = (TARGET_DATE - AS_OF).days / 365.0
var1 = iv_atm_1**2 * T1
var2 = iv_atm_2**2 * T2
w = (T_target - T1) / (T2 - T1)
var_target = var1 + w*(var2-var1)
iv_target = np.sqrt(var_target / T_target)
print(f"\nIV interpolada al {TARGET_DATE.date()} (T={T_target*365:.0f}d): {iv_target*100:.2f}%")

# Risk-neutral density via Breeden-Litzenberger on the August chain (longer T, more strikes)
def rnd_from_calls(calls, S, T, r):
    K = calls["strike"].values
    C = calls["mid"].values
    # Interpolate calls on dense K grid
    cs = CubicSpline(K, C, extrapolate=False)
    Kd = np.linspace(K.min()+0.5, K.max()-0.5, 800)
    Cd = cs(Kd)
    # 2nd derivative -> density
    d2C = np.gradient(np.gradient(Cd, Kd), Kd)
    q = np.exp(r*T) * d2C
    q = np.clip(q, 0, None)
    # normalize
    area = np.trapezoid(q, Kd)
    if area > 0:
        q = q / area
    return Kd, q

# Use August chain (more strikes, more reliable)
Kd, q = rnd_from_calls(c2, spot, T2, RF)
# Implied prob close >= K at expiry (under risk-neutral measure)
def p_close_ge(K_target, Kd, q):
    mask = Kd >= K_target
    return float(np.trapezoid(q[mask], Kd[mask])) if mask.any() else 0.0

P_close_SLV_807  = p_close_ge(K_SLV[90],  Kd, q)
P_close_SLV_897  = p_close_ge(K_SLV[100], Kd, q)

# Approximate touch probability ~ 2 * close probability for OTM barrier (BM approx)
P_touch_SLV_807  = min(2*P_close_SLV_807, 1.0)
P_touch_SLV_897  = min(2*P_close_SLV_897, 1.0)

print(f"\n--- RND-implied probs (en Aug-21 expiry, ~22d AFTER target) ---")
print(f"P(SLV cierra >= ${K_SLV[90]:.2f})   = {P_close_SLV_807*100:.2f}%  -> touch ~ {P_touch_SLV_807*100:.1f}%")
print(f"P(SLV cierra >= ${K_SLV[100]:.2f})  = {P_close_SLV_897*100:.2f}%  -> touch ~ {P_touch_SLV_897*100:.1f}%")

# Also report skew (compare IV at 90% vs 110% moneyness)
def iv_at_moneyness(calls, S, m):
    target_K = S*m
    idx = (calls["strike"] - target_K).abs().idxmin()
    return float(calls.loc[idx, "iv_calc"])

skew = {
    "iv_90pct":  iv_at_moneyness(c2, spot, 0.90),
    "iv_100pct": iv_at_moneyness(c2, spot, 1.00),
    "iv_110pct": iv_at_moneyness(c2, spot, 1.10),
    "iv_120pct": iv_at_moneyness(c2, spot, 1.20),
}
print(f"\nSkew (Aug 21, T={T2*365:.0f}d):")
for k,v in skew.items():
    print(f"  {k}: {v*100:.2f}%")

out = dict(
    slv_spot=float(spot),
    si_spot=SI_SPOT,
    ratio_slv_si=RATIO,
    target_date=str(TARGET_DATE.date()),
    iv_atm_jul17=iv_atm_1,
    iv_atm_aug21=iv_atm_2,
    iv_atm_interp_to_target=float(iv_target),
    rnd_P_close_SLV_807=P_close_SLV_807,
    rnd_P_close_SLV_897=P_close_SLV_897,
    rnd_P_touch_approx_SLV_807=float(P_touch_SLV_807),
    rnd_P_touch_approx_SLV_897=float(P_touch_SLV_897),
    skew_iv=skew,
)
with open(os.path.join(OUT, "options_iv.json"), "w") as f:
    json.dump(out, f, indent=2)
print(f"\nGuardado: results/options_iv.json")
np.save(os.path.join(OUT, "rnd_strikes.npy"), Kd)
np.save(os.path.join(OUT, "rnd_density.npy"), q)
