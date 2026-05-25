"""
Distribucion del MAXIMO alcanzado por la plata durante julio y/o agosto 2026.
Usa el modelo ensemble final.
"""
import os, json
import numpy as np
import pandas as pd
from numpy.random import default_rng
from scipy.stats import gaussian_kde
import matplotlib.pyplot as plt

DATA = "/home/user/Projects/data"
OUT  = "/home/user/Projects/results"

with open(os.path.join(OUT, "scenarios.json")) as f: gscn = json.load(f)
with open(os.path.join(OUT, "options_iv.json")) as f: opt = json.load(f)
with open(os.path.join(OUT, "improved_models.json")) as f: imp = json.load(f)

z_emp = np.load(os.path.join(OUT, "empirical_z.npy"))
har_sigma_path_full = np.load(os.path.join(OUT, "har_sigma_path.npy"))

spot = gscn["spot"]
as_of = pd.Timestamp(gscn["as_of"])  # 2026-05-22

# Extend horizon to 2026-08-31
end_date = pd.Timestamp("2026-08-31")
bdays = pd.bdate_range(as_of + pd.Timedelta(days=1), end_date)
H = len(bdays)
print(f"As of {as_of.date()}  spot=${spot:.2f}   horizon to {end_date.date()}  ({H} bdays)")

# Build vol paths (extend HAR by repeating last)
sig_g  = gscn["sigma_t1_daily"]
sig_g_H = gscn["sigma_tH_daily"]
garch_path = np.linspace(sig_g, sig_g_H, H)
iv_daily = opt["iv_atm_interp_to_target"] / np.sqrt(252)
iv_path  = np.full(H, iv_daily)
# Extend HAR by repeating last value
if len(har_sigma_path_full) < H:
    har_path = np.concatenate([har_sigma_path_full, np.full(H-len(har_sigma_path_full), har_sigma_path_full[-1])])
else:
    har_path = har_sigma_path_full[:H]

W_IV, W_HAR, W_GARCH = 0.50, 0.30, 0.20
ens_path = W_IV*iv_path + W_HAR*har_path + W_GARCH*garch_path
print(f"Ensemble vol (avg ann): {ens_path.mean()*np.sqrt(252)*100:.1f}%")

# Merton params
lam = imp["jump_lambda"]; muJ = imp["jump_mean"]; sigJ = imp["jump_sigma"]

N = 500_000
rng = default_rng(123)
z = rng.choice(z_emp, size=(N, H), replace=True)
rets = ens_path[None,:] * z  # drift=0

# Jumps
k = np.exp(muJ + 0.5*sigJ**2) - 1
Njumps = rng.poisson(lam, size=(N, H))
Zj = rng.standard_normal(size=(N, H))
jump_rets = Njumps*muJ + np.sqrt(Njumps)*sigJ*Zj - lam*k
rets = rets + jump_rets

log_p = np.log(spot) + np.cumsum(rets, axis=1)
prices = np.concatenate([np.full((N,1), spot), np.exp(log_p)], axis=1)  # shape (N, H+1)

# Map bdays to columns
# Column 0 = as_of, column i = bdays[i-1]
all_dates = pd.DatetimeIndex([as_of]).append(bdays)
# Masks
mask_jul = (all_dates.month == 7) & (all_dates.year == 2026)
mask_aug = (all_dates.month == 8) & (all_dates.year == 2026)
mask_jul_aug = mask_jul | mask_aug
mask_thru_jul30 = (all_dates <= pd.Timestamp("2026-07-30"))
mask_thru_jul = (all_dates <= pd.Timestamp("2026-07-31"))
mask_thru_aug = (all_dates <= pd.Timestamp("2026-08-31"))

def stats(arr, label):
    qs = np.quantile(arr, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
    mean = arr.mean()
    # KDE for mode
    kde = gaussian_kde(arr, bw_method=0.3)
    grid = np.linspace(arr.min(), np.quantile(arr,0.99), 1000)
    pdf = kde(grid)
    mode = grid[pdf.argmax()]
    print(f"\n=== MAXIMO durante {label} ===")
    print(f"  Moda (mas probable): ${mode:.2f}")
    print(f"  Mediana:              ${qs[3]:.2f}")
    print(f"  Media:                ${mean:.2f}")
    print(f"  Cuantiles: q05=${qs[0]:.2f}  q25=${qs[2]:.2f}  q75=${qs[4]:.2f}  q90=${qs[5]:.2f}  q95=${qs[6]:.2f}")
    return dict(mode=float(mode), median=float(qs[3]), mean=float(mean),
                q05=float(qs[0]), q10=float(qs[1]), q25=float(qs[2]),
                q75=float(qs[4]), q90=float(qs[5]), q95=float(qs[6]),
                grid=grid, pdf=pdf)

# Compute path maxima for each window
max_jul = prices[:, mask_jul].max(axis=1) if mask_jul.any() else None
max_aug = prices[:, mask_aug].max(axis=1) if mask_aug.any() else None
max_jul_aug = prices[:, mask_jul_aug].max(axis=1)
max_thru_aug = prices[:, mask_thru_aug].max(axis=1)
max_thru_jul = prices[:, mask_thru_jul].max(axis=1)

s_jul = stats(max_jul, "JULIO 2026 (1-31 jul)")
s_aug = stats(max_aug, "AGOSTO 2026 (1-31 ago)")
s_combo = stats(max_jul_aug, "JULIO+AGOSTO combinado")
s_thru_jul = stats(max_thru_jul, "DESDE HOY HASTA 31-JUL (acumulado)")
s_thru_aug = stats(max_thru_aug, "DESDE HOY HASTA 31-AGO (acumulado)")

# Bucket analysis: rangos de $5
def bucket_probs(arr, label, edges=None):
    edges = edges or [60, 70, 75, 80, 85, 90, 95, 100, 110, 120, 200]
    print(f"\nProbabilidad del MAX en {label} cayendo en cada rango:")
    for i in range(len(edges)-1):
        lo, hi = edges[i], edges[i+1]
        p = float(((arr>=lo) & (arr<hi)).mean())
        bar = "█" * int(p*60)
        print(f"  ${lo:>3.0f}-${hi:>3.0f}: {p*100:5.1f}%  {bar}")

bucket_probs(max_jul, "JULIO")
bucket_probs(max_aug, "AGOSTO")
bucket_probs(max_jul_aug, "JULIO+AGOSTO")

# ---- Save plot ----
fig, axes = plt.subplots(2, 2, figsize=(15, 10))

def plot_dist(ax, arr, label, color):
    bins = np.linspace(spot*0.9, np.quantile(arr,0.99)*1.05, 80)
    ax.hist(arr, bins=bins, density=True, alpha=0.55, color=color)
    # KDE overlay
    kde = gaussian_kde(arr, bw_method=0.3)
    grid = np.linspace(arr.min(), np.quantile(arr,0.99), 400)
    ax.plot(grid, kde(grid), color="black", lw=1.5)
    # Markers
    qs = np.quantile(arr, [0.5, 0.75, 0.90])
    mode = grid[kde(grid).argmax()]
    ax.axvline(mode, color="#d33", ls="--", lw=1.5, label=f"moda ${mode:.1f}")
    ax.axvline(qs[0], color="#0a6", ls="--", lw=1.5, label=f"mediana ${qs[0]:.1f}")
    ax.axvline(qs[1], color="#06b", ls=":",  lw=1.2, label=f"q75 ${qs[1]:.1f}")
    ax.axvline(qs[2], color="#a04", ls=":",  lw=1.2, label=f"q90 ${qs[2]:.1f}")
    ax.axvline(spot, color="#444", lw=1.0)
    ax.set_title(label, fontsize=11, fontweight="bold")
    ax.set_xlabel("USD/oz"); ax.set_ylabel("densidad")
    ax.legend(fontsize=9); ax.grid(alpha=0.3)

plot_dist(axes[0,0], max_jul,      "MAX durante JULIO 2026",           "#0a6")
plot_dist(axes[0,1], max_aug,      "MAX durante AGOSTO 2026",          "#a04")
plot_dist(axes[1,0], max_jul_aug,  "MAX durante JULIO + AGOSTO",       "#06b")
plot_dist(axes[1,1], max_thru_aug, "MAX desde HOY hasta 31-AGO\n(acumulado)", "#883")

plt.suptitle(f"Distribución del MÁXIMO precio plata SI=F  (500k paths · ensemble vol 47% ann · jumps)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
out_path = os.path.join(OUT, "max_distribution.png")
plt.savefig(out_path, dpi=130, bbox_inches="tight")
print(f"\nGuardado: {out_path}")

# Save numerical
def clean(d):
    return {k: v for k,v in d.items() if k not in ("grid","pdf")}

with open(os.path.join(OUT, "max_distribution.json"), "w") as f:
    json.dump({
        "as_of": str(as_of.date()),
        "spot": spot,
        "horizon_end": str(end_date.date()),
        "n_paths": N,
        "max_july":      clean(s_jul),
        "max_august":    clean(s_aug),
        "max_jul_aug":   clean(s_combo),
        "max_thru_jul31": clean(s_thru_jul),
        "max_thru_aug31": clean(s_thru_aug),
    }, f, indent=2)
print("Guardado: results/max_distribution.json")
