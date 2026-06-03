"""Visualizaciones del analisis."""
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

DATA = "/home/user/Projects/data"
OUT  = "/home/user/Projects/results"

# Load
with open(os.path.join(OUT, "scenarios.json")) as f:
    res = json.load(f)
df  = pd.read_csv(os.path.join(DATA, "features_daily.csv"), index_col=0, parse_dates=True)

paths_sample = None
# regenerate small sample paths for visualization using scenario B
final_B  = np.load(os.path.join(OUT, "final_B_historic_drift.npy"))
final_A  = np.load(os.path.join(OUT, "final_A_zero_drift.npy"))
final_C  = np.load(os.path.join(OUT, "final_C_ml_shrunk_20pct.npy"))
final_D  = np.load(os.path.join(OUT, "final_D_ml_full.npy"))

last_date = pd.Timestamp(res["as_of"])
target_date = pd.Timestamp(res["target_date"])
spot = res["spot"]

fig = plt.figure(figsize=(16, 11))
gs  = fig.add_gridspec(3, 2, hspace=0.4, wspace=0.25)

# (1) Precio historico de plata con regimenes
ax1 = fig.add_subplot(gs[0, :])
ax1.plot(df.index, df["close"], color="#0a6", lw=1.0)
ax1.set_title("Plata (SI=F) — histórico diario", fontsize=12, fontweight="bold")
ax1.set_ylabel("USD / oz")
ax1.axhline(90,  color="#d33", ls="--", lw=1.0, label="$90")
ax1.axhline(100, color="#a02", ls="--", lw=1.0, label="$100")
ax1.axvline(last_date, color="#444", ls=":", lw=1.0)
ax1.text(last_date, df["close"].max()*0.95, f" hoy ${spot:.1f}", fontsize=9)
ax1.legend(loc="upper left", fontsize=9)
ax1.grid(alpha=0.3)

# (2) Volatilidad realizada vs precio (zoom 2 anos)
ax2 = fig.add_subplot(gs[1, 0])
recent = df.loc["2024-01-01":]
ax2.plot(recent.index, recent["rv_20"]*100, color="#c33", label="Vol realizada 20d (anual)")
ax2.plot(recent.index, recent["park_vol_20"]*100, color="#33c", alpha=0.6, label="Parkinson 20d")
ax2.set_title("Volatilidad realizada (anualizada)", fontsize=11, fontweight="bold")
ax2.set_ylabel("%")
ax2.legend(loc="upper left", fontsize=9)
ax2.grid(alpha=0.3)
for label in ax2.get_xticklabels():
    label.set_rotation(30); label.set_ha("right")

# (3) Distribucion final precio @ Jul 30 2026 - scenarios
ax3 = fig.add_subplot(gs[1, 1])
bins = np.linspace(30, 200, 100)
ax3.hist(final_A, bins=bins, alpha=0.45, color="#888", label="A: drift=0", density=True)
ax3.hist(final_B, bins=bins, alpha=0.45, color="#0a6", label=f"B: drift hist. ({res['scenarios']['B_historic_drift']['drift_today_daily']*1e4:+.1f}bp)", density=True)
ax3.hist(final_C, bins=bins, alpha=0.35, color="#f80", label="C: ML shrunk 20%", density=True)
ax3.axvline(90,  color="#d33", ls="--", lw=1)
ax3.axvline(100, color="#a02", ls="--", lw=1)
ax3.axvline(spot, color="#222", lw=1.5, label=f"spot ${spot:.1f}")
ax3.set_title(f"Distribución precio @ {target_date.date()} (200k paths)", fontsize=11, fontweight="bold")
ax3.set_xlabel("USD / oz")
ax3.set_ylabel("densidad")
ax3.legend(loc="upper right", fontsize=8)
ax3.grid(alpha=0.3)

# (4) Probabilidades por escenario
ax4 = fig.add_subplot(gs[2, 0])
scs = ["A_zero_drift", "B_historic_drift", "C_ml_shrunk_20pct", "D_ml_full"]
labels = ["A: drift=0", "B: drift histórico", "C: ML shrunk 20%", "D: ML full (NO confiable)"]
p90  = [res["scenarios"][s]["P_touch_90"]*100  for s in scs]
p100 = [res["scenarios"][s]["P_touch_100"]*100 for s in scs]
x = np.arange(len(scs))
w = 0.35
b1 = ax4.bar(x-w/2, p90,  w, color="#d33", label="P(toca $90)")
b2 = ax4.bar(x+w/2, p100, w, color="#a02", label="P(toca $100)")
for bars in (b1, b2):
    for r in bars:
        ax4.text(r.get_x()+r.get_width()/2, r.get_height()+1, f"{r.get_height():.1f}%",
                 ha="center", fontsize=9)
ax4.set_xticks(x)
ax4.set_xticklabels(labels, rotation=12, fontsize=9)
ax4.set_ylabel("Probabilidad (%)")
ax4.set_title("Probabilidad de barrier hit por escenario de drift", fontsize=11, fontweight="bold")
ax4.legend(fontsize=9)
ax4.grid(alpha=0.3, axis="y")
ax4.set_ylim(0, 80)

# (5) Sample paths (zoom hacia adelante)
ax5 = fig.add_subplot(gs[2, 1])
# We didn't save full paths for scenario B; reconstruct small sample quickly
# Just synthesize a representative cone from quantiles
q05 = res["scenarios"]["B_historic_drift"]["final_q05"]
q50 = res["scenarios"]["B_historic_drift"]["final_q50"]
q95 = res["scenarios"]["B_historic_drift"]["final_q95"]
H   = res["horizon_bdays"]
future_dates = pd.bdate_range(last_date + pd.Timedelta(days=1), periods=H)
t = np.arange(H+1)
# Approximate cone for plot
sig_t1 = res["sigma_t1_daily"]
# percentile cones via normal approx for viz
upper = spot * np.exp(np.array([0]+[1.645*sig_t1*np.sqrt(i) for i in range(1, H+1)]))
lower = spot * np.exp(np.array([0]+[-1.645*sig_t1*np.sqrt(i) for i in range(1, H+1)]))
median = spot * np.exp(np.array([0]+[res['scenarios']['B_historic_drift']['drift_today_daily']*i for i in range(1, H+1)]))
all_dates = pd.DatetimeIndex([last_date]).append(future_dates)
ax5.fill_between(all_dates, lower, upper, alpha=0.25, color="#0a6", label="cono 90% (aprox)")
ax5.plot(all_dates, median, color="#063", lw=1.5, label="mediana")
# Historical tail
hist_tail = df.loc[df.index >= "2026-01-01"]
ax5.plot(hist_tail.index, hist_tail["close"], color="#222", lw=1.2)
ax5.axhline(90,  color="#d33", ls="--", lw=1)
ax5.axhline(100, color="#a02", ls="--", lw=1)
ax5.set_title(f"Cono de proyección hasta {target_date.date()}", fontsize=11, fontweight="bold")
ax5.set_ylabel("USD / oz")
ax5.set_ylim(40, 160)
ax5.legend(loc="upper left", fontsize=9)
ax5.grid(alpha=0.3)
ax5.xaxis.set_major_locator(mdates.MonthLocator())
ax5.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
for label in ax5.get_xticklabels():
    label.set_rotation(30); label.set_ha("right")

plt.suptitle(f"Análisis ML — Probabilidad de plata ≥ $90 / $100 antes del {target_date.date()}",
             fontsize=14, fontweight="bold", y=0.995)

out_path = os.path.join(OUT, "analysis.png")
plt.savefig(out_path, dpi=130, bbox_inches="tight")
print(f"Saved: {out_path}")
