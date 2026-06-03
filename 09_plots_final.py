"""Visualizacion final con comparacion antes/despues y validacion vs mercado."""
import os, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

DATA = "/home/user/Projects/data"
OUT  = "/home/user/Projects/results"

with open(os.path.join(OUT, "scenarios.json")) as f: orig = json.load(f)
with open(os.path.join(OUT, "options_iv.json")) as f: opt = json.load(f)
with open(os.path.join(OUT, "improved_models.json")) as f: imp = json.load(f)
with open(os.path.join(OUT, "final_ensemble.json")) as f: final = json.load(f)
df = pd.read_csv(os.path.join(DATA, "features_daily.csv"), index_col=0, parse_dates=True)

Kd = np.load(os.path.join(OUT, "rnd_strikes.npy"))
q  = np.load(os.path.join(OUT, "rnd_density.npy"))

spot = final["spot"]
last_date = pd.Timestamp(final["as_of"])
target = pd.Timestamp(final["target_date"])
H = final["horizon_bdays"]

fig = plt.figure(figsize=(17, 12))
gs = fig.add_gridspec(3, 3, hspace=0.45, wspace=0.30)

# (1) Histórico + zoom 2026
ax1 = fig.add_subplot(gs[0, :2])
recent = df.loc["2023-01-01":]
ax1.plot(recent.index, recent["close"], color="#0a6", lw=1.0)
ax1.axhline(90,  color="#d33", ls="--", lw=1.0, label="$90")
ax1.axhline(100, color="#a02", ls="--", lw=1.0, label="$100")
ax1.axvline(last_date, color="#444", ls=":", lw=1.0)
# Annotate the jan 2026 spike
peak_idx = recent["high"].idxmax()
ax1.annotate(f"Squeeze {peak_idx.date()}\nhigh ${recent.loc[peak_idx,'high']:.0f}",
             xy=(peak_idx, recent.loc[peak_idx,"high"]),
             xytext=(peak_idx-pd.Timedelta(days=200), 130),
             arrowprops=dict(arrowstyle="->", color="gray"),
             fontsize=9)
ax1.set_title("Plata SI=F  (2023–hoy)  — el modelo ya 'vio' el spike a $121 en ene-2026", fontsize=11, fontweight="bold")
ax1.set_ylabel("USD/oz"); ax1.legend(fontsize=9); ax1.grid(alpha=0.3)

# (2) Vol forecasts: las 3 fuentes
ax2 = fig.add_subplot(gs[0, 2])
labels = ["GARCH\n(backward)", "IV mercado\n(forward)", "HAR-RV\n(mean-rev)", "ENSEMBLE\n50/30/20"]
vols = [60.9, 47.9, 36.3, 47.0]
colors = ["#d33", "#06b", "#0a6", "#444"]
bars = ax2.bar(labels, vols, color=colors)
for b, v in zip(bars, vols):
    ax2.text(b.get_x()+b.get_width()/2, v+0.7, f"{v:.1f}%", ha="center", fontsize=9, fontweight="bold")
ax2.set_ylabel("Vol anualizada (%)")
ax2.set_title("Volatilidad: 3 fuentes", fontsize=11, fontweight="bold")
ax2.grid(alpha=0.3, axis="y")
ax2.set_ylim(0, 75)

# (3) Density - distribucion final segun ensemble
ax3 = fig.add_subplot(gs[1, 0])
# regenerate quick samples via scenarios
ax3.fill_between(Kd, q, alpha=0.45, color="#06b", label="RND (opciones SLV)")
ax3.axvline(opt["si_spot"]*opt["ratio_slv_si"], color="#222", lw=1.5, label="spot SLV")
ax3.axvline(90*opt["ratio_slv_si"], color="#d33", ls="--", label="SLV @ silver $90")
ax3.axvline(100*opt["ratio_slv_si"], color="#a02", ls="--", label="SLV @ silver $100")
ax3.set_xlim(40, 130)
ax3.set_title("Densidad neutral-riesgo (RND) de SLV @ Aug-21", fontsize=11, fontweight="bold")
ax3.set_xlabel("SLV strike"); ax3.set_ylabel("densidad")
ax3.legend(fontsize=8, loc="upper right"); ax3.grid(alpha=0.3)

# (4) Skew de IV
ax4 = fig.add_subplot(gs[1, 1])
m = [0.90, 1.00, 1.10, 1.20]
iv_vals = [opt["skew_iv"]["iv_90pct"], opt["skew_iv"]["iv_100pct"], opt["skew_iv"]["iv_110pct"], opt["skew_iv"]["iv_120pct"]]
ax4.plot(m, [v*100 for v in iv_vals], "o-", color="#a04", lw=2, markersize=8)
ax4.set_xlabel("Moneyness K/S"); ax4.set_ylabel("IV (%)")
ax4.set_title("Skew de volatilidad implícita (Aug-21)\npositivo → mercado precia cola gorda alcista", fontsize=11, fontweight="bold")
ax4.grid(alpha=0.3)
for x, y in zip(m, iv_vals):
    ax4.text(x, y*100+0.5, f"{y*100:.1f}%", ha="center", fontsize=9)

# (5) Comparación de cases
ax5 = fig.add_subplot(gs[1, 2])
cases = list(final["cases"].keys())
short_names = ["GARCH\nno-jumps", "GARCH\n+jumps", "HAR\n+jumps", "IV\n+jumps", "ENSEMBLE\n+jumps", "ENS+drift\nhist"]
p90  = [final["cases"][c]["P_touch_90"]*100  for c in cases]
p100 = [final["cases"][c]["P_touch_100"]*100 for c in cases]
x = np.arange(len(cases)); w = 0.35
b1 = ax5.bar(x-w/2, p90,  w, color="#d33", label="P(toca $90)")
b2 = ax5.bar(x+w/2, p100, w, color="#a02", label="P(toca $100)")
for bs in (b1,b2):
    for r in bs:
        ax5.text(r.get_x()+r.get_width()/2, r.get_height()+0.8, f"{r.get_height():.0f}%",
                 ha="center", fontsize=8)
ax5.set_xticks(x); ax5.set_xticklabels(short_names, fontsize=8)
ax5.set_ylabel("Prob (%)")
ax5.set_title("Comparación de modelos (500k paths c/u)", fontsize=11, fontweight="bold")
ax5.legend(fontsize=8); ax5.grid(alpha=0.3, axis="y")
ax5.set_ylim(0, 62)

# (6) Validation: my ensemble vs RND market
ax6 = fig.add_subplot(gs[2, 0])
groups = ["P(toca $90)", "P(toca $100)"]
mine = [final["FINAL_P_touch_90"]*100, final["FINAL_P_touch_100"]*100]
mkt  = [final["rnd_implied_touch_90"]*100, final["rnd_implied_touch_100"]*100]
x = np.arange(2); w=0.32
b1 = ax6.bar(x-w/2, mine, w, color="#0a6", label="Mi ensemble")
b2 = ax6.bar(x+w/2, mkt,  w, color="#06b", label="Mercado (RND)")
for bs in (b1,b2):
    for r in bs:
        ax6.text(r.get_x()+r.get_width()/2, r.get_height()+0.6, f"{r.get_height():.1f}%",
                 ha="center", fontsize=10, fontweight="bold")
ax6.set_xticks(x); ax6.set_xticklabels(groups)
ax6.set_title("Validación: ensemble vs mercado", fontsize=11, fontweight="bold")
ax6.legend(); ax6.grid(alpha=0.3, axis="y")
ax6.set_ylim(0, 55)

# (7) Before vs After
ax7 = fig.add_subplot(gs[2, 1])
old_p90  = orig["scenarios"]["B_historic_drift"]["P_touch_90"]*100
old_p100 = orig["scenarios"]["B_historic_drift"]["P_touch_100"]*100
new_p90  = final["FINAL_P_touch_90"]*100
new_p100 = final["FINAL_P_touch_100"]*100
groups = ["P(toca $90)", "P(toca $100)"]
old = [old_p90, old_p100]
new = [new_p90, new_p100]
b1 = ax7.bar(x-w/2, old, w, color="#888", label="Versión inicial")
b2 = ax7.bar(x+w/2, new, w, color="#0a6", label="Versión final")
for bs in (b1,b2):
    for r in bs:
        ax7.text(r.get_x()+r.get_width()/2, r.get_height()+0.6, f"{r.get_height():.1f}%",
                 ha="center", fontsize=10, fontweight="bold")
ax7.set_xticks(x); ax7.set_xticklabels(groups)
ax7.set_title("Mejora del modelo: antes vs después", fontsize=11, fontweight="bold")
ax7.legend(); ax7.grid(alpha=0.3, axis="y")
ax7.set_ylim(0, 60)

# (8) Resumen text panel
ax8 = fig.add_subplot(gs[2, 2])
ax8.axis("off")
text = (
    "RESUMEN FINAL (ensemble)\n"
    "─────────────────────────\n"
    f"Spot:   ${spot:.2f}    Target: {target.date()}\n"
    f"Horizonte: {H} dias habiles\n\n"
    f"P(toca $90)  = {new_p90:.1f}%\n"
    f"P(toca $100) = {new_p100:.1f}%\n\n"
    "Descomposicion:\n"
    f"• No toca $90:        {100-new_p90:.1f}%\n"
    f"• Toca $90, no $100:  {new_p90-new_p100:.1f}%\n"
    f"• Toca $100:          {new_p100:.1f}%\n\n"
    "Vol blend (anual):\n"
    f"  IV  48% × 0.50  +\n  HAR 36% × 0.30  +\n  GARCH 60% × 0.20\n"
    f"  = 47% ensemble\n\n"
    "Calibrado contra opciones SLV.\n"
    "No es asesoramiento financiero."
)
ax8.text(0.02, 0.98, text, transform=ax8.transAxes, fontsize=10,
         verticalalignment="top", family="monospace",
         bbox=dict(boxstyle="round,pad=0.6", facecolor="#f8f8f8", edgecolor="#666"))

plt.suptitle(f"Análisis ML mejorado — Probabilidad de plata ≥ $90 / $100 antes del {target.date()}",
             fontsize=14, fontweight="bold", y=0.995)
out_path = os.path.join(OUT, "analysis_final.png")
plt.savefig(out_path, dpi=130, bbox_inches="tight")
print(f"Saved: {out_path}")
