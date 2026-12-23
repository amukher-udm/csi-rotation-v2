"""Figure RS: CSI shape correlation and prediction score at 5.19 and 2.44 GHz."""
import json, os, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
d = pd.read_csv(os.path.join(R, "results", "RS_rotation_sim.csv")); J = json.load(open(os.path.join(R, "results", "RS_correlation_curves.json")))
real = json.load(open(os.path.join(R, "results", "RS_real_reference.json")))["shape_correlation"]
S = [("panel_centred", "Panel, centred", "#2a6fd6", "o", "-"), ("panel_5cm_off", "Panel, 5 cm off centre", "#1a9a7a", "s", "-"),
     ("panel_10cm_off", "Panel, 10 cm off centre", "#c7801a", "^", "-"), ("stick_wiper", "Stick, wiper swing", "#b23a48", "D", "--")]
st = [10, 15, 20, 30, 40, 60]; fig, ax = plt.subplots(2, 2, figsize=(10, 7), sharey=True)
for r, (b, name) in enumerate(((2, "5.19 GHz"), (1, "2.44 GHz"))):
    for k, lab, col, mk, ls in S:
        c = np.array([v for n, v in J["curves"].items() if n.endswith(f"_{b}_{k}")]); assert len(c) == 6
        ax[r, 0].plot(J["angle_deg"], c.mean(0), color=col, ls=ls, label=lab); ax[r, 0].fill_between(J["angle_deg"], c.min(0), c.max(0), color=col, alpha=.12, lw=0)
        g = d[(d.antenna == k) & (d.band_ghz.round(0) == (5 if b == 2 else 2))][[f"shape_best_{s}" for s in st]].to_numpy()
        ax[r, 1].plot(st, g.mean(0), color=col, ls=ls, marker=mk); ax[r, 1].fill_between(st, g.min(0), g.max(0), color=col, alpha=.12, lw=0)
    ax[r, 1].axhline(.8, color="#8a8a85", lw=.8, ls=":"); ax[r, 1].text(9.5, .785, "works well above this line", ha="left", va="top", fontsize=8, color="#6a6a65")
    ax[r, 0].set_ylabel(f"{name}\nCSI shape correlation"); ax[r, 1].set_ylabel("Share of CSI shape predicted"); ax[r, 0].set_ylim(-.05, 1.03)
ax[0, 0].plot([int(k) for k in real], list(real.values()), "k*", ms=9, label="Your captures (stick)")
ax[0, 0].legend(frameon=False, fontsize=8); ax[1, 0].set_xlabel("Angle between two positions (degrees)"); ax[1, 1].set_xlabel("Spacing between measured angles (degrees)")
for a in ax.flat: a.spines[["top", "right"]].set_visible(False); a.tick_params(labelleft=True)
fig.suptitle("Simulated on TGn models B, C and D, with and without line of sight (line: average, band: range)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(R, "figures", "RS_rotation_sim.png"), dpi=170)
