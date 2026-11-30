"""Usable HT40 packets per location (minimum across the five angles) and whether 8 is enough."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, CORE, MIN_PK, STATIC

d = load("HT40"); n = d["n"][:, CORE]
keep = ~STATIC
mn_all = n[keep].min(1)                         # 424 locations
ok = mn_all >= MIN_PK; mn = mn_all[ok]          # 415
out = {"locations_after_removal": int(keep.sum()), "usable": int(ok.sum()),
       "dropped_min_counts": sorted(mn_all[~ok].tolist()), "dropped_ids": (np.where(keep)[0][~ok] + 1).tolist(),
       "min_count_percentiles_0_1_5_25_50_75_100": np.percentile(mn, [0, 1, 5, 25, 50, 75, 100]).tolist(),
       "bands": {"8-99": int(((mn >= 8) & (mn < 100)).sum()), "100-499": int(((mn >= 100) & (mn < 500)).sum()),
                 "500-899": int(((mn >= 500) & (mn < 900)).sum()), "900+": int((mn >= 900).sum())},
       "lowest_ten": sorted(mn.tolist())[:10]}
# is 8 enough? error of an estimate built from only 8 packets, against the full-file estimate
A = d["amp"][keep][ok][:, CORE].astype(float); pk = d["pk"][keep][ok][:, CORE].astype(float)
e8 = sym_nmse(np.median(pk, 2), A).ravel(); e1 = sym_nmse(pk[:, :, 0], A).ravel()
rot = np.concatenate([sym_nmse(A[:, i], A[:, i + 1]) for i in range(4)])
out["error_of_8_packet_estimate"] = dict(median=float(np.median(e8)), p95=float(np.percentile(e8, 95)), max=float(e8.max()))
out["error_of_1_packet"] = dict(median=float(np.median(e1)), p95=float(np.percentile(e1, 95)))
out["rotation_effect_30deg"] = dict(median=float(np.median(rot)), p05=float(np.percentile(rot, 5)))
json.dump(out, open(os.path.join(RESULTS, "Q_packet_counts.json"), "w"), indent=1); print(json.dumps(out, indent=1))

INK, MUTED, SURF, BLUE = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6"
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.5, 1]))
for a in ax:
    a.set_facecolor(SURF); a.grid(color="#e7e6e1", lw=0.6); a.set_axisbelow(True); a.tick_params(colors=MUTED, labelsize=8)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    for s in ["left", "bottom"]: a.spines[s].set_color("#c9c8c2")
ax[0].hist(mn, bins=np.arange(0, 1001, 25), color=BLUE, edgecolor=SURF, linewidth=1)
ax[0].axvline(MIN_PK, color=INK, lw=1, ls="--"); ax[0].text(MIN_PK + 8, ax[0].get_ylim()[1] * 0.92, "threshold: 8 packets", fontsize=8, color=INK)
ax[0].set_xlabel("usable 40 MHz packets, minimum across the five angles of a location", fontsize=9, color=MUTED); ax[0].set_ylabel("locations", fontsize=9, color=MUTED)
ax[0].set_title(f"Usable packets per location ({ok.sum()} locations)", fontsize=10, color=INK, loc="left")
bins = np.linspace(-6.5, 0, 80)
for v, lab, col in [(e8, "estimate from only 8 packets vs full file", BLUE), (rot, "30 degree rotation, same location", "#eb6834")]:
    ax[1].hist(np.log10(np.maximum(v, 1e-7)), bins, color=col, alpha=.8, label=lab, edgecolor=SURF, linewidth=0.3)
ax[1].set_xlabel("log10 shape distance", fontsize=9, color=MUTED); ax[1].set_ylabel("count", fontsize=9, color=MUTED)
ax[1].set_title("Is 8 packets enough? Estimate error against the rotation effect", fontsize=10, color=INK, loc="left"); ax[1].legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "Q_packet_counts.png"), dpi=140, facecolor=SURF)
