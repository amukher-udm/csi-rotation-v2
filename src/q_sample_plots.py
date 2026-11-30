"""Sample plots: raw packets, per-angle amplitude and per-angle sanitised phase for a few locations."""
import os, sys
import numpy as np, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, ANG, CORE, STATIC, HT40_STEP

COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]     # validated categorical order (dataviz skill)
INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"
LOCS = [(120, "Location 120"), (300, "Location 300"), (400, "Location 400 (low-change)")]


def style(a):
    a.set_facecolor(SURF)
    for s in ["top", "right"]: a.spines[s].set_visible(False)
    for s in ["left", "bottom"]: a.spines[s].set_color("#c9c8c2")
    a.tick_params(colors=MUTED, labelsize=8); a.grid(color="#e7e6e1", lw=0.6); a.set_axisbelow(True)


def main(c="HT40", fname="Q_samples_HT40.png"):
    d = load(c); k = d["k"].astype(int); sub = k - 64
    h = h5py.File(CACHE_H5, "r"); loc = h["location"][:]; ang = h["angle"][:]; fc = h["fc"][:]
    fcs = (0x88,) if c == "HT40" else (0x80, 0x50)
    # split the tone axis at gaps so lines are not drawn across the DC / guard gap
    brk = np.where(np.diff(k) > 1)[0] + 1; segs = np.split(np.arange(len(k)), brk)
    fig, ax = plt.subplots(len(LOCS), 3, figsize=(15, 3.5 * len(LOCS)), facecolor=SURF)
    for r, (l, title) in enumerate(LOCS):
        # raw packets at 90 degrees, unit power, no repair
        idx = np.where((loc == l) & (ang == 90) & np.isin(fc, fcs))[0][:60]
        raw = np.abs(h["csi"][idx[0]:idx[-1] + 1][np.isin(np.arange(idx[0], idx[-1] + 1), idx)][:, MASKS[c]])
        raw = raw / np.sqrt((raw ** 2).mean(1, keepdims=True))
        a = ax[r, 0]; style(a)
        for s in segs:
            a.plot(sub[s], raw[:, s].T, color="#8f8e88", lw=0.5, alpha=0.5)
            a.plot(sub[s], d["amp"][l - 1, 3][s], color=INK, lw=2)
        a.set_title(f"{title}: {len(raw)} raw packets at 90 deg (grey), estimate (black)", fontsize=8, color=INK, loc="left")
        a.set_ylabel("amplitude (unit power)", fontsize=8, color=MUTED)
        a2 = ax[r, 1]; style(a2); a3 = ax[r, 2]; style(a3)
        for j, ai in enumerate(CORE):
            amp = d["amp"][l - 1, ai].astype(float); cx = d["cx"][l - 1, ai].astype(complex).copy()
            if c == "HT40": cx[k > 64] *= np.exp(-1j * HT40_STEP)
            ph = np.angle(cx)
            for si, s in enumerate(segs):
                a2.plot(sub[s], amp[s], color=COL[j], lw=2, label=f"{ANG[ai]} deg" if si == 0 else None)
                a3.plot(sub[s], np.unwrap(ph[s]), color=COL[j], lw=2)
        a2.set_title("Amplitude at each antenna angle (file estimates)", fontsize=9, color=INK, loc="left")
        a2.set_ylabel("amplitude (unit power)", fontsize=8, color=MUTED)
        a3.set_title("Phase at each angle (linear slope and common phase removed)", fontsize=9, color=INK, loc="left")
        a3.set_ylabel("residual phase (rad)", fontsize=8, color=MUTED)
        for a_ in ax[r]: a_.set_xlabel("subcarrier index (312.5 kHz spacing)", fontsize=8, color=MUTED)
        a2.set_ylim(0, max(a2.get_ylim()[1], 2.2)); ax[r, 0].set_ylim(0, max(ax[r, 0].get_ylim()[1], 2.2))
    hd, lb = ax[0, 1].get_legend_handles_labels()
    fig.legend(hd, lb, ncol=5, frameon=False, loc="upper right", fontsize=9, title="Antenna angle", title_fontsize=9, bbox_to_anchor=(0.99, 1.0))
    fig.suptitle(f"{c} frames: sample CSI at three locations", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(os.path.join(FIGURES, fname), dpi=140, facecolor=SURF)


if __name__ == "__main__":
    main("HT40", "Q_samples_HT40.png")
    main("20MHZ", "Q_samples_20MHZ.png")
