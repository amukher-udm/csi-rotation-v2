"""Builds notebooks/paper_narrative.ipynb from the cell sources below, executes it, and exports HTML.

    python notebooks/build_notebook.py

Requires cache/csi.h5 and cache/est.npz (src/a0_build_cache.py, src/a1_estimates.py)."""
import os, sys
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from nbconvert import HTMLExporter

HERE = os.path.dirname(os.path.abspath(__file__))
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# =============================================================================================
md(r"""
# One antenna tilt, two security consequences
## Wi-Fi CSI fingerprints do not survive re-orientation of the transmit antenna

**Question.** A static Wi-Fi link has a stable channel-state-information (CSI) fingerprint. What
happens to that fingerprint when the access point's antenna is tilted to an orientation that was
never enrolled?

**Finding.** On 408 indoor links, the fingerprint at a new orientation is as far from the enrolled
fingerprint as a *different link's* fingerprint is. The effect is already complete at the smallest
step measured (30°), does not follow a polarisation model, and cannot be predicted from other
orientations of the same link.

**Two consequences.**

1. *Fingerprint-based security is valid only for the orientations enrolled.* A verifier that works
   perfectly while the antenna is untouched cannot tell the genuine link from an impostor after
   re-orientation (equal error rate from about 0 % to about 48 %).
2. *A passive fingerprinting observer cannot re-link the device.* With four orientations of every
   candidate link enrolled, the link is identified at a fifth orientation about 2 % of the time
   among 81 candidates (chance 1.2 %), including by matchers trained for rotation invariance.

**Scope.** Evidence for a mechanism, from recorded captures: five to seven orientations at 30°
spacing, one access point, one single-antenna observer. It is not a built defence, and it does
not address multi-antenna observers or human-activity sensing.

---
**How to read this notebook.** Each section states what is computed, shows the code, then a
figure or table, then one or two sentences on what it shows. Figures are numbered as they would
appear in a paper. Sections 3–5 carry the main result; 6–8 explain it; 9 gives the static baseline.
""")

code(r"""
import os, sys, json, warnings, itertools
import numpy as np, pandas as pd, h5py
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "src"))
from common import MASKS, CACHE_H5, RESULTS, sym_nmse, complex_nmse, hampel_amp, SEED
from b_structure import load, STATIC, CORE, ANG, MIN_PK, pdp_feat, HT40_STEP
%matplotlib inline

rng = np.random.default_rng(SEED)
pd.set_option("display.float_format", lambda v: f"{v:.4g}")

# --- figure style: one validated categorical palette, recessive axes, text in ink colours
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
INK, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e7e6e1"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 9,
                     "axes.edgecolor": "#c9c8c2", "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titlelocation": "left", "figure.dpi": 110,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8})
FIGDIR = os.path.join(ROOT, "figures", "notebook"); os.makedirs(FIGDIR, exist_ok=True)
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(FIGDIR, name + ".png"), dpi=200); plt.show()

def boot_ci(per_link, stat=np.mean, n=2000):
    # 95 % interval by resampling links (not packets or pairs)
    per_link = np.asarray(per_link); L = len(per_link)
    b = [stat(per_link[rng.integers(0, L, L)]) for _ in range(n)]
    return np.percentile(b, [2.5, 97.5])

def pct(x, d=1): return f"{100 * x:.{d}f} %"

def errs(v, ci):
    # asymmetric error-bar lengths from point values and (n, 2) intervals, never negative
    v = np.asarray(v, float); ci = np.asarray(ci, float); return [np.maximum(v - ci[:, 0], 0), np.maximum(ci[:, 1] - v, 0)]
""")

# =============================================================================================
md(r"""
## 1. Test bed and data

**Setup.** A commodity access point (TP-Link N750, OpenWrt) with one external antenna mounted on a
hobby servo. The antenna tilts in a vertical plane about its hinge; 90° is upright. A Raspberry
Pi 4 (bcm43455c0, one antenna, Nexmon CSI) captures frames transmitted by the access point on
channel 36, with a 40 MHz capture at 5 GHz. The access point stays put; the receiver is moved to
500 positions in classrooms, labs and offices. At each position five captures of about 2 s
(≈ 1000 packets) are taken about 6 s apart. At 424 positions the antenna is set to a different
orientation for each capture (30°, 60°, 90°, 120°, 150°; some also 0° and 180°). At the other 76
it stays at one orientation throughout, which gives a static baseline (Section 9).

A **link** is one transmitter–receiver geometry, that is, one receiver position.

**Processing** (code in `src/a0_build_cache.py`, `src/a1_estimates.py`):

- guard, DC and edge bins are masked; 40 MHz data frames (113 tones) and 20 MHz beacons (56 tones)
  are kept apart and never compared with each other;
- each packet is scaled to unit power, because the receiver does not report its gain;
- packets that are robust outliers against their capture's median profile are dropped;
- the **fingerprint** of a (link, orientation) is the per-tone median amplitude over the capture,
  and, for complex CSI, the coherent mean after removing each packet's linear phase and common phase.

**Distance.** $d(a,b) = 1-\cos^2(a,b)$ between two amplitude profiles: 0 for identical shape,
insensitive to scale. For complex CSI the best complex scalar and linear phase are applied first.
""")

code(r"""
H = load("HT40"); B = load("20MHZ")          # 40 MHz data frames, 20 MHz beacons
man = pd.read_csv(os.path.join(RESULTS, "manifest.csv"))

def usable(d, idx=CORE):
    return (d["n"][:, idx] >= MIN_PK).all(1) & ~STATIC      # enough packets at every orientation, antenna rotating

okH, okB = usable(H), usable(B)
acc = pd.DataFrame({"count": [500, int(STATIC.sum()), int((~STATIC).sum()), int(okH.sum()), int(okB.sum()),
                              int(usable(H, list(range(7))).sum()), int(usable(B, list(range(7))).sum())]},
                   index=["receiver positions recorded", "static-antenna positions, used only as a baseline (Section 9)",
                          "positions with the antenna re-oriented between captures", "usable links, 40 MHz data frames (≥ 100 packets in every orientation capture)",
                          "usable links, 20 MHz beacons (≥ 8 packets in every orientation capture)",
                          "… of which with seven orientations (0°–180°), 40 MHz", "… of which with seven orientations, beacons"])
display(Markdown("**Table 1. Link accounting.**")); display(acc)

fc = {}
for s in man.fc_counts:
    for k, v in json.loads(s).items(): fc[k] = fc.get(k, 0) + v
tot = sum(fc.values())
frames = pd.DataFrame([("QoS data (ping replies)", "40 MHz HT", fc.get("0x88", 0)), ("beacon / probe response", "20 MHz", fc.get("0x80", 0) + fc.get("0x50", 0)),
                       ("BlockAck", "40 MHz (duplicated 20 MHz)", fc.get("0x94", 0)), ("other", "", tot - sum(fc.get(k, 0) for k in ["0x88", "0x80", "0x50", "0x94"]))],
                      columns=["frame type", "format", "packets"])
frames["share"] = (100 * frames.packets / tot).round(2).astype(str) + " %"
display(Markdown(f"**Table 2. Frame mix** ({tot:,} CSI packets in {len(man):,} captures).")); display(frames)
""")

code(r"""
# Figure 1: how many usable 40 MHz packets does each link have at its weakest orientation?
mn = H["n_raw"][:, CORE][~STATIC].min(1)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3), gridspec_kw=dict(width_ratios=[1.6, 1]))
ax[0].hist(mn, bins=np.arange(0, 1001, 25), color=COL[0], edgecolor=SURF, lw=1)
ax[0].axvline(MIN_PK if False else 100, color=INK, ls="--", lw=1); ax[0].text(108, ax[0].get_ylim()[1] * 0.9, "threshold: 100 packets", color=INK, fontsize=8)
ax[0].set_xlabel("usable 40 MHz packets (minimum over the five orientations of a link)"); ax[0].set_ylabel("links")
ax[0].set_title("(a) Packets per link")
# how good is a fingerprint built from only 8 packets, against the full-capture fingerprint?
A = H["amp"][okH][:, CORE].astype(float); pk = H["pk"][okH][:, CORE].astype(float)
e8 = sym_nmse(np.median(pk, 2), A).ravel()
rot = np.concatenate([sym_nmse(A[:, i], A[:, i + 1]) for i in range(4)])
bins = np.linspace(-6.5, 0, 70)
ax[1].hist(np.log10(e8), bins, color=COL[0], alpha=.85, label="fingerprint from 8 packets vs full capture")
ax[1].hist(np.log10(rot), bins, color=COL[1], alpha=.85, label="30° re-orientation, same link")
ax[1].set_xlabel("log10 distance"); ax[1].set_ylabel("count"); ax[1].set_title("(b) Estimation error vs the effect studied"); ax[1].legend()
save(fig, "fig01_packets")
print(f"median packets at the weakest orientation: {np.median(mn[mn >= 100]):.0f};  links below 100: {(mn < 100).sum()} of {len(mn)}")
print(f"8-packet fingerprint error: median {np.median(e8):.5f};  30° re-orientation: median {np.median(rot):.3f}")
""")

md(r"""
**Reading Figure 1.** Almost every link has several hundred packets at its weakest orientation;
16 links fall below the 100-packet bar and are not used. Even an 8-packet fingerprint differs
from the full-capture one by about 0.0001, more than three orders of magnitude below the effect of
a single 30° re-orientation, so estimation noise plays no role in what follows.
""")

# =============================================================================================
md(r"""
## 2. What the raw data looks like

Two example links. Left: individual packets at one orientation (grey) and the fingerprint
(black). Middle and right: amplitude and phase fingerprints at the five orientations.
""")

code(r"""
# Figure 2: raw packets, and fingerprints at each orientation, for two links
h5 = h5py.File(CACHE_H5, "r"); loc_all, ang_all, fc_all = h5["location"][:], h5["angle"][:], h5["fc"][:]
k = np.where(MASKS["HT40"])[0]; sub = k - 64
segs = np.split(np.arange(len(k)), np.where(np.diff(k) > 1)[0] + 1)      # do not draw across the DC gap
fig, ax = plt.subplots(2, 3, figsize=(13, 6.2))
for r, link in enumerate([120, 300]):
    idx = np.where((loc_all == link) & (ang_all == 90) & (fc_all == 0x88))[0][:60]
    raw = np.abs(h5["csi"][idx[0]:idx[-1] + 1][:, MASKS["HT40"]]); raw = raw / np.sqrt((raw ** 2).mean(1, keepdims=True))
    for s in segs:
        ax[r, 0].plot(sub[s], raw[:, s].T, color="#8f8e88", lw=0.5, alpha=0.5)
        ax[r, 0].plot(sub[s], H["amp"][link - 1, 3][s], color=INK, lw=2)
    ax[r, 0].set_title(f"Link {link}: raw packets at 90° (grey), fingerprint (black)"); ax[r, 0].set_ylabel("amplitude (unit power)")
    for j, ai in enumerate(CORE):
        amp = H["amp"][link - 1, ai].astype(float); cx = H["cx"][link - 1, ai].astype(complex).copy()
        cx[k > 64] *= np.exp(-1j * HT40_STEP)                              # constant offset between the two 20 MHz halves
        for si, s in enumerate(segs):
            ax[r, 1].plot(sub[s], amp[s], color=COL[j], lw=1.8, label=f"{ANG[ai]}°" if si == 0 else None)
            ax[r, 2].plot(sub[s], np.unwrap(np.angle(cx[s])), color=COL[j], lw=1.8)
    ax[r, 1].set_title("Amplitude fingerprint at each orientation"); ax[r, 1].set_ylabel("amplitude (unit power)")
    ax[r, 2].set_title("Phase (linear slope and common phase removed)"); ax[r, 2].set_ylabel("residual phase (rad)")
    for a in ax[r]: a.set_xlabel("subcarrier index")
    ax[r, 0].set_ylim(0, 2.2); ax[r, 1].set_ylim(0, 2.2)
ax[0, 1].legend(ncol=5, title="antenna orientation", loc="upper center", title_fontsize=8)
save(fig, "fig02_samples")
""")

code(r"""
# Table 3: data quality. Spikes in raw packets vs fingerprints; stability within one capture
rows = []
for name, d, ok in [("40 MHz data frames", H, okH), ("20 MHz beacons", B, okB)]:
    A = d["amp"][ok][:, CORE].astype(float); pk = d["pk"][ok][:, CORE].astype(float)
    spike = lambda X: (np.abs(X - hampel_amp(X)[0]) / hampel_amp(X)[0] > 0.2).any(-1).mean()   # a tone > 20 % off its neighbours
    within = sym_nmse(d["ampT1"][ok][:, CORE].astype(float), d["ampT2"][ok][:, CORE].astype(float)).ravel()
    c = "HT40" if d is H else "20MHZ"
    rej = man[f"n_{c}_outlier_reject"].sum() / man[f"n_{c}_confirmed"].sum()
    rows.append({"frames": name, "links": int(ok.sum()), "tones": A.shape[-1], "packets dropped as outliers": pct(rej),
                 "raw packets with a spike": pct(spike(pk)), "fingerprints with a spike": pct(spike(A)),
                 "within-capture distance, median": np.median(within), "… 95th percentile": np.percentile(within, 95)})
display(Markdown("**Table 3. Data quality.** Within-capture distance compares fingerprints built from the first and second half of one 2 s capture."))
display(pd.DataFrame(rows).set_index("frames").T)
""")

md(r"""
**Reading Figure 2 and Table 3.** Within one capture the channel is extremely stable: packets sit
on the fingerprint apart from occasional single-tone spikes, which the per-tone median removes.
Across orientations the same link produces visibly different amplitude and phase profiles, with
peaks and notches at different subcarriers and no gradual drift from 30° to 150°.
""")

# =============================================================================================
md(r"""
## 3. The central observation: another orientation looks like another link

Three populations of fingerprint pairs are compared:

- **within capture**: the same link and orientation, two halves of one capture;
- **same link, other orientation**;
- **different link, same orientation**.
""")

code(r"""
def shape_matrix(d, ok, idx=CORE):
    # pairwise shape distance between all (link, orientation) fingerprints -> (L, A, L, A)
    A = d["amp"][ok][:, idx].astype(float); L, na = A.shape[:2]
    a = A.reshape(L * na, -1); a = a / np.linalg.norm(a, axis=1, keepdims=True)
    return (1 - (a @ a.T) ** 2).reshape(L, na, L, na)

def populations(d, ok):
    T = shape_matrix(d, ok); L = T.shape[0]; ar = np.arange(L)
    cross = {int(ANG[CORE[j]] - ANG[CORE[i]]): [] for i in range(5) for j in range(i + 1, 5)}
    for i in range(5):
        for j in range(i + 1, 5): cross[int(ANG[CORE[j]] - ANG[CORE[i]])].append(T[ar, i, ar, j])
    cross = {s: np.stack(v, 1) for s, v in cross.items()}                 # separation -> (L, pairs)
    iu = np.triu_indices(L, 1)
    diff = np.concatenate([T[iu[0], a, iu[1], a] for a in range(5)])        # different link, same orientation
    # per-link version of 'different link' for link-level intervals: 30 random partners
    partner = rng.integers(0, L - 1, (L, 30)); partner += partner >= ar[:, None]
    diff_link = np.stack([T[ar[:, None], a, partner, a] for a in range(5)], 2).reshape(L, -1)
    within = sym_nmse(d["ampT1"][ok][:, CORE].astype(float), d["ampT2"][ok][:, CORE].astype(float))
    return T, within, cross, diff, diff_link

TH, withinH, crossH, diffH, diffH_link = populations(H, okH)
TB, withinB, crossB, diffB, diffB_link = populations(B, okB)

def row(v_link):   # median with a link-bootstrap interval
    m = np.median(v_link, 1); lo, hi = boot_ci(m, np.median, 1000); return f"{np.median(m):.3f}  ({lo:.3f}–{hi:.3f})"
tab = pd.DataFrame({"40 MHz data frames": [f"{np.median(withinH):.5f}"] + [row(crossH[s]) for s in (30, 60, 90, 120)] + [row(diffH_link)],
                    "20 MHz beacons": [f"{np.median(withinB):.5f}"] + [row(crossB[s]) for s in (30, 60, 90, 120)] + [row(diffB_link)]},
                   index=["within capture"] + [f"same link, orientations {s}° apart" for s in (30, 60, 90, 120)] + ["different link, same orientation"])
display(Markdown("**Table 4. Median fingerprint distance** (95 % interval over links).")); display(tab)
""")

code(r"""
# Figure 3: (a) the three distance distributions, (b) distance versus angular separation
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
allcross = np.concatenate([v.ravel() for v in crossH.values()])
bins = np.linspace(-6, 0, 90)
for v, lab, c in [(withinH.ravel(), "within capture", COL[2]), (allcross, "same link, other orientation", COL[1]), (diffH, "different link, same orientation", COL[0])]:
    ax[0].hist(np.log10(np.maximum(v, 1e-6)), bins, density=True, alpha=.6, color=c, label=lab)
ax[0].set_xlabel("log10 distance"); ax[0].set_ylabel("density"); ax[0].set_title("(a) Distance distributions, 40 MHz frames"); ax[0].legend()
for (cross, diff_link, within, lab, c, mk) in [(crossH, diffH_link, withinH, "40 MHz data frames", COL[0], "o"), (crossB, diffB_link, withinB, "20 MHz beacons", COL[1], "s")]:
    seps = [30, 60, 90, 120]; med = [np.median(np.median(cross[s], 1)) for s in seps]
    ci = np.array([boot_ci(np.median(cross[s], 1), np.median, 500) for s in seps])
    ax[1].errorbar(seps, med, yerr=errs(med, ci), color=c, marker=mk, lw=2, capsize=3, label=f"{lab}: same link")
    ax[1].axhline(np.median(diff_link), color=c, ls="--", lw=1.2); ax[1].text(149, np.median(diff_link) * 1.12, "different link", color=INK, fontsize=8, va="bottom", ha="right")
    ax[1].axhline(np.median(within), color=c, ls=":", lw=1.2)
ax[1].set_yscale("log"); ax[1].set_xlim(22, 150); ax[1].set_xticks([30, 60, 90, 120])
ax[1].set_xlabel("angular separation between the two orientations (degrees)"); ax[1].set_ylabel("median distance")
ax[1].set_title("(b) No dependence on separation (dotted: within capture)"); ax[1].legend(loc="center left")
save(fig, "fig03_distances")
q = lambda v: np.round(np.percentile(v, [25, 50, 75]), 3)
print("quartiles, same link / other orientation :", q(allcross)); print("quartiles, different link / same orientation:", q(diffH))
print(f"share of same-link pairs closer than the median different-link pair: {pct(np.mean(allcross < np.median(diffH)))}")
""")

md(r"""
**Reading Table 4 and Figure 3.** The same link at another orientation and a different link at the
same orientation have essentially the same distance distribution, three to four orders of
magnitude above the within-capture level. A distance of 0.22 is a squared cosine of 0.78: two
fingerprints at different orientations are still broadly alike, as any two indoor amplitude
profiles are; the point is that they are *no more alike than fingerprints of two different links*.
The effect is complete at 30° and does not grow with separation.
""")

code(r"""
# Table 5: is it position or polarisation, and is it elapsed time?
# (a) 0° and 180° share the antenna axis but not its position; compare with the perpendicular 0°/90° pair on the same links
ok7 = usable(H, list(range(7))); A7 = H["amp"][ok7].astype(float)
r1 = {"links": int(ok7.sum()), "0° vs 180° (same axis, displaced)": np.median(sym_nmse(A7[:, 0], A7[:, 6])),
      "0° vs 90° (perpendicular)": np.median(sym_nmse(A7[:, 0], A7[:, 3])), "90° vs 180° (perpendicular)": np.median(sym_nmse(A7[:, 3], A7[:, 6]))}
# (b) the captures of one link were taken about 6 s apart; some pairs are much further apart in time
t0 = H["t0"][okH][:, CORE]; A = H["amp"][okH][:, CORE].astype(float); iu = np.triu_indices(5, 1)
dist = sym_nmse(A[:, iu[0]], A[:, iu[1]]).ravel(); gap = np.abs(t0[:, iu[0]] - t0[:, iu[1]]).ravel()
r2 = pd.DataFrame([{"time between the two captures": f"{lo}–{hi} s", "pairs": int(m.sum()), "median distance": np.median(dist[m])}
                   for lo, hi in [(0, 9), (9, 15), (15, 21), (21, 30), (30, 600)] for m in [(gap >= lo) & (gap < hi)]])
display(Markdown("**Table 5a. Same-axis versus perpendicular pairs** (40 MHz frames, links with seven orientations).")); display(pd.Series(r1).to_frame("median distance"))
display(Markdown("**Table 5b. Distance versus elapsed time** between the two captures.")); display(r2.set_index("time between the two captures"))
""")

md(r"""
**Reading Table 5.** The 0°/180° pair has the same antenna axis and differs only in where the
antenna sits, yet it is as different as a perpendicular pair: displacement alone is enough.
Distance does not depend on the time between captures, so elapsed time is not what changes the
fingerprint.
""")

# =============================================================================================
md(r"""
## 4. Consequence 1: a fingerprint verifier fails after re-orientation

CSI fingerprints are used to authenticate a transmitter's location, to localise devices and to
detect tampering. All such systems accept a probe when its distance to an enrolled fingerprint is
below a threshold. Here:

- **genuine, orientation unchanged**: the other half of the same capture;
- **genuine, new orientation**: the same link at an orientation that was not enrolled (the nearest
  of the enrolled fingerprints is used);
- **impostor**: a different link, at an enrolled orientation.
""")

code(r"""
def verifier_sets(d, ok, T, n_enrolled):
    L = T.shape[0]; ar = np.arange(L)
    same = sym_nmse(d["ampT1"][ok][:, CORE].astype(float), d["ampT2"][ok][:, CORE].astype(float)).ravel()
    partner = rng.permutation(L); partner = np.where(partner == ar, np.roll(partner, 1), partner)
    gen, imp = [], []
    for a in range(5):
        others = [b for b in range(5) if b != a]
        for enr in ([[b] for b in others] if n_enrolled == 1 else [others]):
            gen.append(np.min(np.stack([T[ar, a, ar, b] for b in enr]), 0))               # genuine probe at orientation a
            imp.append(np.min(np.stack([T[partner, enr[0], ar, b] for b in enr]), 0))     # impostor at an enrolled orientation
    return same, np.concatenate(gen), np.concatenate(imp)

def eer(g, i):
    ts = np.quantile(np.r_[g, i], np.linspace(0, 1, 4001)); frr = np.array([np.mean(g >= t) for t in ts]); far = np.array([np.mean(i < t) for t in ts])
    j = np.argmin(np.abs(frr - far)); return (frr[j] + far[j]) / 2

sameH, gen1H, imp1H = verifier_sets(H, okH, TH, 1); _, gen4H, imp4H = verifier_sets(H, okH, TH, 4)
sameB, gen1B, imp1B = verifier_sets(B, okB, TB, 1); _, gen4B, imp4B = verifier_sets(B, okB, TB, 4)

t_tight = np.percentile(sameH, 99.9)
rows = [{"verifier threshold": f"tight: accepts 99.9 % of genuine probes when nothing moved ({t_tight:.4f})",
         "genuine accepted, orientation unchanged": pct(np.mean(sameH < t_tight)), "genuine accepted, new orientation": pct(np.mean(gen1H < t_tight)), "impostor accepted": pct(np.mean(imp1H < t_tight), 2)}]
for qv in [50, 90, 95, 99]:
    t = np.percentile(gen1H, qv)
    rows.append({"verifier threshold": f"loosened until {qv} % of genuine new-orientation probes pass ({t:.3f})", "genuine accepted, orientation unchanged": pct(np.mean(sameH < t)),
                 "genuine accepted, new orientation": pct(np.mean(gen1H < t)), "impostor accepted": pct(np.mean(imp1H < t))})
display(Markdown("**Table 6. Verifier outcomes, 40 MHz frames, one orientation enrolled.**")); display(pd.DataFrame(rows).set_index("verifier threshold"))
e = pd.DataFrame({"40 MHz data frames": [eer(sameH, imp1H), eer(gen1H, imp1H), eer(gen4H, imp4H)], "20 MHz beacons": [eer(sameB, imp1B), eer(gen1B, imp1B), eer(gen4B, imp4B)]},
                 index=["orientation unchanged", "new orientation, one orientation enrolled", "new orientation, four orientations enrolled"]).map(pct)
display(Markdown("**Table 7. Equal error rate of the verifier.**")); display(e)
""")

code(r"""
# Figure 4: acceptance rate versus threshold, and the resulting error trade-off
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ts = np.logspace(-5.5, 0, 400)
for v, lab, c, ls in [(sameH, "genuine, orientation unchanged", COL[2], "-"), (gen1H, "genuine, new orientation", COL[1], "-"), (imp1H, "impostor (different link)", COL[0], "--")]:
    ax[0].plot(ts, [np.mean(v < t) for t in ts], color=c, lw=2, ls=ls, label=lab)
ax[0].set_xscale("log"); ax[0].set_xlabel("verifier threshold on fingerprint distance"); ax[0].set_ylabel("fraction accepted")
ax[0].set_title("(a) Who gets accepted at each threshold (40 MHz frames)"); ax[0].legend(loc="upper left")
for g, i, lab, c in [(sameH, imp1H, "orientation unchanged", COL[2]), (gen1H, imp1H, "new orientation, 1 enrolled", COL[1]), (gen4H, imp4H, "new orientation, 4 enrolled", COL[4])]:
    tt = np.quantile(np.r_[g, i], np.linspace(0, 1, 1500))
    ax[1].plot([np.mean(i < t) for t in tt], [np.mean(g >= t) for t in tt], color=c, lw=2, label=lab)
ax[1].plot([0, 1], [1, 0], color=INK, lw=1, ls=":", label="no discrimination")
ax[1].set_xlabel("impostor accepted (false accept rate)"); ax[1].set_ylabel("genuine rejected (false reject rate)")
ax[1].set_title("(b) Error trade-off"); ax[1].legend()
save(fig, "fig04_verifier")
""")

md(r"""
**Reading Tables 6–7 and Figure 4.** While the antenna is untouched the verifier is essentially
perfect. At a new orientation, any threshold tight enough to be useful rejects the genuine link
every time; loosening it admits impostors at the same rate as genuine probes. The genuine and
impostor acceptance curves in Figure 4a lie on top of each other, and the error trade-off in 4b is
the no-discrimination diagonal. Enrolling four orientations instead of one does not move it. A
fingerprint is therefore bound to the antenna's physical state: an antenna that is knocked,
adjusted or deliberately moved invalidates enrolment with no other change to the link.
""")

# =============================================================================================
md(r"""
## 5. Consequence 2: a fingerprinting observer cannot re-link the device

**Protocol.** A passive observer with one single-antenna receiver has enrolled several antenna
orientations of every candidate link. It then sees a link at an orientation that is **not**
enrolled and must say which link it is. Candidate galleries hold 81 links (83 for beacons); each
orientation is held out in turn; intervals are bootstrapped over links.

**Matchers.** Amplitude shape; complex CSI after phase sanitisation; power-delay profile; received
power; a weighted combination of power and shape. Two learned matchers trained on *other* links
for rotation invariance (an LDA embedding and a neural embedding with a supervised contrastive
loss) model an observer who knows the countermeasure and has studied rotating links elsewhere.
""")

code(r"""
def all_matchers(d, ok, c, idx=CORE):
    # distance between every pair of (link, orientation) fingerprints, for each matcher -> dict of (L*A, L*A)
    A = d["amp"][ok][:, idx].astype(float); L, na = A.shape[:2]; D = {}
    a = A.reshape(L * na, -1); a = a / np.linalg.norm(a, axis=1, keepdims=True); D["amplitude shape"] = 1 - (a @ a.T) ** 2
    cx = d["cx"][ok][:, idx].astype(complex).reshape(L * na, -1); cx = cx / np.linalg.norm(cx, axis=1, keepdims=True)
    kc = d["k"] - d["k"].mean(); best = np.zeros((L * na, L * na))
    for s in np.linspace(-0.25, 0.25, 101):                                   # best residual linear phase
        best = np.maximum(best, np.abs((np.conj(cx) * np.exp(-1j * s * kc)[None, :]) @ cx.T) ** 2)
    D["complex CSI"] = 1 - best
    P = pdp_feat(d["cx"][ok][:, idx], c).reshape(L * na, -1); bp = np.full((L * na, L * na), np.inf)
    for sh in range(-4, 5):                                                    # best small delay shift
        qn = np.roll(P, sh, 1); qn = qn / np.linalg.norm(qn, axis=1, keepdims=True); pn = P / np.linalg.norm(P, axis=1, keepdims=True)
        bp = np.minimum(bp, 1 - (qn @ pn.T) ** 2)
    D["power-delay profile"] = bp
    r = d["rssi"][ok][:, idx].astype(float).reshape(-1); D["received power"] = np.abs(r[:, None] - r[None, :])
    D["power + shape"] = 0.6 * D["amplitude shape"] / np.median(D["amplitude shape"]) + 0.4 * D["received power"] / np.median(D["received power"])
    return D, L, na

def identify(Dm, na, links, probe, enrolled):
    # for each candidate link as the true one: is it the nearest gallery entry to its own probe?
    S = np.min(np.stack([Dm[np.ix_(links * na + b, links * na + probe)] for b in enrolled]), 0)
    S = S + 1e-12 * np.random.default_rng(1).standard_normal(S.shape)          # random tie-break
    return (S < np.diag(S)[None, :]).sum(0) == 0

def run_identification(D, L, na, G, n_enrolled=None, reps=60):
    hits = {m: np.zeros(L) for m in D}; tries = np.zeros(L); by_angle = {m: np.zeros(na) for m in D}; n_angle = np.zeros(na)
    for _ in range(reps):
        links = rng.choice(L, G, replace=False)
        for a in range(na):
            enr = [b for b in range(na) if b != a]
            if n_enrolled: enr = list(rng.choice(enr, n_enrolled, replace=False))
            for m in D:
                okm = identify(D[m], na, links, a, enr); hits[m][links] += okm; by_angle[m][a] += okm.sum()
            tries[links] += 1; n_angle[a] += G
    return {m: dict(top1=hits[m].sum() / tries.sum(), ci=boot_ci(hits[m] / np.maximum(tries, 1), np.mean, 1000),
                    correct=int(hits[m].sum()), total=int(tries.sum()), by_angle=by_angle[m] / n_angle) for m in D}

DH, LH, _ = all_matchers(H, okH, "HT40"); DB, LB, _ = all_matchers(B, okB, "20MHZ")
GH, GB = LH // 5, LB // 5
resH = run_identification(DH, LH, 5, GH); resB = run_identification(DB, LB, 5, GB)
""")

code(r"""
# Table 8: identification at an orientation that was not enrolled
def auc_same_vs_diff(Dm, L, na):
    from sklearn.metrics import roc_auc_score
    T = Dm.reshape(L, na, L, na); ar = np.arange(L); iu = np.triu_indices(na, 1)
    pos = np.concatenate([T[ar, i, ar, j] for i, j in zip(*iu)])
    o = rng.integers(0, L - 1, (L, 40)); o += o >= ar[:, None]
    neg = T[ar[:, None], rng.integers(0, na, (L, 40)), o, rng.integers(0, na, (L, 40))].ravel()
    return roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], -np.r_[pos, neg])

learned = json.load(open(os.path.join(RESULTS, "S2_privacy.json")))      # produced by src/s2_privacy.py (trained on other links, 5 folds)
rows = [{"matcher": "chance (1 / candidates)", "40 MHz: top-1": pct(1 / GH), "40 MHz: 95 % interval": "", "40 MHz: correct / probes": "", "40 MHz: AUC": "0.50", "beacons: top-1": pct(1 / GB), "beacons: AUC": "0.50"}]
for m in DH:
    r, rb = resH[m], resB[m]
    rows.append({"matcher": m, "40 MHz: top-1": pct(r["top1"]), "40 MHz: 95 % interval": f"{pct(r['ci'][0])} – {pct(r['ci'][1])}", "40 MHz: correct / probes": f"{r['correct']:,} / {r['total']:,}",
                 "40 MHz: AUC": f"{auc_same_vs_diff(DH[m], LH, 5):.2f}", "beacons: top-1": pct(rb["top1"]), "beacons: AUC": f"{auc_same_vs_diff(DB[m], LB, 5):.2f}"})
for key, name in [("A3_lda", "learned: LDA embedding (rotation-invariant)"), ("A4_contrastive_net", "learned: contrastive neural embedding")]:
    a, b = learned["HT40"][key], learned["20MHZ"][key]
    rows.append({"matcher": name, "40 MHz: top-1": pct(a["top1"]), "40 MHz: 95 % interval": f"± {pct(a['top1_sd_over_folds'])} over folds", "40 MHz: correct / probes": "",
                 "40 MHz: AUC": f"{a['verification_auc']:.2f}", "beacons: top-1": pct(b["top1"]), "beacons: AUC": f"{b['verification_auc']:.2f}"})
display(Markdown(f"**Table 8. Identifying a link at an orientation that was not enrolled.** Four orientations enrolled, {GH} candidate links (40 MHz) / {GB} (beacons). "
                 "AUC is for deciding 'same link, other orientation' against 'different link'."))
display(pd.DataFrame(rows).set_index("matcher"))
""")

code(r"""
# Figure 5: identification rate by matcher, with link-bootstrap intervals, against chance
names = list(DH) + ["learned: LDA", "learned: contrastive"]
vals = [resH[m]["top1"] for m in DH] + [learned["HT40"]["A3_lda"]["top1"], learned["HT40"]["A4_contrastive_net"]["top1"]]
los = [resH[m]["ci"][0] for m in DH] + [learned["HT40"][k]["top1"] - learned["HT40"][k]["top1_sd_over_folds"] for k in ("A3_lda", "A4_contrastive_net")]
his = [resH[m]["ci"][1] for m in DH] + [learned["HT40"][k]["top1"] + learned["HT40"][k]["top1_sd_over_folds"] for k in ("A3_lda", "A4_contrastive_net")]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
y = np.arange(len(names))[::-1]
ax[0].errorbar(100 * np.array(vals), y, xerr=errs(100 * np.array(vals), 100 * np.stack([los, his], 1)), fmt="o", color=COL[0], ms=6, capsize=3, lw=1.5)
ax[0].axvline(100 / GH, color=INK, ls="--", lw=1); ax[0].text(100 / GH - 0.08, -0.45, "chance", color=INK, fontsize=8, ha="right")
ax[0].set_yticks(y); ax[0].set_yticklabels(names); ax[0].set_xlim(0, 6); ax[0].set_xlabel("links correctly identified at the new orientation (%)")
ax[0].set_title(f"(a) Identification among {GH} candidates, 40 MHz frames")
# reference: the same matcher when the orientation is unchanged (two halves of one capture)
A1 = H["ampT1"][okH][:, CORE].astype(float); A2 = H["ampT2"][okH][:, CORE].astype(float)
n1 = A1 / np.linalg.norm(A1, axis=-1, keepdims=True); n2 = A2 / np.linalg.norm(A2, axis=-1, keepdims=True)
same_top1 = np.mean([np.mean(((n1[:, a] @ n2[:, a].T) ** 2).argmax(0) == np.arange(LH)) for a in range(5)])
ax[1].bar(["orientation\nunchanged", "new orientation\n(best matcher)", "chance"], [100 * same_top1, 100 * max(vals), 100 / GH], color=[COL[2], COL[1], "#8f8e88"], width=0.55)
for i, v in enumerate([100 * same_top1, 100 * max(vals), 100 / GH]): ax[1].text(i, v + 2, f"{v:.1f} %", ha="center", color=INK, fontsize=9)
ax[1].set_ylim(0, 112); ax[1].set_ylabel("links correctly identified (%)"); ax[1].set_title("(b) The same observer, with and without re-orientation")
ax[1].text(0.98, 0.6, f"unchanged: among all {LH} links; new orientation: among {GH}", transform=ax[1].transAxes, ha="right", fontsize=8, color=MUTED)
save(fig, "fig05_identification")
print(f"orientation unchanged: identification among all {LH} links = {pct(same_top1)} (within-capture comparison)")
""")

code(r"""
# Figure 6: does a stronger position help the observer? (a) more enrolled orientations, (b) fewer or more candidates
keep = ["complex CSI", "amplitude shape", "received power"]; sub = lambda D: {m: D[m] for m in keep}
by_k = {K: run_identification(sub(DH), LH, 5, GH, n_enrolled=K, reps=30) for K in (1, 2, 3, 4)}
sizes = [10, 20, 40, 81, 160, 320, LH]
by_g = {G: run_identification(sub(DH), LH, 5, G, reps=max(4, int(2400 / G))) for G in sizes}
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7))
for j, m in enumerate(keep):
    v = [by_k[K][m]["top1"] for K in by_k]; ci = np.array([by_k[K][m]["ci"] for K in by_k])
    ax[0].errorbar(list(by_k), 100 * np.array(v), yerr=errs(100 * np.array(v), 100 * ci), marker="o", color=COL[j], lw=2, capsize=3, label=m)
    v = np.array([by_g[G][m]["top1"] for G in sizes]); ci = np.array([by_g[G][m]["ci"] for G in sizes])
    ax[1].plot(sizes, v, marker="o", color=COL[j], lw=2, label=m); ax[1].fill_between(sizes, ci[:, 0], ci[:, 1], color=COL[j], alpha=.15, lw=0)
ax[0].axhline(100 / GH, color=INK, ls="--", lw=1, label="chance"); ax[0].set_ylim(0, 5); ax[0].set_xticks([1, 2, 3, 4])
ax[0].set_xlabel("orientations enrolled per link (probe orientation never among them)"); ax[0].set_ylabel("identified (%)"); ax[0].set_title("(a) Enrolling more orientations does not help"); ax[0].legend()
ax[1].plot(sizes, 1 / np.array(sizes), color=INK, ls="--", lw=1, label="chance")
ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_xlabel("number of candidate links"); ax[1].set_ylabel("fraction identified")
ax[1].set_title("(b) The margin over chance stays small at every gallery size"); ax[1].legend()
save(fig, "fig06_scaling")
display(Markdown("**Table 9. Identification rate relative to chance, by gallery size** (40 MHz frames, four orientations enrolled)."))
display(pd.DataFrame({m: {G: f"{pct(by_g[G][m]['top1'], 2)}  ({by_g[G][m]['top1'] * G:.1f}× chance)" for G in sizes} for m in keep}).rename_axis("candidate links"))
""")

code(r"""
# Table 10: per held-out orientation, and the seven-orientation links as a larger-state case
t10 = pd.DataFrame({m: {f"{int(ANG[CORE[a]])}°": pct(resH[m]["by_angle"][a]) for a in range(5)} for m in ["amplitude shape", "complex CSI", "received power"]}).rename_axis("held-out orientation")
display(Markdown("**Table 10a. Identification by held-out orientation** (40 MHz frames).")); display(t10)
idx7 = list(range(7)); ok7 = usable(H, idx7); D7, L7, na7 = all_matchers(H, ok7, "HT40", idx7); links7 = np.arange(L7)
t7 = {}
for m in ["amplitude shape", "complex CSI", "received power"]:
    per = np.stack([identify(D7[m], na7, links7, a, [b for b in range(na7) if b != a]) for a in range(na7)])
    lo, hi = boot_ci(per.mean(0), np.mean, 1000); t7[m] = f"{pct(per.mean())}  ({pct(lo)} – {pct(hi)})"
display(Markdown(f"**Table 10b. Seven orientations (0°–180°): six enrolled, the seventh probed.** {L7} links, all used as candidates; chance {pct(1 / L7)}."))
display(pd.Series(t7).to_frame("identified (95 % interval)"))
""")

code(r"""
# Figure 7: receiver operating curves for 'same link, other orientation' against 'different link'
from sklearn.metrics import roc_curve
fig, ax = plt.subplots(figsize=(5.2, 4.4)); ar = np.arange(LH); iu = np.triu_indices(5, 1)
for j, m in enumerate(["received power", "power + shape", "complex CSI", "amplitude shape", "power-delay profile"]):
    T = DH[m].reshape(LH, 5, LH, 5); pos = np.concatenate([T[ar, i, ar, k2] for i, k2 in zip(*iu)])
    o = rng.integers(0, LH - 1, (LH, 40)); o += o >= ar[:, None]; neg = T[ar[:, None], rng.integers(0, 5, (LH, 40)), o, rng.integers(0, 5, (LH, 40))].ravel()
    fpr, tpr, _ = roc_curve(np.r_[np.ones(len(pos)), np.zeros(len(neg))], -np.r_[pos, neg]); ax.plot(fpr, tpr, color=COL[j], lw=2, label=m)
ax.plot([0, 1], [0, 1], color=INK, ls=":", lw=1, label="chance"); ax.set_xlabel("different link declared the same"); ax.set_ylabel("same link recognised")
ax.set_title("Linking decisions across orientations, 40 MHz frames"); ax.legend()
save(fig, "fig07_roc")
""")

md(r"""
**Reading Tables 8–10 and Figures 5–7.** Every matcher identifies the link at a new orientation
2 to 3 % of the time, against 1.2 % for guessing: within about two percentage points of chance
for every matcher. Phase and delay-domain information do not help, nor does combining cues, nor training for
rotation invariance on hundreds of other links. More enrolled orientations give no leverage
(Figure 6a), and the margin over chance stays between one and about two-and-a-half times at every
gallery size (Figure 6b, Table 9). The only cue above the diagonal in Figure 7 is received power,
and only slightly: the link's average signal strength is the one property that partly survives.
""")

# =============================================================================================
md(r"""
## 6. Why: there is nothing link-specific left to exploit

Three checks on whether the fingerprint at one orientation carries information about another.

**6.1 A polarisation model.** If re-orientation acted only by rotating the antenna's polarisation,
per-tone power would follow $|h|^2 = A + B\cos 2\theta + C\sin 2\theta$. Fitting the three
coefficients to five orientations leaves, for unstructured data, half of the across-orientation
variance unexplained by construction. The control replaces each row by a fingerprint from a
*different* link.
""")

code(r"""
def pol_basis(theta): t = np.deg2rad(np.asarray(theta, float)); return np.stack([np.ones_like(t), np.cos(2 * t), np.sin(2 * t)], 1)
def unexplained(P, theta):
    X = pol_basis(theta); Hat = X @ np.linalg.pinv(X); R = P - np.einsum("ij,njk->nik", Hat, P)
    return (R ** 2).sum((1, 2)) / ((P - P.mean(1, keepdims=True)) ** 2).sum((1, 2))
def shuffled_rows(P): return np.stack([P[rng.permutation(len(P)), r] for r in range(P.shape[1])], 1)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5)); rows = []
for j, (name, d, ok) in enumerate([("40 MHz data frames", H, okH), ("20 MHz beacons", B, okB)]):
    shape = d["amp"][ok][:, CORE].astype(float) ** 2
    gain = 10 ** (d["rssi"][ok][:, CORE].astype(float) / 10); gain = gain / gain.mean(1, keepdims=True)
    P = shape * gain[:, :, None]                                      # per-tone power, scaled by received power
    real = unexplained(P, ANG[CORE]); null = np.concatenate([unexplained(shuffled_rows(shape) * gain[:, :, None], ANG[CORE]) for _ in range(5)])
    sv = np.linalg.svd(shape, compute_uv=False) ** 2; svn = np.linalg.svd(shuffled_rows(shape), compute_uv=False) ** 2
    rows.append({"frames": name, "unexplained, same link": np.median(real), "unexplained, rows from different links": np.median(null), "unexplained if no structure": 0.5,
                 "energy beyond rank 3, same link": pct(np.median(1 - sv[:, :3].sum(1) / sv.sum(1)), 2), "energy beyond rank 3, different links": pct(np.median(1 - svn[:, :3].sum(1) / svn.sum(1)), 2)})
    ax[j].hist(real, np.linspace(0, 1, 40), color=COL[1], alpha=.75, density=True, label="five orientations of one link")
    ax[j].hist(null, np.linspace(0, 1, 40), color=COL[0], alpha=.55, density=True, label="five fingerprints from different links")
    ax[j].axvline(0.5, color=INK, ls="--", lw=1); ax[j].set_xlabel("share of across-orientation variance the model leaves unexplained"); ax[j].set_ylabel("density")
    ax[j].set_title(f"({'ab'[j]}) Polarisation fit, {name}"); ax[j].legend()
save(fig, "fig08_polarisation")
display(Markdown("**Table 11. Polarisation model and low-rank structure** (medians over links).")); display(pd.DataFrame(rows).set_index("frames").T)
""")

md(r"""
**6.2 Prediction.** Can the fingerprint at a held-out orientation be predicted from the others of
the same link? Methods: copy the nearest measured orientation; average the measured orientations;
interpolate linearly in angle; the polarisation fit; ridge regression trained on other links
(five folds by link). The reference that uses **no** measurement of the link at all is the
dataset-average profile.
""")

code(r"""
from sklearn.linear_model import Ridge
AI = {int(a): i for i, a in enumerate(ANG)}
def predict_task(d, ok, ctx, tgt, folds):
    A = d["amp"][ok].astype(float); X = A[:, [AI[a] for a in ctx]]; Y = A[:, AI[tgt]]; L = len(Y); out = {}
    out["copy nearest orientation"] = X[:, int(np.argmin(np.abs(np.array(ctx) - tgt)))]
    out["mean of measured orientations"] = X.mean(1)
    lo = max([a for a in ctx if a < tgt], default=None); hi = min([a for a in ctx if a > tgt], default=None)
    if lo is None or hi is None: o = sorted(ctx, key=lambda a: abs(a - tgt))[:2]; lo, hi = min(o), max(o)
    w = (hi - tgt) / (hi - lo); out["linear interpolation in angle"] = np.clip(w * A[:, AI[lo]] + (1 - w) * A[:, AI[hi]], 0, None)
    if len(ctx) >= 3:
        g = 10 ** (d["rssi"][ok][:, [AI[a] for a in ctx]].astype(float) / 10); g = g / g.mean(1, keepdims=True)
        Wc = (pol_basis([tgt]) @ np.linalg.pinv(pol_basis(ctx)))[0]; out["polarisation-model fit"] = np.sqrt(np.clip(np.einsum("k,lkt->lt", Wc, X ** 2 * g[:, :, None]), 1e-6, None))
    glob = np.zeros_like(Y); ridge = np.zeros_like(Y)
    for f in range(5):
        te, tr = folds == f, folds != f; glob[te] = Y[tr].mean(0)
        ridge[te] = np.clip(Ridge(alpha=10).fit(X[tr].reshape(tr.sum(), -1), Y[tr]).predict(X[te].reshape(te.sum(), -1)), 1e-6, None)
    out["ridge regression on the link's orientations"] = ridge; out["dataset-average profile (no link data)"] = glob
    perm = rng.permutation(L); perm = np.where(perm == np.arange(L), np.roll(perm, 1), perm)
    out["fingerprint of a different link"] = A[perm, AI[tgt]]
    return {m: sym_nmse(p, Y) for m, p in out.items()}

tasks = [((60, 120), 90, "interpolate"), ((30, 90), 60, "interpolate"), ((30, 60, 120, 150), 90, "interpolate"), ((30, 60, 90), 120, "extrapolate"), ((30, 60, 90, 120), 150, "extrapolate")]
foldsH = np.random.default_rng(SEED).permutation(okH.sum()) % 5
pred = {f"{'+'.join(map(str, c))}° → {t}°  ({kind})": predict_task(H, okH, c, t, foldsH) for c, t, kind in tasks}
tab = pd.DataFrame({task: {m: np.median(e) for m, e in r.items()} for task, r in pred.items()})
display(Markdown("**Table 12. Median error when predicting the fingerprint at a held-out orientation** (40 MHz frames; distance to the measured fingerprint; held-out links for the learned method).")); display(tab)

first = list(pred)[0]; order = ["dataset-average profile (no link data)", "ridge regression on the link's orientations", "mean of measured orientations", "linear interpolation in angle", "copy nearest orientation", "fingerprint of a different link"]
fig, ax = plt.subplots(figsize=(8.5, 3.4)); med = [np.median(pred[first][m]) for m in order]
ci = np.array([boot_ci(pred[first][m], np.median, 1000) for m in order]); y = np.arange(len(order))[::-1]
ax.barh(y, med, color=[("#8f8e88" if "no link data" in m or "different link" in m else COL[0]) for m in order], height=0.6)
ax.errorbar(med, y, xerr=errs(med, ci), fmt="none", ecolor=INK, capsize=3, lw=1)
ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel("median distance between predicted and measured fingerprint"); ax.set_title(f"Predicting 90° from 60° and 120° (40 MHz frames, {okH.sum()} links)")
save(fig, "fig09_prediction")
""")

md(r"""
**6.3 What does survive: average power.** Received power varies strongly across the orientations
of a link. The table reports, for several per-link statistics, the intraclass correlation across
orientations: the share of variance that belongs to the link, as opposed to the orientation. The
control shuffles links within each orientation.
""")

code(r"""
def icc(X):
    k2 = X.shape[1]; gm = X.mean(); msb = k2 * ((X.mean(1) - gm) ** 2).sum() / (len(X) - 1); msw = ((X - X.mean(1, keepdims=True)) ** 2).sum() / (len(X) * (k2 - 1))
    return (msb - msw) / (msb + (k2 - 1) * msw)
A = H["amp"][okH][:, CORE].astype(float); pw = A ** 2; rs = H["rssi"][okH][:, CORE].astype(float)
P = pdp_feat(H["cx"][okH][:, CORE], "HT40"); P = P / P.sum(-1, keepdims=True); N = P.shape[-1]
tap = (np.arange(N)[None, None, :] - P.argmax(-1)[..., None] + N // 2) % N - N // 2; mu = (P * tap).sum(-1)
stats = {"received power (dBm)": rs, "rms delay spread": np.sqrt((P * (tap - mu[..., None]) ** 2).sum(-1)), "share of power in the strongest delay tap": P.max(-1),
         "spectral flatness (std / mean of per-tone power)": pw.std(-1) / pw.mean(-1), "deepest notch (dB below mean)": 10 * np.log10(pw.min(-1) / pw.mean(-1))}
t13 = pd.DataFrame({name: {"intraclass correlation across orientations": icc(X), "control (links shuffled)": icc(np.stack([X[rng.permutation(len(X)), j] for j in range(5)], 1))} for name, X in stats.items()}).T
display(Markdown("**Table 13. Which link properties survive re-orientation?** (40 MHz frames; 1 = fully determined by the link, 0 = unrelated to the link).")); display(t13)

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
ax[0].hist(rs.max(1) - rs.min(1), np.arange(0, 16, 0.5), color=COL[0], edgecolor=SURF)
ax[0].set_xlabel("range of received power across the five orientations of a link (dB)"); ax[0].set_ylabel("links"); ax[0].set_title(f"(a) Power swing per link (median {np.median(rs.max(1) - rs.min(1)):.1f} dB)")
iu = np.triu_indices(5, 1); ax[1].scatter(rs[:, iu[0]].ravel(), rs[:, iu[1]].ravel(), s=4, color=COL[0], alpha=.25, lw=0)
lim = [rs.min() - 1, rs.max() + 1]; ax[1].plot(lim, lim, color=INK, lw=1, ls=":"); ax[1].set_xlim(lim); ax[1].set_ylim(lim)
ax[1].set_xlabel("received power at one orientation (dBm)"); ax[1].set_ylabel("at another orientation of the same link (dBm)")
ax[1].set_title(f"(b) Power at two orientations of a link (r = {np.corrcoef(rs[:, iu[0]].ravel(), rs[:, iu[1]].ravel())[0, 1]:.2f})")
save(fig, "fig10_power")
""")

md(r"""
**Reading Section 6.** The polarisation model explains no more for five orientations of one link
than for five fingerprints of unrelated links (Figure 8, Table 11); this rules out that model at
this spacing, not all structure at finer steps. Nothing that uses the link's own measurements
predicts a held-out orientation better than the dataset-average profile, and copying a measured
orientation is as bad as using another link (Figure 9, Table 12). The one property that carries
over is average received power, with an intraclass correlation of roughly 0.4; shape statistics
such as delay spread and notch depth do not (Table 13). That is why received power is the
observer's only useful cue in Section 5.

**A plausible mechanism.** A hinge-mounted antenna's radiating element moves as it tilts. If that
movement is a sizeable fraction of the 5.8 cm wavelength per step, each orientation samples a
different point of the indoor multipath field, alongside any change in polarisation and radiation
pattern. Table 5a is consistent with displacement mattering. The antenna geometry was not
measured, so this remains an explanation, not a demonstrated cause.
""")

# =============================================================================================
md(r"""
## 7. What re-orientation costs the link

Measured as received power only; throughput and packet delivery were not recorded.
""")

code(r"""
rs = H["rssi"][okH][:, CORE].astype(float); up = rs[:, 2]; best = rs.max(1)
rel = (rs - up[:, None])[:, [0, 1, 3, 4]].ravel()             # a non-upright orientation relative to upright
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
x = np.sort(rel); ax[0].plot(x, np.linspace(0, 1, len(x)), color=COL[0], lw=2)
for v in (-3, -6): ax[0].axvline(v, color=INK, ls=":", lw=1); ax[0].text(v + 0.15, 0.93, f"{v} dB", color=INK, fontsize=8)
ax[0].axvline(0, color=INK, lw=0.8); ax[0].set_xlabel("received power at a tilted orientation, relative to upright (dB)"); ax[0].set_ylabel("cumulative fraction of (link, orientation)")
ax[0].set_title("(a) Tilting away from upright")
gain = [np.mean([np.take_along_axis(rs, np.argsort(rng.random(rs.shape), 1)[:, :K], 1).max(1) - rs[np.arange(len(rs)), rng.integers(0, 5, len(rs))] for _ in range(200)]) for K in range(1, 6)]
ax[1].plot(range(1, 6), gain, marker="o", color=COL[0], lw=2); ax[1].set_xticks(range(1, 6))
ax[1].set_xlabel("orientations probed, best one kept"); ax[1].set_ylabel("mean gain over a single random orientation (dB)"); ax[1].set_title("(b) The other side: selection gain")
save(fig, "fig11_cost")
srt = np.sort(rs, 1)[:, ::-1]
t14 = pd.Series({"random orientation vs upright, mean": f"{(rs.mean(1) - up).mean():+.2f} dB", "share of orientations more than 3 dB below upright": pct(np.mean(rs - up[:, None] < -3)),
                 "share of orientations more than 6 dB below upright": pct(np.mean(rs - up[:, None] < -6)), "upright vs the link's best orientation, median": f"{np.median(up - best):+.2f} dB",
                 "random choice between the link's two best orientations vs upright, mean": f"{(srt[:, :2].mean(1) - up).mean():+.2f} dB"})
display(Markdown("**Table 14. Link cost of re-orientation** (40 MHz frames).")); display(t14.to_frame("value"))
""")

md(r"""
**Reading Figure 11 and Table 14.** A random orientation costs under half a decibel on average
against upright, but about one choice in five loses more than 3 dB. Upright is not special: the
best of the five orientations is typically about 2 dB better. An access point that restricts
itself to its two best orientations is, on average, better off than staying upright, at the price
of only two states.
""")

# =============================================================================================
md(r"""
## 8. Which environments does this represent?

The rate at which per-tone power decorrelates across frequency gives each link's delay spread.
The measured curve is compared with synthetic channels of known rms delay spread pushed through
the same tone layout and estimator. The reference values are those of the IEEE 802.11n channel
models: B 15 ns, C 30 ns, D 50 ns, E 100 ns.
""")

code(r"""
DF = 312.5e3; LAGS = np.arange(1, 25)
def power_corr(P, k):
    X = P / P.mean(-1, keepdims=True); Xc = X - X.mean(-1, keepdims=True); var = (Xc ** 2).mean((-1, -2)); out = np.empty((len(P), len(LAGS)))
    for i, lag in enumerate(LAGS):
        a = np.where(np.isin(k + lag, k))[0]; b = np.searchsorted(k, k[a] + lag); out[:, i] = (Xc[:, :, a] * Xc[:, :, b]).mean((-1, -2)) / var
    return out
def synth(tau, n, k):   # exponential delay profile, Rayleigh taps, five independent realisations per synthetic link
    dly = np.arange(0, max(10 * tau, 50e-9), 5e-9); p = np.exp(-dly / tau); p /= p.sum()
    g = (rng.standard_normal((n, 5, len(dly))) + 1j * rng.standard_normal((n, 5, len(dly)))) * np.sqrt(p / 2)
    return np.abs(g @ np.exp(-2j * np.pi * np.outer(dly, (k - 64) * DF))) ** 2

kH = H["k"].astype(int); CH = power_corr(H["amp"][okH][:, CORE].astype(float) ** 2, kH)
dense = np.geomspace(4e-9, 200e-9, 60); table = np.stack([power_corr(synth(t, 1200, kH), kH).mean(0) for t in dense])
tau_link = dense[((CH[:, None, :] - table[None]) ** 2).sum(-1).argmin(1)] * 1e9; tau_pooled = dense[((CH.mean(0)[None] - table) ** 2).sum(1).argmin()] * 1e9
tau_if_C = dense[((power_corr(synth(30e-9, len(CH), kH), kH)[:, None, :] - table[None]) ** 2).sum(-1).argmin(1)] * 1e9
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6)); f = LAGS * DF / 1e6
ax[0].plot(f, CH.mean(0), color=INK, marker="o", ms=3, lw=2, label="measured, mean over links"); ax[0].fill_between(f, np.percentile(CH, 25, 0), np.percentile(CH, 75, 0), color=INK, alpha=.12, lw=0)
for j, (nm, t) in enumerate([("15 ns (model B)", 15e-9), ("30 ns (model C)", 30e-9), ("50 ns (model D)", 50e-9), ("100 ns (model E)", 100e-9)]):
    ax[0].plot(f, power_corr(synth(t, 1200, kH), kH).mean(0), color=COL[j], lw=1.6, label=nm)
ax[0].set_xlabel("frequency separation (MHz)"); ax[0].set_ylabel("correlation of per-tone power"); ax[0].set_title("(a) Frequency correlation, 40 MHz frames"); ax[0].legend()
bins = np.linspace(0.6, 2.3, 36); ax[1].hist(np.log10(tau_link), bins, color=COL[0], alpha=.8, label="measured links")
ax[1].hist(np.log10(tau_if_C), bins, histtype="step", color=INK, lw=1.5, label="what the estimator returns if every link were 30 ns")
for v, nm in [(15, "B"), (30, "C"), (50, "D"), (100, "E")]: ax[1].axvline(np.log10(v), color=MUTED, ls=":", lw=1); ax[1].text(np.log10(v) + 0.01, ax[1].get_ylim()[1] * 0.92, nm, color=INK, fontsize=9)
ax[1].set_xlabel("log10 estimated rms delay spread (ns)"); ax[1].set_ylabel("links"); ax[1].set_title("(b) Per-link estimates"); ax[1].legend(loc="upper left")
save(fig, "fig12_delay_spread")
print(f"pooled rms delay spread: {tau_pooled:.0f} ns;  per-link 5th / 50th / 95th percentile: {np.percentile(tau_link, [5, 50, 95]).round(0)} ns")
""")

md(r"""
**Reading Figure 12.** The links form one population with an rms delay spread of roughly 26 ns,
close to model C (small office). The spread of per-link estimates is no wider than the estimator
itself produces for a single 30 ns population, so the data does not contain distinct model-B-like
or model-D-like groups. The results should be read as holding for small-office-like channels.
""")

# =============================================================================================
md(r"""
## 9. Static baseline

At 76 positions the antenna was held at one orientation for all five captures. These positions are
not part of the re-orientation analysis. They serve as a static baseline: how much does a link's
fingerprint change between separate captures, seconds apart, when nothing is moved?
""")

code(r"""
A_all = H["amp"][:, CORE].astype(float); t_all = H["t0"][:, CORE]; iu = np.triu_indices(5, 1)
base = STATIC & (H["n_raw"][:, CORE] >= 100).all(1)
d_static = sym_nmse(A_all[base][:, iu[0]], A_all[base][:, iu[1]]); gap_static = np.abs(t_all[base][:, iu[0]] - t_all[base][:, iu[1]])
rs_b = H["rssi"][base][:, CORE].astype(float)
rows = [{"comparison": "within one capture (two halves, about 1 s)", "pairs": int(withinH.size), "median distance": np.median(withinH), "95th percentile": np.percentile(withinH, 95)}]
for lo, hi in [(0, 9), (9, 15), (15, 21), (21, 30)]:
    m = (gap_static >= lo) & (gap_static < hi)
    rows.append({"comparison": f"static baseline, captures {lo}-{hi} s apart", "pairs": int(m.sum()), "median distance": np.median(d_static[m]), "95th percentile": np.percentile(d_static[m], 95)})
rows.append({"comparison": "antenna re-oriented by 30 degrees", "pairs": int(crossH[30].size), "median distance": np.median(crossH[30]), "95th percentile": np.percentile(crossH[30], 95)})
display(Markdown(f"**Table 15. Static baseline against re-orientation** (40 MHz frames, {int(base.sum())} static-antenna positions).")); display(pd.DataFrame(rows).set_index("comparison"))

fig, ax = plt.subplots(1, 2, figsize=(12, 3.5)); bins = np.linspace(-6, 0, 90)
for v, lab, c in [(withinH.ravel(), "within one capture", COL[2]), (d_static.ravel(), "static baseline, separate captures", COL[3]), (np.concatenate([x.ravel() for x in crossH.values()]), "antenna re-oriented", COL[1])]:
    ax[0].hist(np.log10(np.maximum(v, 1e-6)), bins, density=True, alpha=.65, color=c, label=lab)
ax[0].set_xlabel("log10 distance"); ax[0].set_ylabel("density"); ax[0].set_title("(a) Fingerprint change with and without re-orientation"); ax[0].legend()
swing_static = rs_b.max(1) - rs_b.min(1); rsr = H["rssi"][okH][:, CORE].astype(float); swing_rot = rsr.max(1) - rsr.min(1)
ax[1].hist(swing_rot, np.arange(0, 16, 0.5), color=COL[1], alpha=.8, label="antenna re-oriented"); ax[1].hist(swing_static, np.arange(0, 16, 0.5), color=COL[3], alpha=.9, label="static baseline")
ax[1].set_xlabel("range of received power across a position's five captures (dB)"); ax[1].set_ylabel("positions"); ax[1].set_title("(b) Received power across captures"); ax[1].legend()
save(fig, "fig13_static_baseline")
# identification on the static baseline: enrol four captures, probe the fifth
Tb = shape_matrix(H, base); Lb = Tb.shape[0]; Db = Tb.reshape(Lb * 5, Lb * 5)
hit = np.mean([identify(Db, 5, np.arange(Lb), a, [b for b in range(5) if b != a]).mean() for a in range(5)])
print(f"static baseline: a link is re-identified from a separate capture {pct(hit)} of the time among {Lb} candidates")
print(f"median power range across captures: static {np.median(swing_static):.2f} dB;  re-oriented {np.median(swing_rot):.1f} dB")
""")

md(r"""
**Reading Table 15 and Figure 13.** With the antenna untouched, fingerprints from separate captures
6 to 25 s apart differ by about 0.0003, a few times the within-capture level and roughly a
thousand times less than after a 30° re-orientation; received power stays within a fraction of a
decibel; and a link is re-identified from a separate capture essentially always. The changes
reported in Sections 3 to 5 are therefore due to re-orientation, not to the passage of time or to
taking a new capture.
""")

# =============================================================================================
md(r"""
## 10. Related work

**CSI changes with device orientation.** Chan et al. [1] rotate a single-antenna CSI detector by
±45° at seven reference points and use the change to detect tampering; they remark that waveforms
do not transfer across orientation but train at one orientation only and do not test recognition
among candidates. Anti-spoofing with rotational CSI [2] mounts an access-point antenna on a servo
and compares CSI at *corresponding* antenna angles to decide whether two packets come from the same
location. Neither asks what happens at an orientation that was not enrolled.

**Antenna-domain protection against CSI inference.** Secur-Fi [3] switches the transmission among
four antennas on a secret schedule so that a through-wall eavesdropper cannot sense people, while
an authorised receiver undoes the switching. Wang and Yang [4] shape the radiation pattern of an
antenna array to mislead signal-strength localisation (simulation). Reconfigurable or rotating
antennas have been used to randomise the channel for secret-key generation [5, 6]; these designs
assume that antenna states give independent channels and do not measure it.

**Signal- and environment-domain obfuscation.** Transmit-side waveform randomisation hides a
person's position from a hidden receiver [7] or a device's position from time-of-flight
localisation [8]; a multi-antenna receiver can undo such obfuscation because it is common to all
receive antennas [9]. IRShield [10] randomises a reflecting surface next to the router to hide
human motion.

**Mechanical antennas for performance.** Re-orienting an access point or its antennas improves
throughput [11] and can be automated [12]; rotatable-antenna models treat the effect as a change
in directional gain and polarisation at a fixed position [13].

| | Secur-Fi [3] | This study |
|---|---|---|
| What is protected | People in the room: tracking, activity, breathing | The link's own fingerprint, and so the device's position |
| Mechanism | Electronic switching among four separate antennas | Re-orientation of one stock antenna |
| Legitimate receiver | Needs the secret schedule | Unchanged |
| Observer assumed | Multi-antenna, through a wall | Single antenna |
| Evidence that antenna states differ | Example traces | 408 links, with tests of whether one state predicts another |
| Nature of the work | A built system | Measurements from recorded captures |

**What is new here.** Not that CSI changes with orientation [1, 2], and not the idea of changing
the transmit antenna to frustrate CSI inference [3]. New are the held-out-orientation protocol; the
scale; the result that cross-orientation distance equals cross-link distance; the two security
consequences quantified (Sections 4 and 5), including against matchers trained for rotation
invariance; and the evidence that neither a physical model nor a learned predictor recovers one
orientation from others (Section 6), which is the independence that antenna-randomisation schemes
[5, 6] take for granted.

<small>

[1] P. Y. Chan, A. I-C. Lai, P.-Y. Wu, R.-B. Wu, "Physical Tampering Detection Using Single COTS Wi-Fi Endpoint," *Sensors* 21(16), 2021.
[2] A. Mukherjee, T. Moody, M. Strawn, M. Osti, "Anti-Spoofing for Single-Antenna Devices using Rotational Channel State Information," *ICWMC*, 2023.
[3] X. Meng, J. Zhou, X. Liu, X. Tong, W. Qu, J. Wang, "Secur-Fi: A Secure Wireless Sensing System Based on Commercial Wi-Fi Devices," *IEEE INFOCOM*, 2023.
[4] T. Wang, Y. Yang, "Location Privacy Protection from RSS Localization System Using Antenna Pattern Synthesis," *IEEE INFOCOM*, 2011.
[5] Y. Pan et al., "Man-in-the-Middle Attack Resistant Secret Key Generation via Channel Randomization," arXiv:2106.02731.
[6] "Demo: iJam with Channel Randomization," arXiv:2007.03201.
[7] M. Cominelli et al., "IEEE 802.11 CSI Randomization to Preserve Location Privacy: An Empirical Evaluation in Different Scenarios," *Computer Networks*, 2021.
[8] J. Jiang et al., "WiCloak: Protect Location Privacy of WiFi Devices," *ACM/IEEE IPSN*, 2024.
[9] P. Stephan, F. Euchner, S. ten Brink, "CSI Obfuscation: Single-Antenna Transmitters Can Not Hide from Adversarial Multi-Antenna Radio Localization Systems," *IEEE WSA*, 2025.
[10] P. Staat et al., "IRShield: A Countermeasure Against Adversarial Physical-Layer Wireless Sensing," *IEEE S&P*, 2022.
[11] Y. Jian, S. Lall, R. Sivakumar, "Poster: Twirl: On the Benefits of Adapting Orientation of a WiFi Access-Point," *ACM MobiSys*, 2017.
[12] A. Taya, Y. Nishiyama, K. Sezaki, "A Mechanical Wi-Fi Antenna Device for Automatic Orientation Tuning with Bayesian Optimization," *IEEE CCNC*, 2026.
[13] "Rotatable Antenna-Empowered Wireless Networks: A Tutorial," arXiv:2603.25559.

</small>

*Reference details for [5], [6] and [13] are incomplete and need checking before submission.*
""")

md(r"""
## 11. Limits

1. **Five to seven orientations at 30° spacing.** The angular width over which a fingerprint
   survives is unresolved. An observer who has already enrolled an orientation recognises it, so
   the result is conditional on the probe orientation being new.
2. **One single-antenna observer.** Angle-of-arrival and array observers are untested, and a hinge
   tilt barely changes the arrival angle.
3. **One access point; candidates are receiver positions.** Device (radiometric) fingerprints and
   address-level unlinkability are not addressed.
4. **One environment type**, close to 802.11n model C. Near-flat channels may behave differently.
5. **No repeat visits to an orientation.** Stability is shown over seconds within a capture and,
   for the static baseline, over tens of seconds; not over hours or days, and not for a
   servo returning to an earlier orientation.
6. **Cost is measured as received power only.**
7. **Amplitude scale is uncalibrated**; received power is reported in whole decibels per packet.
8. **Recorded data only.** No system was built and no human-activity sensing was evaluated.
""")

# =============================================================================================
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
ipynb = os.path.join(HERE, "paper_narrative.ipynb")
ep = ExecutePreprocessor(timeout=3600, kernel_name="python3")
ep.preprocess(nb, {"metadata": {"path": HERE}})
nbf.write(nb, ipynb)
html, _ = HTMLExporter(template_name="lab").from_notebook_node(nb)
open(os.path.join(HERE, "paper_narrative.html"), "w", encoding="utf-8").write(html)
# a reading version without the code cells
ex = HTMLExporter(template_name="lab"); ex.exclude_input = True
html2, _ = ex.from_notebook_node(nb)
open(os.path.join(HERE, "paper_narrative_no_code.html"), "w", encoding="utf-8").write(html2)
print("written", ipynb)
