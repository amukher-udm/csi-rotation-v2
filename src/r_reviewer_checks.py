"""Additional analyses requested in review, on the locked test bed.

R1  Harder "unchanged" baseline: verifier and identification on the static-antenna positions,
    using separate captures 6-25 s apart instead of two halves of one capture.
R2  Common-profile removal and whitening: do same-link/new-orientation and different-link
    distances still coincide once the profile shared by all links is taken out?
R3  Reference level: distance between unrelated simulated channels (802.11n TGn models B, C, D,
    and an exponential profile at the measured delay spread) on the same tone layout and metric.
R4  Interpolation control: interpolate between fingerprints of two unrelated links.
R5  Filter report: links dropped by the 100-packet rule, their received power, delay spread.
R6  Capture order and elapsed time: bound from the static baseline.
R7  How many transmit chains were active? What the capture headers can and cannot say, and
    two indirect tests on the data.

Writes results/R_reviewer_checks.json and figures/R_reviewer_checks.png."""
import os, sys, json
import numpy as np, pandas as pd, h5py
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, ANG, CORE, MIN_PK, STATIC

rng = np.random.default_rng(SEED)
out = {}
DF = 312.5e3
IU = np.triu_indices(5, 1)
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e7e6e1"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 9, "axes.edgecolor": "#c9c8c2",
                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 10, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8})


def med_ci(per_link, n=1000):
    per_link = np.asarray(per_link, float); L = len(per_link)
    b = [np.median(per_link[rng.integers(0, L, L)]) for _ in range(n)]
    return dict(median=float(np.median(per_link)), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], n_links=int(L))


def eer(g, i):
    ts = np.quantile(np.r_[g, i], np.linspace(0, 1, 4001))
    frr = np.array([np.mean(g >= t) for t in ts]); far = np.array([np.mean(i < t) for t in ts])
    j = np.argmin(np.abs(frr - far)); return float((frr[j] + far[j]) / 2)


def shape_T(A):
    """(L, A, T) amplitudes -> (L, A, L, A) distances 1 - cos^2."""
    L, na = A.shape[:2]; a = A.reshape(L * na, -1); a = a / np.linalg.norm(a, axis=1, keepdims=True)
    return (1 - (a @ a.T) ** 2).reshape(L, na, L, na)


def corr_T(X):
    """(L, A, F) signed features -> (L, A, L, A) distances 1 - cos (sign matters after mean removal)."""
    L, na = X.shape[:2]; x = X.reshape(L * na, -1); x = x / np.linalg.norm(x, axis=1, keepdims=True)
    return (1 - x @ x.T).reshape(L, na, L, na)


def identify(T, links, probe, enrolled):
    S = np.min(np.stack([T[np.ix_(links, [b], links, [probe])][:, 0, :, 0] for b in enrolled]), 0)
    S = S + 1e-12 * np.random.default_rng(1).standard_normal(S.shape)
    return (S < np.diag(S)[None, :]).sum(0) == 0


def top1(T, G, reps=40):
    L, na = T.shape[:2]; hits = np.zeros(L); tries = np.zeros(L)
    for _ in range(reps):
        links = rng.choice(L, min(G, L), replace=False)
        for a in range(na):
            hits[links] += identify(T, links, a, [b for b in range(na) if b != a]); tries[links] += 1
    p = hits / np.maximum(tries, 1); bs = [np.mean(p[rng.integers(0, L, L)]) for _ in range(1000)]
    return dict(top1=float(hits.sum() / tries.sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], candidates=int(min(G, L)))


def pops(T):
    """same-link/other-orientation distances (L, 10) and different-link/same-orientation (L, 5*30)."""
    L = T.shape[0]; ar = np.arange(L)
    same = np.stack([T[ar, i, ar, j] for i, j in zip(*IU)], 1)
    partner = rng.integers(0, L - 1, (L, 30)); partner += partner >= ar[:, None]
    diff = np.stack([T[ar[:, None], a, partner, a] for a in range(5)], 2).reshape(L, -1)
    return same, diff


def auc(same, diff):
    return float(roc_auc_score(np.r_[np.ones(same.size), np.zeros(diff.size)], -np.r_[same.ravel(), diff.ravel()]))


H, B = load("HT40"), load("20MHZ")
okH = (H["n"][:, CORE] >= MIN_PK).all(1) & ~STATIC
okB = (B["n"][:, CORE] >= MIN_PK).all(1) & ~STATIC
stH = (H["n"][:, CORE] >= MIN_PK).all(1) & STATIC
stB = (B["n"][:, CORE] >= MIN_PK).all(1) & STATIC
AH = H["amp"][okH][:, CORE].astype(float); AB = B["amp"][okB][:, CORE].astype(float)
TH = shape_T(AH); TB = shape_T(AB)
sameH, diffH = pops(TH); sameB, diffB = pops(TB)
fig, axes = plt.subplots(2, 3, figsize=(16, 8.4))

# ================================================================ R1 harder unchanged baseline
r1 = {}
for name, d, st, ok, T, same_ro, diff_ro in [("HT40", H, stH, okH, TH, sameH, diffH), ("20MHZ", B, stB, okB, TB, sameB, diffB)]:
    As = d["amp"][st][:, CORE].astype(float); Ts = shape_T(As); Ls = len(As); ar = np.arange(Ls)
    gen = np.stack([Ts[ar, i, ar, j] for i, j in zip(*IU)], 1)                       # same link, separate captures, antenna untouched
    partner = rng.integers(0, Ls - 1, (Ls, 30)); partner += partner >= ar[:, None]
    imp_static = np.stack([Ts[ar[:, None], a, partner, a] for a in range(5)], 2).reshape(Ls, -1)   # different static link
    t0 = d["t0"][st][:, CORE]; gap = np.abs(t0[:, IU[0]] - t0[:, IU[1]])
    split = sym_nmse(d["ampT1"][ok][:, CORE].astype(float), d["ampT2"][ok][:, CORE].astype(float))
    e = dict(n_static_links=int(Ls), separate_capture_gap_s=dict(min=float(gap.min()), median=float(np.median(gap)), max=float(gap.max())),
             distance_split_half_same_capture=dict(median=float(np.median(split)), p95=float(np.percentile(split, 95)), p99=float(np.percentile(split, 99))),
             distance_separate_captures_static=dict(median=float(np.median(gen)), p95=float(np.percentile(gen, 95)), p99=float(np.percentile(gen, 99)), max=float(gen.max())),
             distance_new_orientation=dict(median=float(np.median(same_ro)), p05=float(np.percentile(same_ro, 5))),
             eer_unchanged_split_half=eer(split.ravel(), diff_ro.ravel()),
             eer_unchanged_separate_captures=eer(gen.ravel(), imp_static.ravel()),
             eer_unchanged_separate_captures_vs_impostors_from_main_set=eer(gen.ravel(), diff_ro.ravel()),
             eer_new_orientation=eer(same_ro.ravel(), diff_ro.ravel()))
    # identification among the static links: enrol four captures / one capture, probe another capture
    links = np.arange(Ls)
    e["identification_static_enrol4"] = float(np.mean([identify(Ts, links, a, [b for b in range(5) if b != a]).mean() for a in range(5)]))
    e["identification_static_enrol1"] = float(np.mean([identify(Ts, links, a, [b]).mean() for a in range(5) for b in range(5) if a != b]))
    e["identification_static_enrol1_farthest_capture_only"] = float(np.mean([identify(Ts, links, 0, [4]).mean(), identify(Ts, links, 4, [0]).mean()]))
    e["identification_new_orientation_same_gallery_size"] = top1(T, Ls)
    # verifier at a threshold set on separate-capture genuine pairs (accept 99 %)
    thr = float(np.percentile(gen, 99))
    e["threshold_accepting_99pct_separate_capture_genuine"] = dict(threshold=thr, genuine_new_orientation_accepted=float(np.mean(same_ro < thr)), impostor_accepted=float(np.mean(diff_ro < thr)))
    r1[name] = e
    if name == "HT40":
        ax = axes[0, 0]; bins = np.linspace(-6, 0, 90)
        for v, lab, c in [(split.ravel(), "unchanged: two halves of one capture", COL[2]), (gen.ravel(), "unchanged: separate captures 6-25 s apart", COL[3]),
                          (same_ro.ravel(), "new orientation", COL[1]), (diff_ro.ravel(), "different link", COL[0])]:
            ax.hist(np.log10(np.maximum(v, 1e-6)), bins, density=True, alpha=.6, color=c, label=lab)
        ax.set_xlabel("log10 distance"); ax.set_ylabel("density"); ax.set_title("R1  Harder unchanged baseline (40 MHz frames)"); ax.legend()
out["R1_harder_unchanged_baseline"] = r1

# ================================================================ R2 common-profile removal / whitening
r2 = {}
for name, A, T0, same0, diff0, G in [("HT40", AH, TH, sameH, diffH, 81), ("20MHZ", AB, TB, sameB, diffB, 83)]:
    L = len(A); folds = np.random.default_rng(SEED).permutation(L) % 5
    feats = {"mean_removed": np.zeros_like(A), "mean_divided_log": np.zeros_like(A), "whitened": None}
    k_keep = 40 if A.shape[-1] > 60 else 25
    W = np.zeros(A.shape[:2] + (k_keep,))
    for f in range(5):
        te, tr = folds == f, folds != f
        m = A[tr].reshape(-1, A.shape[-1]).mean(0)                                    # profile common to all training links
        feats["mean_removed"][te] = A[te] - m
        lg = np.log(A[te] / m); feats["mean_divided_log"][te] = lg - lg.mean(-1, keepdims=True)
        R = (A[tr] - m).reshape(-1, A.shape[-1]); U, S, Vt = np.linalg.svd(R - R.mean(0), full_matrices=False)
        P = Vt[:k_keep].T / (S[:k_keep] / np.sqrt(len(R) - 1))                        # PCA whitening on training links
        W[te] = (A[te] - m) @ P
    feats["whitened"] = W
    res = {"original_1_minus_cos2": dict(same_link_new_orientation=med_ci(np.median(same0, 1)), different_link=med_ci(np.median(diff0, 1)),
                                         auc=auc(same0, diff0), share_same_below_diff_median=float(np.mean(same0 < np.median(diff0))), identification=top1(T0, G, reps=20))}
    for fn, X in feats.items():
        T = corr_T(X); s_, d_ = pops(T)
        res[fn] = dict(same_link_new_orientation=med_ci(np.median(s_, 1)), different_link=med_ci(np.median(d_, 1)), auc=auc(s_, d_),
                       share_same_below_diff_median=float(np.mean(s_ < np.median(d_))), identification=top1(T, G, reps=20),
                       quartiles_same=np.percentile(s_, [25, 50, 75]).tolist(), quartiles_diff=np.percentile(d_, [25, 50, 75]).tolist())
        if name == "HT40" and fn == "whitened":
            ax = axes[0, 1]; bins = np.linspace(0, 2, 70)
            ax.hist(s_.ravel(), bins, density=True, alpha=.6, color=COL[1], label="same link, other orientation")
            ax.hist(d_.ravel(), bins, density=True, alpha=.6, color=COL[0], label="different link, same orientation")
            ax.set_xlabel("distance after removing the common profile and whitening (1 - cosine)"); ax.set_ylabel("density")
            ax.set_title("R2  Distances after whitening (40 MHz frames)"); ax.legend()
    # share of fingerprint energy carried by the common profile
    m_all = A.reshape(-1, A.shape[-1]).mean(0)
    res["common_profile_energy_share"] = float(np.mean((A.reshape(-1, A.shape[-1]) @ m_all) ** 2 / ((A.reshape(-1, A.shape[-1]) ** 2).sum(1) * (m_all ** 2).sum())))
    r2[name] = res
out["R2_common_profile_removed"] = r2

# ================================================================ R3 reference level from simulated channels
TGN = {  # tap delays (ns) and powers (dB), IEEE 802.11 TGn channel models (non-line-of-sight profiles)
    "B_15ns": ([0, 10, 20, 30, 40, 20, 30, 40, 50, 60, 70, 80],
               [0, -5.4, -10.8, -16.2, -21.7, -3.2, -6.3, -9.4, -12.5, -15.6, -18.7, -21.8]),
    "C_30ns": ([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 60, 70, 80, 90, 110, 140, 170, 200],
               [0, -2.1, -4.3, -6.5, -8.6, -10.8, -13.0, -15.2, -17.3, -19.5, -5.0, -7.2, -9.3, -11.5, -13.7, -15.8, -18.0, -20.2]),
    "D_50ns": ([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 110, 140, 170, 200, 240, 290, 110, 140, 170, 200, 240, 290, 340, 240, 290, 340, 390],
               [0, -0.9, -1.7, -2.6, -3.5, -4.3, -5.2, -6.1, -6.9, -7.8, -9.0, -11.1, -13.7, -16.3, -19.3, -23.2,
                -6.6, -9.5, -12.1, -14.7, -17.4, -21.9, -25.5, -18.8, -23.2, -25.2, -26.7]),
}


def rms_delay(dly, p):
    p = p / p.sum(); mu = (p * dly).sum(); return float(np.sqrt((p * (dly - mu) ** 2).sum()))


def sim_distance(dly_ns, p_db, k, n=6000):
    dly = np.asarray(dly_ns, float) * 1e-9; p = 10 ** (np.asarray(p_db, float) / 10); p = p / p.sum()
    g = (rng.standard_normal((2 * n, len(dly))) + 1j * rng.standard_normal((2 * n, len(dly)))) * np.sqrt(p / 2)
    Hh = np.abs(g @ np.exp(-2j * np.pi * np.outer(dly, (k - 64) * DF)))
    return sym_nmse(Hh[:n], Hh[n:])


r3 = {"tap_table_check_rms_delay_ns": {m: rms_delay(np.asarray(t[0], float), 10 ** (np.asarray(t[1], float) / 10)) for m, t in TGN.items()}}
kH, kB = H["k"], B["k"]
for name, k, meas in [("HT40", kH, diffH), ("20MHZ", kB, diffB)]:
    e = {"measured_different_link": dict(median=float(np.median(meas)), quartiles=np.percentile(meas, [25, 50, 75]).tolist())}
    for m, (dl, pd_) in TGN.items():
        v = sim_distance(dl, pd_, k); e[f"simulated_{m}"] = dict(median=float(np.median(v)), quartiles=np.percentile(v, [25, 50, 75]).tolist())
    dl = np.arange(0, 300, 5.0); v = sim_distance(dl, 10 * np.log10(np.exp(-dl / 26.0)), k)
    e["simulated_exponential_26ns"] = dict(median=float(np.median(v)), quartiles=np.percentile(v, [25, 50, 75]).tolist())
    r3[name] = e
    if name == "HT40":
        ax = axes[0, 2]; bins = np.linspace(0, 0.8, 60)
        ax.hist(meas.ravel(), bins, density=True, alpha=.55, color=COL[0], label="measured: different link")
        ax.hist(sameH.ravel(), bins, density=True, alpha=.55, color=COL[1], label="measured: same link, other orientation")
        for j, m in enumerate(["B_15ns", "C_30ns", "D_50ns"]):
            v = sim_distance(*TGN[m], k); hh, ee = np.histogram(v, bins, density=True)
            ax.plot((ee[1:] + ee[:-1]) / 2, hh, color=[COL[2], INK, COL[4]][j], lw=1.8, label=f"simulated unrelated channels, model {m[0]} ({m[2:4]} ns)")
        ax.set_xlabel("distance (1 - cos^2)"); ax.set_ylabel("density"); ax.set_title("R3  Reference: unrelated simulated channels (40 MHz layout)"); ax.legend()
out["R3_reference_level"] = r3

# ================================================================ R4 interpolation control
r4 = {}
AI = {30: 0, 60: 1, 90: 2, 120: 3, 150: 4}
for name, A in [("HT40", AH), ("20MHZ", AB)]:
    L = len(A); res = {}
    for lo, tgt, hi in [(60, 90, 120), (30, 60, 90), (90, 120, 150), (30, 90, 150)]:
        w = (hi - tgt) / (hi - lo); Y = A[:, AI[tgt]]
        p1 = rng.permutation(L); p1 = np.where(p1 == np.arange(L), np.roll(p1, 1), p1)
        p2 = rng.permutation(L); p2 = np.where((p2 == np.arange(L)) | (p2 == p1), np.roll(p2, 2), p2)
        e = {"same_link_interpolation": w * A[:, AI[lo]] + (1 - w) * A[:, AI[hi]],
             "two_orientations_of_one_unrelated_link": w * A[p1, AI[lo]] + (1 - w) * A[p1, AI[hi]],
             "two_unrelated_links": w * A[p1, AI[lo]] + (1 - w) * A[p2, AI[hi]],
             "single_unrelated_fingerprint": A[p1, AI[tgt]],
             "same_link_single_neighbour": A[:, AI[lo]]}
        res[f"{lo}+{hi}->{tgt}"] = {m: med_ci(sym_nmse(p, Y), 500) for m, p in e.items()}
    r4[name] = res
out["R4_interpolation_control"] = r4

# ================================================================ R5 filter report
r5 = {}
nraw = H["n_raw"][:, CORE]; rot = ~STATIC
kept = rot & (nraw >= 100).all(1); dropped = rot & ~(nraw >= 100).all(1)
rs = H["rssi"][:, CORE].astype(float)
rsB = B["rssi"][:, CORE].astype(float)
r5["positions_with_antenna_reoriented"] = int(rot.sum()); r5["kept"] = int(kept.sum()); r5["dropped_by_100_packet_rule"] = int(dropped.sum())
r5["dropped_ids"] = (np.where(dropped)[0] + 1).tolist()
r5["dropped_min_packets"] = nraw[dropped].min(1).tolist()
r5["dropped_orientation_files_below_100"] = int((nraw[dropped] < 100).sum())
r5["kept_rssi_dbm_quartiles_40MHz"] = np.round(np.nanpercentile(np.nanmean(rs[kept], 1), [25, 50, 75]), 1).tolist()
# dropped links often lack 40 MHz frames, so compare on beacon power, which nearly every link has
r5["kept_beacon_rssi_dbm_quartiles"] = np.round(np.nanpercentile(np.nanmean(rsB[kept], 1), [25, 50, 75]), 1).tolist()
r5["dropped_beacon_rssi_dbm_quartiles"] = np.round(np.nanpercentile(np.nanmean(rsB[dropped], 1), [25, 50, 75]), 1).tolist()
r5["dropped_beacon_rssi_dbm_each"] = np.round(np.nanmean(rsB[dropped], 1), 1).tolist()
man = pd.read_csv(os.path.join(RESULTS, "manifest.csv"))
md_ = man[man.location.isin(np.where(dropped)[0] + 1) & man.angle.isin([30, 60, 90, 120, 150])]
mk_ = man[man.location.isin(np.where(kept)[0] + 1) & man.angle.isin([30, 60, 90, 120, 150])]
r5["capture_duration_s_median"] = dict(kept=float(mk_.duration_s.median()), dropped=float(md_.duration_s.median()))
r5["share_of_packets_that_are_40MHz_data_median"] = dict(kept=float((mk_.n_HT40_fc / mk_.n_csi).median()), dropped=float((md_.n_HT40_fc / md_.n_csi).median()))
r5["dropped_files_with_zero_40MHz_frames"] = int((md_.n_HT40_fc == 0).sum())
# per-link delay spread (power-correlation estimator calibrated on exponential profiles; see q_delay_spread.py)
LAGS = np.arange(1, 25)
def power_corr(P, k):
    k = k.astype(int); X = P / P.mean(-1, keepdims=True); Xc = X - X.mean(-1, keepdims=True); var = (Xc ** 2).mean((-1, -2)); o = np.empty((len(P), len(LAGS)))
    for i, lag in enumerate(LAGS):
        a = np.where(np.isin(k + lag, k))[0]; b = np.searchsorted(k, k[a] + lag); o[:, i] = (Xc[:, :, a] * Xc[:, :, b]).mean((-1, -2)) / var
    return o
def synth(tau, n, k):
    dly = np.arange(0, max(10 * tau, 50e-9), 5e-9); p = np.exp(-dly / tau); p /= p.sum()
    g = (rng.standard_normal((n, 5, len(dly))) + 1j * rng.standard_normal((n, 5, len(dly)))) * np.sqrt(p / 2)
    return np.abs(g @ np.exp(-2j * np.pi * np.outer(dly, (k - 64) * DF))) ** 2
dense = np.geomspace(4e-9, 200e-9, 60); table = np.stack([power_corr(synth(t, 1200, kH), kH).mean(0) for t in dense])
tau = dense[((power_corr(AH ** 2, kH)[:, None, :] - table[None]) ** 2).sum(-1).argmin(1)] * 1e9
tau_one = dense[((power_corr(synth(26e-9, len(AH), kH), kH)[:, None, :] - table[None]) ** 2).sum(-1).argmin(1)] * 1e9
r5["per_link_rms_delay_spread_ns_percentiles_5_25_50_75_95"] = np.round(np.percentile(tau, [5, 25, 50, 75, 95]), 1).tolist()
r5["estimator_output_for_a_single_26ns_population_percentiles_5_25_50_75_95"] = np.round(np.percentile(tau_one, [5, 25, 50, 75, 95]), 1).tolist()
r5["per_link_rms_delay_spread_histogram_ns"] = {f"{lo}-{hi}": int(((tau >= lo) & (tau < hi)).sum()) for lo, hi in [(0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 50), (50, 75), (75, 300)]}
out["R5_filter_report"] = r5
ax = axes[1, 0]; bins = np.linspace(0.6, 2.2, 34)
ax.hist(np.log10(tau), bins, color=COL[0], alpha=.8, label="measured links (40 MHz frames)")
ax.hist(np.log10(tau_one), bins, histtype="step", color=INK, lw=1.5, label="estimator output if every link were 26 ns")
for v, nm in [(15, "B"), (30, "C"), (50, "D")]:
    ax.axvline(np.log10(v), color=MUTED, ls=":", lw=1); ax.text(np.log10(v) + 0.01, ax.get_ylim()[1] * 0.93, nm, color=INK)
ax.set_xlabel("log10 per-link rms delay spread estimate (ns)"); ax.set_ylabel("links"); ax.set_title("R5  Per-link delay spread"); ax.legend(loc="upper left")

# ================================================================ R6 capture order / elapsed time
r6 = {}
As = H["amp"][stH][:, CORE].astype(float); t0s = H["t0"][stH][:, CORE]
ds = sym_nmse(As[:, IU[0]], As[:, IU[1]]); gs = np.abs(t0s[:, IU[0]] - t0s[:, IU[1]])
sl = np.polyfit(gs.ravel(), ds.ravel(), 1)
r6["static_distance_vs_gap"] = [dict(gap_s=f"{lo}-{hi}", pairs=int(m.sum()), median=float(np.median(ds[m])), p95=float(np.percentile(ds[m], 95)))
                                for lo, hi in [(0, 9), (9, 15), (15, 21), (21, 30)] for m in [(gs >= lo) & (gs < hi)]]
r6["static_linear_trend_distance_per_second"] = float(sl[0]); r6["static_trend_extrapolated_to_30s"] = float(np.polyval(sl, 30))
r6["static_p99_any_gap"] = float(np.percentile(ds, 99)); r6["static_max"] = float(ds.max())
t0r = H["t0"][okH][:, CORE]; dr = sym_nmse(AH[:, IU[0]], AH[:, IU[1]]); gr = np.abs(t0r[:, IU[0]] - t0r[:, IU[1]]); sep = (ANG[CORE][IU[1]] - ANG[CORE][IU[0]])[None, :] + 0 * dr
r6["reoriented_median_distance"] = float(np.median(dr))
r6["elapsed_time_share_of_effect_upper_bound"] = float(np.percentile(ds, 99) / np.median(dr))
r6["reoriented_distance_vs_gap"] = [dict(gap_s=f"{lo}-{hi}", pairs=int(m.sum()), median=float(np.median(dr[m]))) for lo, hi in [(0, 9), (9, 15), (15, 21), (21, 30), (30, 600)] for m in [(gr >= lo) & (gr < hi)]]
# regression of distance on separation and on time gap jointly (they are largely collinear by design)
Xr = np.c_[np.ones(dr.size), sep.ravel() / 30.0, gr.ravel() / 6.0]; beta = np.linalg.lstsq(Xr, dr.ravel(), rcond=None)[0]
r6["joint_regression_distance_per_30deg_and_per_6s"] = dict(intercept=float(beta[0]), per_30_degrees=float(beta[1]), per_6_seconds=float(beta[2]))
# links captured out of the usual increasing-orientation order: same separation, different order
order = np.argsort(t0r, 1); usual = (order == np.arange(5)).all(1)
r6["links_captured_in_increasing_orientation_order"] = int(usual.sum()); r6["links_captured_in_another_order"] = int((~usual).sum())
r6["median_distance_adjacent_orientations"] = dict(usual_order=float(np.median(np.concatenate([sym_nmse(AH[usual, i], AH[usual, i + 1]) for i in range(4)]))),
                                                   other_order=float(np.median(np.concatenate([sym_nmse(AH[~usual, i], AH[~usual, i + 1]) for i in range(4)]))) if (~usual).any() else None)
# does position in the capture sequence matter? first-captured vs last-captured orientation, drift inside a capture
dT = sym_nmse(H["ampT1"][okH][:, CORE].astype(float), H["ampT2"][okH][:, CORE].astype(float))
r6["within_capture_drift_by_orientation"] = {str(int(ANG[CORE[a]])): float(np.median(dT[:, a])) for a in range(5)}
out["R6_capture_order_and_time"] = r6
ax = axes[1, 1]
ax.scatter(gs.ravel(), ds.ravel(), s=6, color=COL[3], alpha=.5, lw=0, label="static baseline (antenna untouched)")
ax.scatter(gr.ravel()[::4], dr.ravel()[::4], s=4, color=COL[1], alpha=.3, lw=0, label="antenna re-oriented")
ax.set_yscale("log"); ax.set_xlim(0, 60); ax.set_xlabel("time between the two captures (s)"); ax.set_ylabel("distance"); ax.set_title("R6  Elapsed time does not explain the effect"); ax.legend(loc="center right")

# ================================================================ R7 transmit chains
r7 = {}
h5 = h5py.File(CACHE_H5, "r")
man_all = pd.read_csv(os.path.join(RESULTS, "manifest.csv"))
cs = {}
for s in man_all.core_ss:
    for k_, v in json.loads(s).items(): cs[k_] = cs.get(k_, 0) + v
r7["csi_header_core_and_stream_counts"] = cs
r7["what_the_capture_contains"] = ("Each record is the receiver chip's UDP report: RSSI, frame-control byte, source MAC, sequence number, receive core, "
                                   "spatial-stream index, chanspec, chip id and the CSI. There is no radiotap header and no copy of the 802.11 frame, "
                                   "so the MCS index, number of spatial streams and transmit-chain mask of the AP's frames are not recorded.")
r7["stream_index_note"] = "All 2.63 M reports carry receive core 0 and spatial-stream index 0. The extractor was configured to report one core and one stream, so this shows what was reported, not how many chains transmitted."
# indirect test (a): received power of 40 MHz data frames against beacons, per link and orientation
both = okH & (B["n"][:, CORE] >= MIN_PK).all(1)
ph = H["rssi"][both][:, CORE].astype(float); pb = B["rssi"][both][:, CORE].astype(float)
dh = ph - ph.mean(1, keepdims=True); db = pb - pb.mean(1, keepdims=True)
slope = float((dh * db).sum() / (db * db).sum()); r_ = float(np.corrcoef(dh.ravel(), db.ravel())[0, 1])
# slope bootstrap over links; and the attenuation expected from beacon RSSI noise alone (integer dB averaged over ~21 packets)
bs = []
for _ in range(1000):
    ix = rng.integers(0, len(dh), len(dh)); bs.append((dh[ix] * db[ix]).sum() / (db[ix] * db[ix]).sum())
nb = B["n"][both][:, CORE]; sdb = B["rssi_sd"][both][:, CORE].astype(float); noise_var = np.nanmean(sdb ** 2 / np.maximum(nb, 1))
r7["power_test"] = dict(n_links=int(both.sum()), offset_data_minus_beacon_db=dict(median=float(np.median(ph - pb)), iqr=np.percentile(ph - pb, [25, 75]).tolist()),
                        offset_sd_across_orientations_within_link_db_median=float(np.median((ph - pb).std(1))),
                        slope_data_vs_beacon_power_change_across_orientations=slope, slope_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], correlation=r_,
                        slope_expected_from_beacon_measurement_noise_alone=float(1 - noise_var / db.var()),
                        power_range_across_orientations_db_median=dict(data_frames=float(np.median(ph.max(1) - ph.min(1))), beacons=float(np.median(pb.max(1) - pb.min(1)))))
# indirect test (b): if fixed (non-rotating) chains carried a share f of the transmit power, same-link/new-orientation distance
# would fall below different-link distance. Simulate on the 40 MHz layout with model C channels.
dlC = np.asarray(TGN["C_30ns"][0], float) * 1e-9; pC = 10 ** (np.asarray(TGN["C_30ns"][1], float) / 10); pC /= pC.sum()
def chan(n):
    g = (rng.standard_normal((n, len(dlC))) + 1j * rng.standard_normal((n, len(dlC)))) * np.sqrt(pC / 2)
    return g @ np.exp(-2j * np.pi * np.outer(dlC, (kH - 64) * DF))
curve = []
for f in [0.0, 0.05, 0.1, 0.2, 0.33, 0.5, 0.67, 0.8]:
    n = 4000; fixed = chan(n); r1_, r2_ = chan(n), chan(n); o1, o2 = chan(n), chan(n)
    a1 = np.abs(np.sqrt(1 - f) * r1_ + np.sqrt(f) * fixed); a2 = np.abs(np.sqrt(1 - f) * r2_ + np.sqrt(f) * fixed)       # same link, two orientations
    b1 = np.abs(np.sqrt(1 - f) * o1 + np.sqrt(f) * chan(n))                                                              # a different link
    curve.append(dict(fixed_power_share=f, same_link_new_orientation=float(np.median(sym_nmse(a1, a2))), different_link=float(np.median(sym_nmse(a1, b1))),
                      ratio=float(np.median(sym_nmse(a1, a2)) / np.median(sym_nmse(a1, b1)))))
meas_ratio = {"HT40": float(np.median(np.median(sameH, 1)) / np.median(np.median(diffH, 1))), "20MHZ": float(np.median(np.median(sameB, 1)) / np.median(np.median(diffB, 1)))}
fs = np.array([c["fixed_power_share"] for c in curve]); rr = np.array([c["ratio"] for c in curve])
r7["fixed_chain_test"] = dict(simulated=curve, measured_ratio_same_over_different=meas_ratio,
                              implied_fixed_power_share={k_: float(np.interp(v, rr[::-1], fs[::-1])) for k_, v in meas_ratio.items()})
# does the frame mix or the beacon/data relation change with orientation? (a rate or chain change would show here)
sh = np.r_[6:32, 33:61]; iH = np.where(MASKS["HT40"])[0]; iB = np.where(MASKS["20MHZ"])[0]
mm = sym_nmse(H["amp"][both][:, CORE][:, :, np.isin(iH, sh)].astype(float), B["amp"][both][:, CORE][:, :, np.isin(iB, sh)].astype(float))
r7["beacon_vs_data_shape_difference_on_shared_tones_by_orientation"] = {str(int(ANG[CORE[a]])): float(np.median(mm[:, a])) for a in range(5)}
r7["data_minus_beacon_power_db_by_orientation"] = {str(int(ANG[CORE[a]])): float(np.median((ph - pb)[:, a])) for a in range(5)}
out["R7_transmit_chains"] = r7
ax = axes[1, 2]
ax.scatter(db.ravel(), dh.ravel(), s=5, color=COL[0], alpha=.3, lw=0)
lim = [-10, 10]; ax.plot(lim, lim, color=INK, lw=1, ls=":", label="slope 1: same transmit chain(s) for both frame types")
ax.plot(lim, [slope * x for x in lim], color=COL[1], lw=1.6, label=f"fit, slope {slope:.2f}")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("beacon power at an orientation, relative to the link's mean (dB)"); ax.set_ylabel("40 MHz data-frame power, same orientation (dB)")
ax.set_title("R7  Data frames and beacons track each other across orientations"); ax.legend(loc="upper left")

# ---- R7 continued. Beacons occupy only the lower 20 MHz, so their power must be compared with the data frames'
# power in the same band, not with the 40 MHz total (which also averages over the upper half).
lowH = np.isin(iH, sh); Ah = H["amp"][both][:, CORE].astype(float)
ph_low = ph + 10 * np.log10((Ah[:, :, lowH] ** 2).mean(-1))               # data-frame power within the beacon band (dB, relative)
dl_ = ph_low - ph_low.mean(1, keepdims=True)
slope_low = float((dl_ * db).sum() / (db * db).sum())
bs = []
for _ in range(1000):
    ix = rng.integers(0, len(dl_), len(dl_)); bs.append((dl_[ix] * db[ix]).sum() / (db[ix] * db[ix]).sum())
r7["power_test_band_matched"] = dict(slope=slope_low, slope_ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                     correlation=float(np.corrcoef(dl_.ravel(), db.ravel())[0, 1]),
                                     offset_db_median=float(np.median(ph_low - pb)), offset_sd_across_orientations_within_link_db_median=float(np.median((ph_low - pb).std(1))),
                                     residual_sd_db=float(np.std(dl_ - db)))
r7["power_test"]["note"] = "40 MHz total power against 20 MHz beacon power: confounded by the different bands; see power_test_band_matched"
# shape test: on the tones both frame types occupy, how close is the data-frame fingerprint to the beacon fingerprint of the
# SAME capture, and how far would it be if fixed chains carried a share f of the data frames' power?
kshare = sh.astype(float)
def chan_s(n):
    g = (rng.standard_normal((n, len(dlC))) + 1j * rng.standard_normal((n, len(dlC)))) * np.sqrt(pC / 2)
    return g @ np.exp(-2j * np.pi * np.outer(dlC, (kshare - 64) * DF))
sim_shape = []
for f in [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.33, 0.5, 0.67]:
    n = 6000; hr = chan_s(n); hf = chan_s(n)
    sim_shape.append(dict(fixed_power_share=f, beacon_vs_data_distance=float(np.median(sym_nmse(np.abs(hr), np.abs(np.sqrt(1 - f) * hr + np.sqrt(f) * hf))))))
meas_bd = float(np.median(mm)); fs2 = np.array([c["fixed_power_share"] for c in sim_shape]); dd2 = np.array([c["beacon_vs_data_distance"] for c in sim_shape])
# reference distances on the same tones: beacon at one orientation against data frames at ANOTHER orientation of the link
cross_bd = np.concatenate([sym_nmse(H["amp"][both][:, CORE][:, i][:, lowH].astype(float), B["amp"][both][:, CORE][:, j][:, np.isin(iB, sh)].astype(float)) for i in range(5) for j in range(5) if i != j])
r7["shape_test"] = dict(simulated=sim_shape, measured_beacon_vs_data_same_capture=dict(median=meas_bd, p90=float(np.percentile(mm, 90))),
                        measured_beacon_vs_data_other_orientation_median=float(np.median(cross_bd)),
                        implied_fixed_power_share_if_all_mismatch_were_extra_chains=float(np.interp(meas_bd, dd2, fs2)))
# bootstrap interval for the same/different ratio per frame type
def ratio_ci(same, diff):
    sm, dm = np.median(same, 1), np.median(diff, 1); L = len(sm); b = []
    for _ in range(1000):
        ix = rng.integers(0, L, L); b.append(np.median(sm[ix]) / np.median(dm[ix]))
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
r7["fixed_chain_test"]["measured_ratio_ci95"] = {"HT40": ratio_ci(sameH, diffH), "20MHZ": ratio_ci(sameB, diffB)}
out["R7_transmit_chains"] = r7

# ---- R2 continued. Whitening raises identification above chance. Where does that information come from?
diag = {}
for name, d, ok, A, G in [("HT40", H, okH, AH, 81), ("20MHZ", B, okB, AB, 83)]:
    L = len(A); folds = np.random.default_rng(SEED).permutation(L) % 5; kk = 40 if A.shape[-1] > 60 else 25
    comps = np.zeros(A.shape[:2] + (A.shape[-1] - 1,))
    for f in range(5):
        te, tr = folds == f, folds != f; m = A[tr].reshape(-1, A.shape[-1]).mean(0)
        R = (A[tr] - m).reshape(-1, A.shape[-1]); U, S, Vt = np.linalg.svd(R - R.mean(0), full_matrices=False)
        nc = A.shape[-1] - 1; comps[te] = (A[te] - m) @ (Vt[:nc].T / (S[:nc] / np.sqrt(len(R) - 1)))
    e = {}
    for lab, sl_ in [("components_1_to_5", slice(0, 5)), ("components_6_to_15", slice(5, 15)), ("components_16_to_40", slice(15, kk)), ("components_1_to_40", slice(0, kk))]:
        T = corr_T(comps[:, :, sl_]); s_, d_ = pops(T); e[lab] = dict(auc=auc(s_, d_), identification=top1(T, G, reps=10)["top1"])
    W = comps[:, :, :kk]; T = corr_T(W); ar = np.arange(L); ids = np.where(ok)[0]
    same = np.stack([T[ar, i, ar, j] for i, j in zip(*IU)], 1)
    # different links recorded close together in time (neighbouring position ids) against links recorded far apart
    def diff_at(delta):
        v = []
        for a in range(5):
            for i in range(L):
                j = np.where(ids == ids[i] + delta)[0]
                if len(j): v.append(T[i, a, j[0], a])
        return np.array(v)
    near = diff_at(1); near5 = np.concatenate([diff_at(k_) for k_ in (2, 3, 4, 5)]); far = np.concatenate([diff_at(k_) for k_ in (60, 100, 150)])
    e["whitened_distance_different_link_by_recording_gap_positions"] = {lab_: float(np.median(np.concatenate([diff_at(k_) for k_ in ks])))
                                                                        for lab_, ks in [("1", [1]), ("2-5", [2, 3, 4, 5]), ("6-20", [6, 10, 15, 20]), ("21-59", [25, 35, 45, 55]), ("60+", [60, 100, 150])]}
    # the same gradient for the plain (unwhitened) distance, as a control
    T0_ = shape_T(A)
    def diff0_at(delta):
        v = []
        for a in range(5):
            for i in range(L):
                j = np.where(ids == ids[i] + delta)[0]
                if len(j): v.append(T0_[i, a, j[0], a])
        return np.array(v)
    e["plain_distance_different_link_by_recording_gap_positions"] = {lab_: float(np.median(np.concatenate([diff0_at(k_) for k_ in ks]))) for lab_, ks in [("1", [1]), ("2-5", [2, 3, 4, 5]), ("60+", [60, 100, 150])]}
    s_all, d_all = pops(T); e["whitened_verifier_eer"] = eer(s_all.ravel(), d_all.ravel())
    e["whitened_distance_median"] = dict(same_link_other_orientation=float(np.median(same)), different_link_next_position=float(np.median(near)),
                                         different_link_2_to_5_positions_away=float(np.median(near5)), different_link_60_or_more_positions_away=float(np.median(far)))
    # the same split by how similar the received power is
    rs_ = d["rssi"][ok][:, CORE].astype(float); o = rng.integers(0, L - 1, (L, 60)); o += o >= ar[:, None]
    dT = np.stack([T[ar[:, None], a, o, a] for a in range(5)], 2); dP = np.abs(np.stack([rs_[:, [a]] - rs_[o, a] for a in range(5)], 2))
    e["whitened_distance_different_link_by_power_gap"] = {f"{lo}-{hi} dB": float(np.median(dT[(dP >= lo) & (dP < hi)])) for lo, hi in [(0, 1), (1, 3), (3, 6), (6, 30)]}
    dPs = np.abs(rs_[:, IU[0]] - rs_[:, IU[1]])
    e["whitened_distance_same_link_by_power_gap"] = {f"{lo}-{hi} dB": float(np.median(same[(dPs >= lo) & (dPs < hi)])) for lo, hi in [(0, 1), (1, 3), (3, 6), (6, 30)]}
    # identification when the candidate gallery contains only links recorded far from each other (at least 5 positions apart)
    far_links = np.array([i for i in range(L) if ids[i] % 6 == 0])
    Tf = T[np.ix_(far_links, range(5), far_links, range(5))]
    e["identification_whitened_candidates_spaced_6_positions_apart"] = top1(Tf, min(G, len(far_links)), reps=20)
    e["identification_whitened_all"] = top1(T, min(G, len(far_links)), reps=20)
    # static baseline under the same whitening (profile and whitening learnt on the re-oriented links)
    m = A.reshape(-1, A.shape[-1]).mean(0); R = (A - m).reshape(-1, A.shape[-1]); U, S, Vt = np.linalg.svd(R - R.mean(0), full_matrices=False)
    P_ = Vt[:kk].T / (S[:kk] / np.sqrt(len(R) - 1))
    st = (d["n"][:, CORE] >= MIN_PK).all(1) & STATIC; Ws = (d["amp"][st][:, CORE].astype(float) - m) @ P_; Ts = corr_T(Ws); Ls = len(Ws); ars = np.arange(Ls)
    e["whitened_static_separate_captures_median"] = float(np.median(np.stack([Ts[ars, i, ars, j] for i, j in zip(*IU)], 1)))
    diag[name] = e
out["R2_whitening_diagnostics"] = diag

# redraw the R7 panel with the band-matched comparison, and tidy two legends
ax = axes[1, 2]; ax.clear()
ax.scatter(db.ravel(), dl_.ravel(), s=5, color=COL[0], alpha=.3, lw=0)
ax.plot(lim, lim, color=INK, lw=1, ls=":", label="slope 1: both frame types leave by the same antenna")
ax.plot(lim, [slope_low * x for x in lim], color=COL[1], lw=1.6, label=f"fit, slope {slope_low:.2f}")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("beacon power at an orientation, relative to the link's mean (dB)")
ax.set_ylabel("data-frame power in the beacon's band, same orientation (dB)")
ax.set_title("R7  Data frames and beacons track each other across orientations"); ax.legend(loc="upper left")
axes[0, 2].legend(loc="upper right", fontsize=7)
lg = axes[1, 1].legend(loc="center right", markerscale=3)
for hnd in lg.legend_handles: hnd.set_alpha(1)

fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "R_reviewer_checks.png"), dpi=160)
json.dump(out, open(os.path.join(RESULTS, "R_reviewer_checks.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
