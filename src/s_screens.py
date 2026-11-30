"""Quick screens of four follow-on ideas that only need the cached estimates.

S1 rotation as selection diversity, S2 rotation as a defence against CSI fingerprinting,
S3 beacon-versus-HT40 ratio as a channel-independent signature, S4 link statistics that survive
rotation. These are screens, not full experiments."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, ANG, CORE, MIN_PK, STATIC, pdp_feat

rng = np.random.default_rng(SEED)
out = {}
q = lambda v, p=(5, 25, 50, 75, 95): [round(float(x), 4) for x in np.percentile(v, p)]

# ------------------------------------------------------------------ S1 selection diversity
for c in ["HT40", "20MHZ"]:
    d = load(c); n = d["n"]
    for tag, mask in [("rotating", ~STATIC), ("no_rotation_control", STATIC)]:
        ok = (n[:, CORE] >= MIN_PK).all(1) & mask
        rs = d["rssi"][ok][:, CORE].astype(float)                 # dBm, mean over packets
        amp = d["amp"][ok][:, CORE].astype(float)
        r = {"n_loc": int(ok.sum())}
        r["range_db"] = q(rs.max(1) - rs.min(1))
        r["best_minus_upright90_db"] = q(rs.max(1) - rs[:, 2])
        r["best_minus_random_db_mean"] = float((rs.max(1, keepdims=True) - rs).mean())
        r["best_angle_histogram_30_60_90_120_150"] = np.bincount(rs.argmax(1), minlength=5).tolist()
        # best of K randomly probed angles, relative to a random single angle
        gains = {}
        for K in range(1, 6):
            g = []
            for _ in range(200):
                idx = np.argsort(rng.random(rs.shape), 1)[:, :K]
                g.append(np.take_along_axis(rs, idx, 1).max(1) - rs[np.arange(len(rs)), idx[:, 0]])
            gains[K] = float(np.mean(g))
        r["mean_gain_best_of_K_db"] = gains
        # outage: probability that the link is more than X dB below the location's median angle
        med = np.median(rs, 1)
        r["p_upright_3db_below_best"] = float(np.mean(rs.max(1) - rs[:, 2] > 3))
        r["p_upright_6db_below_best"] = float(np.mean(rs.max(1) - rs[:, 2] > 6))
        # per-tone view: absolute per-tone power, capacity proxy with a -92 dBm noise floor
        p_abs = amp ** 2 * 10 ** (rs[:, :, None] / 10)             # mW per tone (relative)
        snr = p_abs / 10 ** (-92 / 10)
        cap = np.log2(1 + snr).mean(2)                             # bit/s/Hz per angle
        r["capacity_best_minus_upright_bps_hz"] = q(cap.max(1) - cap[:, 2])
        r["capacity_upright_bps_hz_median"] = float(np.median(cap[:, 2]))
        worst = 10 * np.log10(p_abs.min(2))                        # deepest notch per angle, dBm
        r["worst_tone_best_minus_upright_db"] = q(worst.max(1) - worst[:, 2])
        # per-tone selection (an upper bound that needs per-tone switching): gain over wideband selection
        pt = 10 * np.log10(p_abs.max(1).mean(1)) - 10 * np.log10(p_abs.mean(2).max(1))
        r["per_tone_selection_extra_db"] = q(pt)
        # does the best RSSI angle agree between beacons and HT40 (different frame formats)?
        out[f"S1_{c}_{tag}"] = r
# i.i.d. reference: what best-of-5 gives for exponential (Rayleigh) power, in dB over one draw
x = rng.exponential(size=(200000, 5)); xd = 10 * np.log10(x)
out["S1_rayleigh_reference"] = dict(range_db_median=float(np.median(xd.max(1) - xd.min(1))), best_minus_random_db_mean=float((xd.max(1, keepdims=True) - xd).mean()))

# ------------------------------------------------------------------ S2 fingerprinting defence
for c in ["HT40", "20MHZ"]:
    d = load(c); n = d["n"]
    ok = (n[:, CORE] >= MIN_PK).all(1) & ~STATIC
    A = d["amp"][ok][:, CORE].astype(float); A1 = d["ampT1"][ok][:, CORE].astype(float); A2 = d["ampT2"][ok][:, CORE].astype(float)
    nz = lambda X: X / np.linalg.norm(X, axis=-1, keepdims=True)
    A, A1, A2 = nz(A), nz(A1), nz(A2)
    L = len(A); r = {"n_locations": L, "chance": 1 / L}
    # same-angle identification: gallery = first half of each file, probe = second half
    acc = [np.mean(((A1[:, a] @ A2[:, a].T) ** 2).argmax(0) == np.arange(L)) for a in range(5)]
    r["top1_same_angle"] = float(np.mean(acc))
    # cross-angle: gallery holds the other four angles of every location, probe is the held-out angle
    acc, rank = [], []
    for a in range(5):
        oth = [b for b in range(5) if b != a]
        S = np.max(np.stack([(A[:, b] @ A[:, a].T) ** 2 for b in oth]), 0)   # (gallery loc, probe loc)
        acc.append(np.mean(S.argmax(0) == np.arange(L)))
        rank.append(np.mean((S > np.diag(S)[None, :]).sum(0)))
    r["top1_cross_angle_gallery_4_angles"] = float(np.mean(acc)); r["mean_rank_of_true_location"] = float(np.mean(rank)); r["mean_rank_if_chance"] = (L - 1) / 2
    # learned attacker: linear classifier on the four other angles
    from sklearn.linear_model import LogisticRegression
    X = np.concatenate([A[:, b] for b in range(4)]); y = np.tile(np.arange(L), 4)
    clf = LogisticRegression(C=100, max_iter=300).fit(X, y)
    r["top1_learned_attacker_train_30_120_test_150"] = float(np.mean(clf.predict(A[:, 4]) == np.arange(L)))
    r["top1_learned_attacker_same_angle_control"] = float(np.mean(LogisticRegression(C=100, max_iter=300).fit(A1[:, 4], np.arange(L)).predict(A2[:, 4]) == np.arange(L)))
    out[f"S2_{c}"] = r

# ------------------------------------------------------------------ S3 beacon vs HT40 ratio
dH, dB = load("HT40"), load("20MHZ")
iH, iB = np.where(MASKS["HT40"])[0], np.where(MASKS["20MHZ"])[0]
sh = np.r_[6:32, 33:61]
okf = (dH["n"] >= MIN_PK) & (dB["n"] >= MIN_PK)
li, ai = np.where(okf)
H = dH["amp"][li, ai][:, np.isin(iH, sh)].astype(float); B = dB["amp"][li, ai][:, np.isin(iB, sh)].astype(float)
H /= np.sqrt((H ** 2).mean(1, keepdims=True)); B /= np.sqrt((B ** 2).mean(1, keepdims=True))
lr = np.log(H / B)                                   # log amplitude ratio per tone, per file
r = {"n_files": int(len(li)), "mismatch_before": q(sym_nmse(H, B))}
# leave-location-out common ratio profile
locs = np.unique(li); fold = rng.permutation(len(locs)) % 5; fmap = dict(zip(locs, fold))
ff = np.array([fmap[l] for l in li]); after = np.empty(len(li));
for f in range(5):
    m = np.median(lr[ff != f], 0)
    after[ff == f] = sym_nmse(B[ff == f] * np.exp(m), H[ff == f])
r["mismatch_after_removing_common_ratio"] = q(after)
m = np.median(lr, 0)
r["common_ratio_db_per_tone_min_max"] = [float(20 / np.log(10) * m.min()), float(20 / np.log(10) * m.max())]
tot = ((lr - lr.mean(1, keepdims=True)) ** 2).sum(); res = ((lr - lr.mean(1, keepdims=True) - (m - m.mean())) ** 2).sum()
r["share_of_log_ratio_variance_explained_by_common_profile"] = float(1 - res / tot)
# is the residual ratio a property of the location (channel dependent) or just noise?
resid = lr - m
resid -= resid.mean(1, keepdims=True)
same, diff = [], []
for l in locs[:]:
    j = np.where(li == l)[0]
    if len(j) >= 2:
        same.append(np.corrcoef(resid[j[0]], resid[j[1]])[0, 1])
        o = rng.integers(len(li)); diff.append(np.corrcoef(resid[j[0]], resid[o])[0, 1])
r["residual_ratio_corr_same_location_other_angle"] = q(same); r["residual_ratio_corr_other_location"] = q(diff)
st = STATIC[li]
same_s = [np.corrcoef(resid[np.where(li == l)[0][0]], resid[np.where(li == l)[0][1]])[0, 1] for l in np.unique(li[st]) if (li == l).sum() >= 2]
r["residual_ratio_corr_no_rotation_locations"] = q(same_s)
# does the residual depend on the channel itself? regress residual ratio on beacon shape (log)
lb = np.log(B) - np.log(B).mean(1, keepdims=True)
r["corr_residual_ratio_with_beacon_log_shape"] = float(np.corrcoef(resid.ravel(), lb.ravel())[0, 1])
# two-chain test: if HT40 = h1 + h2 * exp(-j 2 pi k tau) (cyclic shift), |HT|^2/|h1|^2 ripples across tones.
# periodicity of the residual ratio: share of residual energy in its strongest Fourier bin
F = np.abs(np.fft.rfft(resid[:, :26], axis=1)) ** 2
r["residual_ratio_strongest_fourier_bin_share_median"] = float(np.median(F[:, 1:].max(1) / F[:, 1:].sum(1)))
r["residual_ratio_rms_db"] = float(20 / np.log(10) * np.sqrt((resid ** 2).mean()))
out["S3"] = r

# ------------------------------------------------------------------ S4 what survives rotation
def icc(X):
    """One-way intraclass correlation: share of variance between locations. X: (locations, angles)."""
    k = X.shape[1]; gm = X.mean(); msb = k * ((X.mean(1) - gm) ** 2).sum() / (len(X) - 1); msw = ((X - X.mean(1, keepdims=True)) ** 2).sum() / (len(X) * (k - 1))
    return float((msb - msw) / (msb + (k - 1) * msw))
for c in ["HT40", "20MHZ"]:
    d = load(c); n = d["n"]
    ok = (n[:, CORE] >= MIN_PK).all(1) & ~STATIC
    amp = d["amp"][ok][:, CORE].astype(float); cx = d["cx"][ok][:, CORE]
    P = pdp_feat(cx, c); P = P / P.sum(-1, keepdims=True)
    # circular delay statistics around the strongest tap
    N = P.shape[-1]; tap = (np.arange(N)[None, None, :] - P.argmax(-1)[..., None] + N // 2) % N - N // 2
    mu = (P * tap).sum(-1); rms = np.sqrt((P * (tap - mu[..., None]) ** 2).sum(-1))
    pw = amp ** 2
    feats = {
        "rssi_dbm": d["rssi"][ok][:, CORE].astype(float),
        "rms_delay_spread_taps": rms,
        "peak_tap_power_share": P.max(-1),
        "amplitude_flatness_cv": pw.std(-1) / pw.mean(-1),
        "deepest_notch_db": 10 * np.log10(pw.min(-1) / pw.mean(-1)),
        "freq_corr_lag8": np.array([[np.corrcoef(a[:-8], a[8:])[0, 1] for a in row] for row in amp]),
    }
    r = {"n_locations": int(ok.sum())}
    for k_, X in feats.items():
        r[k_] = dict(icc_across_angles=round(icc(X), 3), icc_shuffled_null=round(icc(np.stack([X[rng.permutation(len(X)), j] for j in range(5)], 1)), 3),
                     median=float(np.median(X)))
    out[f"S4_{c}"] = r

json.dump(out, open(os.path.join(RESULTS, "S_screens.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
