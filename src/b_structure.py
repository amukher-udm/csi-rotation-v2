"""Experiment B: noise floor N, rotation R(d), cross-location L, per frame class and feature.

Metric: shape NMSE = 1 - cos^2 between two profiles (scale-invariant; for small values it equals the
paper's curve distortion). Complex NMSE is taken after the best complex scalar and linear phase."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *

E = np.load(os.path.join(CACHE, "est.npz"))
ANG = E["angles"]
CORE = [1, 2, 3, 4, 5]
MIN_PK = 8
HT40_STEP = 1.93  # dataset-level phase step between the two 20 MHz halves (audit); only used for PDPs


# Minimum usable packets per (location, angle) file. HT40 frames are plentiful (median about 950),
# so the bar is 100 (owner's decision, 2026-11-29). Beacons average about 21 per file, so they keep 8.
MIN_PACKETS = {"HT40": 100, "20MHZ": 8, "DUP40": 8}


def load(c):
    d = {k.split("__")[1]: E[k] for k in E.files if k.startswith(c + "__")}
    d["k"] = np.where(MASKS[c])[0].astype(float)
    # files below the class threshold are reported as having no packets, so every
    # `n >= MIN_PK` test downstream enforces the class-specific bar
    d["n_raw"] = d["n"]
    d["n"] = np.where(d["n"] >= MIN_PACKETS[c], d["n"], 0)
    return d


def static_locations(thr=0.01, min_pairs=6):
    """Locations where rotating the antenna left the CSI unchanged (see audit): at least
    `min_pairs` of the 10 core angle pairs have amplitude shape NMSE below `thr` in HT40 frames
    (20MHZ frames are used where HT40 is missing). Returns a boolean array over locations and
    the number of near-identical pairs. These are excluded from every rotation analysis and
    used as a repeat-capture control instead."""
    cnt = None
    for c in ["20MHZ", "HT40"]:
        a = E[f"{c}__amp"][:, CORE].astype(float); n = E[f"{c}__n"][:, CORE]
        iu = np.triu_indices(5, 1)
        with np.errstate(invalid="ignore"):
            m = sym_nmse(a[:, iu[0]], a[:, iu[1]])
        ok = (n >= MIN_PK).all(1)
        k_ = np.where(ok, (m < thr).sum(1), -1)
        cnt = k_ if cnt is None else np.where(k_ >= 0, k_, cnt)
    return cnt >= min_pairs, cnt


STATIC, STATIC_COUNT = static_locations()


def pdp_feat(cx, c):
    full = np.zeros(cx.shape[:-1] + (128,), complex)
    m = MASKS[c]
    x = cx.astype(complex).copy()
    if c != "20MHZ":
        up = np.where(m)[0] > 64
        x[..., up] = x[..., up] * np.exp(-1j * HT40_STEP)
    full[..., m] = x
    return pdp(full)


def pdp_nmse(p, q, maxshift=4):
    best = np.full(p.shape[:-1], np.inf)
    for s in range(-maxshift, maxshift + 1):
        best = np.minimum(best, sym_nmse(np.roll(p, s, axis=-1), q))
    return best


def med_ci(vals, groups, n=500, seed=SEED):
    """Median with a bootstrap CI over locations (groups = location index per value)."""
    vals = np.asarray(vals); groups = np.asarray(groups)
    ok = np.isfinite(vals); vals, groups = vals[ok], groups[ok]
    if len(vals) == 0:
        return dict(n=0)
    u, inv = np.unique(groups, return_inverse=True)
    order = np.argsort(inv, kind="stable"); starts = np.r_[0, np.cumsum(np.bincount(inv))]
    rng = np.random.default_rng(seed); bs = np.empty(n)
    sv = vals[order]
    for i in range(n):
        pick = rng.integers(0, len(u), len(u))
        bs[i] = np.median(np.concatenate([sv[starts[j]:starts[j + 1]] for j in pick]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(n=int(len(vals)), n_loc=int(len(u)), median=float(np.median(vals)), ci_lo=float(lo), ci_hi=float(hi),
                p25=float(np.percentile(vals, 25)), p75=float(np.percentile(vals, 75)), p95=float(np.percentile(vals, 95)))


def run_class(c, rng):
    d = load(c)
    n = d["n"]
    allv = (n[:, CORE] >= MIN_PK).all(1)
    valid = allv & ~STATIC
    locs = np.where(valid)[0]
    has7 = valid & (n >= MIN_PK).all(1)
    res = {"n_locations_5_angles": int(valid.sum()), "n_locations_7_angles": int(has7.sum()),
           "n_static_locations_excluded": int((allv & STATIC).sum())}
    k = d["k"]
    # repeat-capture control: in the no-rotation locations the five "angle" files are repeat
    # captures of one physical state, 6 to 25 s apart
    sl = np.where(allv & STATIC)[0]
    iu = np.triu_indices(5, 1)
    A_ = d["amp"][sl][:, CORE].astype(float); C_ = d["cx"][sl][:, CORE].astype(complex)
    gl = np.repeat(sl, len(iu[0]))
    res["static_block_repeat_capture"] = {
        "amplitude": med_ci(sym_nmse(A_[:, iu[0]], A_[:, iu[1]]).ravel(), gl),
        "complex": med_ci(complex_nmse(C_[:, iu[0]].reshape(-1, C_.shape[-1]), C_[:, iu[1]].reshape(-1, C_.shape[-1]), k), gl),
        "abs_rssi_change_db": med_ci(np.abs(d["rssi"][sl][:, CORE][:, iu[0]] - d["rssi"][sl][:, CORE][:, iu[1]]).ravel(), gl),
    }
    rl = d["rssi"][locs][:, CORE]
    res["rotating_abs_rssi_change_db"] = med_ci(np.abs(rl[:, iu[0]] - rl[:, iu[1]]).ravel(), np.repeat(locs, len(iu[0])))
    feats = {
        "amplitude": dict(full=d["amp"].astype(float), A=d["ampT1"].astype(float), B=d["ampT2"].astype(float), f=sym_nmse),
        "pdp": dict(full=pdp_feat(d["cx"], c), A=pdp_feat(d["cxA"], c), B=pdp_feat(d["cxB"], c), f=pdp_nmse),
        "complex": dict(full=d["cx"].astype(complex), A=d["cxA"].astype(complex), B=d["cxB"].astype(complex),
                        f=lambda x, y: complex_nmse(x, y, k)),
    }
    raw = {}
    for fname, F in feats.items():
        r = {}
        # N: two independent half-file estimates of the same (location, angle)
        li, ai = np.where((n >= MIN_PK) & valid[:, None])
        v = F["f"](F["A"][li, ai], F["B"][li, ai])
        r["N_estimate_split_half"] = med_ci(v, li); raw[(fname, "N")] = v
        # R(d)
        for dd in [30, 60, 90, 120, 150, 180]:
            vs, gs = [], []
            for i in range(7):
                for j in range(i + 1, 7):
                    if ANG[j] - ANG[i] != dd:
                        continue
                    ok = valid & (n[:, i] >= MIN_PK) & (n[:, j] >= MIN_PK)
                    L_ = np.where(ok)[0]
                    if len(L_) == 0:
                        continue
                    v = F["f"](F["full"][L_, i], F["full"][L_, j])
                    vs.append(v); gs.append(L_)
                    if dd == 180:
                        r["R180_pair_0_180"] = med_ci(v, L_)
                    if (ANG[i], ANG[j]) in [(30, 150), (0, 120), (60, 180), (30, 120), (60, 150), (0, 90), (90, 180)]:
                        r[f"R_pair_{ANG[i]}_{ANG[j]}"] = med_ci(v, L_)
            if vs:
                v = np.concatenate(vs); g = np.concatenate(gs)
                r[f"R{dd}"] = med_ci(v, g); raw[(fname, f"R{dd}")] = v
        # R on core angles only (apples to apples for every location)
        for dd in [30, 60, 90, 120]:
            vs, gs = [], []
            for i in CORE:
                for j in CORE:
                    if ANG[j] - ANG[i] == dd:
                        vs.append(F["f"](F["full"][locs, i], F["full"][locs, j])); gs.append(locs)
            r[f"R{dd}_core"] = med_ci(np.concatenate(vs), np.concatenate(gs))
        # L: other locations, same angle (30 random partners per location and angle)
        vs, gs, did = [], [], []
        for a in CORE:
            for rep in range(30):
                perm = rng.permutation(locs)
                keep = perm != locs
                vs.append(F["f"](F["full"][locs[keep], a], F["full"][perm[keep], a])); gs.append(locs[keep]); did.append(np.abs(perm[keep] - locs[keep]))
        v = np.concatenate(vs); g = np.concatenate(gs); did = np.concatenate(did)
        r["L"] = med_ci(v, g); raw[(fname, "L")] = v
        r["L_far_id_gt50"] = med_ci(v[did > 50], g[did > 50])
        # L for neighbouring location ids (captured about a minute apart)
        for dl in [1, 2, 5]:
            ok = valid[:-dl] & valid[dl:]
            L_ = np.where(ok)[0]
            vv = np.concatenate([F["f"](F["full"][L_, a], F["full"][L_ + dl, a]) for a in CORE])
            r[f"L_id_plus_{dl}"] = med_ci(vv, np.tile(L_, len(CORE)))
        res[fname] = r
    # packet-level (single packets, amplitude): what one-shot measurements see
    pk = d["pk"].astype(float)
    li, ai = np.where((n >= MIN_PK) & valid[:, None])
    r = {"N_packet_same_file": med_ci(sym_nmse(pk[li, ai, 0], pk[li, ai, 1]), li)}
    for dd in [30, 60, 90, 120]:
        vs = [sym_nmse(pk[locs, i, 0], pk[locs, j, 1]) for i in CORE for j in CORE if ANG[j] - ANG[i] == dd]
        r[f"R{dd}_core"] = med_ci(np.concatenate(vs), np.tile(locs, len(vs)))
    perm = rng.permutation(locs)
    r["L"] = med_ci(np.concatenate([sym_nmse(pk[locs, a, 0], pk[perm, a, 1]) for a in CORE])[np.tile(perm != locs, 5)], np.tile(locs, 5)[np.tile(perm != locs, 5)])
    res["amplitude_single_packet"] = r

    # Q_eff: collisions between location pairs across angles (amplitude estimates)
    A = d["amp"][locs][:, CORE].astype(float)
    A = A / np.linalg.norm(A, axis=-1, keepdims=True)
    D = np.stack([1 - (A[:, a] @ A[:, a].T) ** 2 for a in range(5)])  # (5, L, L)
    iu = np.triu_indices(len(locs), 1)
    Dp = D[:, iu[0], iu[1]]  # (5, pairs)
    q = {}
    for label, tau in [("tau_0.03", 0.03), ("tau_at_9pct", float(np.quantile(Dp, 0.09))), ("tau_at_1pct", float(np.quantile(Dp, 0.01)))]:
        col = Dp < tau
        p1 = col.mean()
        import itertools
        ent = dict(tau=tau, p1=float(p1), p1_per_angle=col.mean(1).tolist())
        cond = [(col[i] & col[j]).mean() / max(col[i].mean(), 1e-12) for i in range(5) for j in range(5) if i != j]
        ent["p_collide_j_given_i_mean"] = float(np.mean(cond))
        for C in [2, 3, 5]:
            pc = np.mean([col[list(s)].all(0).mean() for s in itertools.combinations(range(5), C)])
            ent[f"p{C}"] = float(pc)
            ent[f"Qeff{C}"] = float(np.log(pc) / np.log(p1)) if pc > 0 else None
        # adjacent vs far-apart angle pairs
        ent["p2_adjacent_30deg"] = float(np.mean([(col[i] & col[i + 1]).mean() for i in range(4)]))
        ent["p2_120deg"] = float((col[0] & col[4]).mean())
        q[label] = ent
    q["n_location_pairs"] = int(Dp.shape[1])
    res["Qeff"] = q
    # time-order control: rotation distance vs time gap using locations captured out of order
    t0 = d["t0"]
    vs, dts, dds = [], [], []
    for i in CORE:
        for j in CORE:
            if j > i:
                vs.append(sym_nmse(d["amp"][locs, i].astype(float), d["amp"][locs, j].astype(float)))
                dts.append(np.abs(t0[locs, j] - t0[locs, i])); dds.append(np.full(len(locs), ANG[j] - ANG[i]))
    vs, dts, dds = map(np.concatenate, (vs, dts, dds))
    tc = {}
    for dd in [30, 60, 90, 120]:
        m = dds == dd
        expect = dd / 30 * 6.3
        near = m & (np.abs(dts - expect) < 3); off = m & (np.abs(dts - expect) >= 5)
        tc[f"d{dd}"] = dict(n_usual_gap=int(near.sum()), median_usual_gap=float(np.median(vs[near])),
                            n_unusual_gap=int(off.sum()), median_unusual_gap=float(np.median(vs[off])) if off.sum() else None,
                            median_gap_unusual_s=float(np.median(dts[off])) if off.sum() else None)
    res["time_gap_control"] = tc
    return res, raw


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    out, raws = {}, {}
    pd.DataFrame(dict(location=np.arange(1, len(STATIC) + 1), near_identical_pairs_of_10=STATIC_COUNT, no_rotation=STATIC)).query(
        "near_identical_pairs_of_10 > 0").to_csv(os.path.join(RESULTS, "A_no_rotation_locations.csv"), index=False)
    print("no-rotation locations:", int(STATIC.sum()), (np.where(STATIC)[0] + 1).tolist())
    for c in ["20MHZ", "HT40"]:
        out[c], raws[c] = run_class(c, rng)
        print(c, {k_: out[c][k_] for k_ in ["n_locations_5_angles", "n_locations_7_angles", "n_static_locations_excluded", "static_block_repeat_capture", "rotating_abs_rssi_change_db"]})
    json.dump(out, open(os.path.join(RESULTS, "B_structure.json"), "w"), indent=1)
    rows = []
    for c in out:
        for f in ["amplitude", "pdp", "complex", "amplitude_single_packet", "static_block_repeat_capture"]:
            for kk, v in out[c][f].items():
                rows.append(dict(cls=c, feature=f, quantity=kk, **v))
    t = pd.DataFrame(rows); t.to_csv(os.path.join(RESULTS, "B_table.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(t[["cls", "feature", "quantity", "n", "n_loc", "median", "ci_lo", "ci_hi", "p25", "p75", "p95"]].to_string(float_format=lambda x: f"{x:.5f}"))
    for c in out:
        print(c, json.dumps(out[c]["Qeff"], indent=0)[:3000]); print(c, out[c]["time_gap_control"])
    # figure: CDFs and median vs separation
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for r_, c in enumerate(["20MHZ", "HT40"]):
        for q_, f in enumerate(["amplitude", "complex"]):
            a = ax[r_, q_]
            for key, col in [("N", "k"), ("R30", "#1f77b4"), ("R60", "#2ca02c"), ("R90", "#ff7f0e"), ("R120", "#d62728"), ("L", "#7f7f7f")]:
                v = np.sort(raws[c][(f, key)]); v = v[np.isfinite(v)]
                a.semilogx(np.maximum(v, 1e-7), np.linspace(0, 1, len(v)), color=col, label={"N": "N (same file, split half)", "L": "L (other location)"}.get(key, f"R({key[1:]} deg)"),
                           ls="--" if key in ("N", "L") else "-")
            a.set_title(f"{c}, {f}"); a.set_xlabel("shape NMSE"); a.set_ylabel("CDF"); a.grid(alpha=.3)
            if r_ == 0 and q_ == 0: a.legend(fontsize=8)
        a = ax[r_, 2]
        for f, mk in [("amplitude", "o-"), ("pdp", "s-"), ("complex", "^-")]:
            ds = [dd for dd in [30, 60, 90, 120, 150, 180] if f"R{dd}" in out[c][f]]
            a.semilogy(ds, [out[c][f][f"R{dd}"]["median"] for dd in ds], mk, label=f"R(d) {f}")
            a.axhline(out[c][f]["L"]["median"], color=a.lines[-1].get_color(), ls=":")
            a.axhline(out[c][f]["N_estimate_split_half"]["median"], color=a.lines[-1].get_color(), ls="--", lw=.7)
        a.set_title(f"{c}: median vs separation (dotted = L, dashed = N)"); a.set_xlabel("angle separation d (deg)"); a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "B_structure.png"), dpi=130)
