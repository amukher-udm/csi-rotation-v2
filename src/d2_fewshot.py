"""Experiment D2: few-shot prediction of CSI at a held-out antenna angle from K measured angles
on the same link. All learned parts are fitted on training locations only (5-fold by location).

Error: shape NMSE (1 - cos^2) between predicted and measured amplitude profile; complex variant
uses NMSE after the best complex scalar and linear phase."""
import os, sys, json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.decomposition import PCA
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, med_ci, ANG, CORE, MIN_PK, STATIC
from c_model import basis
warnings.filterwarnings("ignore")

# (context angles, target angle, kind)
TASKS = [
    ((60, 120), 90, "interp"), ((30, 90), 60, "interp"), ((90, 150), 120, "interp"),
    ((30, 90, 150), 60, "interp"), ((30, 90, 150), 120, "interp"), ((30, 60, 120), 90, "interp"), ((60, 120, 150), 90, "interp"),
    ((30, 90, 120, 150), 60, "interp"), ((30, 60, 120, 150), 90, "interp"), ((30, 60, 90, 150), 120, "interp"),
    ((30, 60), 90, "extrap"), ((120, 150), 90, "extrap"),
    ((30, 60, 90), 120, "extrap"), ((30, 60, 90), 150, "extrap"), ((90, 120, 150), 60, "extrap"), ((90, 120, 150), 30, "extrap"),
    ((60, 90, 120, 150), 30, "extrap"), ((30, 60, 90, 120), 150, "extrap"),
]
TASKS7 = [  # locations that also have 0 and 180
    ((0, 60, 120, 180), 90, "interp"), ((0, 60, 120, 180), 30, "interp"), ((0, 30, 60, 120, 150, 180), 90, "interp"),
    ((0, 30, 90, 120, 150, 180), 60, "interp"), ((30, 60, 90, 120, 150), 0, "extrap"), ((30, 60, 90, 120, 150), 180, "extrap"),
]
AI = {int(a): i for i, a in enumerate(ANG)}
NFOLD = 5


def lin_weights(ctx, tgt):
    """Linear interpolation / extrapolation weights in angle using the two nearest context angles."""
    ctx = np.asarray(ctx, float)
    lo = ctx[ctx < tgt]; hi = ctx[ctx > tgt]
    if len(lo) and len(hi):
        a, b = lo.max(), hi.min()
    else:
        o = ctx[np.argsort(np.abs(ctx - tgt))[:2]]; a, b = o.min(), o.max()
    w = np.zeros(len(ctx))
    w[np.where(ctx == a)[0][0]] = (b - tgt) / (b - a)
    w[np.where(ctx == b)[0][0]] = (tgt - a) / (b - a)
    return w


def gp_weights(ctx, tgt, ell, const, nug):
    """GP posterior-mean weights; kernel = const + (1-const) * RBF(angle; ell) + nugget."""
    ctx = np.asarray(ctx, float)
    kf = lambda x, y: const + (1 - const) * np.exp(-0.5 * ((x[:, None] - y[None, :]) / ell) ** 2)
    K = kf(ctx, ctx) + nug * np.eye(len(ctx))
    return np.linalg.solve(K, kf(ctx, np.array([float(tgt)])))[:, 0]


GP_GRID = [(ell, const, nug) for ell in (10, 20, 30, 45, 60, 90, 150, 400) for const in (0.0, 0.3, 0.6, 0.9) for nug in (0.01, 0.1, 0.5)]


def run_task(amp, cx, rssi, k, locs, folds, ctx, tgt, rng):
    ci = [AI[a] for a in ctx]; ti = AI[tgt]
    X = amp[locs][:, ci]            # (L, K, T)
    Y = amp[locs, ti]               # (L, T)
    L, K, T = X.shape
    P = {}
    P["copy_nearest"] = X[:, int(np.argmin(np.abs(np.array(ctx) - tgt)))]
    P["context_mean"] = X.mean(1)
    w = lin_weights(ctx, tgt)
    P["linear_in_angle"] = np.clip(np.einsum("k,lkt->lt", w, X), 0, None)
    # polarization model on RSSI-scaled power (needs K >= 3)
    if K >= 3:
        g = 10 ** (rssi[locs][:, ci] / 10); g = g / g.mean(1, keepdims=True)
        Pw = X ** 2 * g[:, :, None]
        Wc = basis([tgt]) @ np.linalg.pinv(basis(ctx))      # (1, K)
        P["polarization_fit"] = np.sqrt(np.clip(np.einsum("k,lkt->lt", Wc[0], Pw), 1e-6, None))
    for nm in ["global_mean", "gp_over_angle", "ridge", "ridge_angle_blind", "pca_ridge", "mlp"]:
        P[nm] = np.zeros_like(Y)
    info = {"gp_choice": []}
    for f in range(NFOLD):
        te = folds == f; tr = ~te
        mu_t = Y[tr].mean(0); mu_c = X[tr].mean(0)
        P["global_mean"][te] = mu_t
        # GP over angle with a learned prior mean; kernel hyper-parameters chosen on training locations
        best, bw = np.inf, None
        for (ell, const, nug) in GP_GRID:
            wg = gp_weights(ctx, tgt, ell, const, nug)
            pr = mu_t + np.einsum("k,lkt->lt", wg, X[tr] - mu_c)
            e = np.median(sym_nmse(np.clip(pr, 1e-6, None), Y[tr]))
            if e < best:
                best, bw, bh = e, wg, (ell, const, nug)
        info["gp_choice"].append(bh)
        P["gp_over_angle"][te] = np.clip(mu_t + np.einsum("k,lkt->lt", bw, X[te] - mu_c), 1e-6, None)
        # learned: ridge on concatenated context profiles (alpha chosen on an inner split)
        Xf = X.reshape(L, -1)
        tri = np.where(tr)[0]; inner = rng.permutation(len(tri)); va = tri[inner[: len(tri) // 5]]; fit = tri[inner[len(tri) // 5:]]
        def pick_alpha(feat):
            sc = []
            for al in (0.1, 1, 10, 100, 1000):
                m = Ridge(alpha=al).fit(feat[fit], Y[fit]); sc.append(np.median(sym_nmse(np.clip(m.predict(feat[va]), 1e-6, None), Y[va])))
            return (0.1, 1, 10, 100, 1000)[int(np.argmin(sc))]
        al = pick_alpha(Xf)
        P["ridge"][te] = np.clip(Ridge(alpha=al).fit(Xf[tr], Y[tr]).predict(Xf[te]), 1e-6, None)
        # the same learner without knowing which angle is which: context order shuffled per location
        Xs = np.stack([X[i, rng.permutation(K)] for i in range(L)]).reshape(L, -1)
        al2 = pick_alpha(Xs)
        P["ridge_angle_blind"][te] = np.clip(Ridge(alpha=al2).fit(Xs[tr], Y[tr]).predict(Xs[te]), 1e-6, None)
        # low-dimensional ridge and a small MLP on PCA features
        pc = PCA(min(40, len(tri) - 1), random_state=0).fit(Xf[tr]); Z = pc.transform(Xf)
        al3 = pick_alpha(Z)
        P["pca_ridge"][te] = np.clip(Ridge(alpha=al3).fit(Z[tr], Y[tr]).predict(Z[te]), 1e-6, None)
        mlp = MLPRegressor(hidden_layer_sizes=(128,), alpha=1e-2, early_stopping=True, max_iter=500, random_state=f).fit(Z[tr], Y[tr] - mu_t)
        P["mlp"][te] = np.clip(mlp.predict(Z[te]) + mu_t, 1e-6, None)
    err = {m: sym_nmse(p, Y) for m, p in P.items()}
    # complex-domain variants (canonically de-sloped estimates)
    Xc = cx[locs][:, ci]; Yc = cx[locs, ti]
    errc = {}
    errc["copy_nearest"] = complex_nmse(Xc[:, int(np.argmin(np.abs(np.array(ctx) - tgt)))], Yc, k)
    # align the context vectors to the first one (scalar phase) before averaging / interpolating
    ph = np.exp(-1j * np.angle(np.einsum("lkt,lt->lk", Xc, np.conj(Xc[:, 0]))))
    Xa = Xc * ph[:, :, None]
    errc["context_mean"] = complex_nmse(Xa.mean(1), Yc, k)
    errc["linear_in_angle"] = complex_nmse(np.einsum("k,lkt->lt", w, Xa), Yc, k)
    pr = np.zeros_like(Yc); gm = np.zeros_like(Yc)
    F = np.concatenate([Xa.real, Xa.imag], -1).reshape(L, -1)
    # targets aligned to the first context vector as well, so the regression target is well defined
    Ya = Yc * np.exp(-1j * np.angle(np.einsum("lt,lt->l", Yc, np.conj(Xc[:, 0]))))[:, None]
    for f in range(NFOLD):
        te = folds == f; tr = ~te
        m = Ridge(alpha=10).fit(F[tr], np.concatenate([Ya[tr].real, Ya[tr].imag], 1))
        o = m.predict(F[te]); pr[te] = o[:, :T] + 1j * o[:, T:]
        gm[te] = Ya[tr].mean(0)
    errc["ridge"] = complex_nmse(pr, Yc, k)
    errc["global_mean"] = complex_nmse(gm, Yc, k)
    return err, errc, info


def run(c, rng):
    d = load(c)
    n = d["n"]; amp = d["amp"].astype(float); cx = d["cx"].astype(complex); rssi = d["rssi"].astype(float); k = d["k"]
    out, perloc = [], {}
    for tasks, idx in [(TASKS, CORE), (TASKS7, list(range(7)))]:
        valid = (n[:, idx] >= MIN_PK).all(1) & ~STATIC
        locs = np.where(valid)[0]
        folds = np.random.default_rng(SEED).permutation(len(locs)) % NFOLD
        # reference levels on exactly these locations
        for ctx, tgt, kind in tasks:
            ti = AI[tgt]
            err, errc, info = run_task(amp, cx, rssi, k, locs, folds, ctx, tgt, rng)
            N = sym_nmse(d["ampT1"][locs, ti].astype(float), d["ampT2"][locs, ti].astype(float))
            perm = rng.permutation(len(locs)); perm = np.where(perm == np.arange(len(locs)), np.roll(perm, 1), perm)
            Lv = sym_nmse(amp[locs, ti], amp[locs[perm], ti])
            Nc = complex_nmse(d["cxA"][locs, ti].astype(complex), d["cxB"][locs, ti].astype(complex), k)
            Lc = complex_nmse(cx[locs, ti], cx[locs[perm], ti], k)
            name = f"{'+'.join(map(str, ctx))}->{tgt}"
            perloc[(c, name)] = err
            for feat, E_, Nn, Ll in [("amplitude", err, N, Lv), ("complex", errc, Nc, Lc)]:
                for m, e in {**E_, "N_noise_floor": Nn, "L_other_location": Ll}.items():
                    s = med_ci(e, locs, n=300)
                    row = dict(cls=c, feature=feat, task=name, K=len(ctx), kind=kind, target=tgt, method=m, n_loc=len(locs), median=s["median"],
                               ci_lo=s["ci_lo"], ci_hi=s["ci_hi"], mean=float(np.mean(e)), p25=s["p25"], p75=s["p75"])
                    if m not in ("N_noise_floor", "L_other_location"):
                        ref = E_["context_mean"]
                        row["frac_locs_better_than_context_mean"] = float(np.mean(e < ref))
                        row["median_ratio_to_context_mean"] = float(np.median(e / ref))
                    out.append(row)
            print(c, name, "done", info["gp_choice"][0], flush=True)
    return out, perloc


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    rows, perloc = [], {}
    for c in ["20MHZ", "HT40"]:
        r, p = run(c, rng); rows += r; perloc.update(p)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(RESULTS, "D2_table.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 2000)
    piv = t[t.feature == "amplitude"].pivot_table(index=["cls", "kind", "K", "task"], columns="method", values="median")
    order = ["N_noise_floor", "global_mean", "copy_nearest", "context_mean", "linear_in_angle", "polarization_fit", "gp_over_angle",
             "ridge", "ridge_angle_blind", "pca_ridge", "mlp", "L_other_location"]
    print(piv[order].to_string(float_format=lambda x: f"{x:.4f}"))
    pivc = t[t.feature == "complex"].pivot_table(index=["cls", "kind", "K", "task"], columns="method", values="median")
    print(pivc.to_string(float_format=lambda x: f"{x:.4f}"))
    piv[order].to_csv(os.path.join(RESULTS, "D2_amplitude_medians.csv")); pivc.to_csv(os.path.join(RESULTS, "D2_complex_medians.csv"))
    # summary by kind and K
    summ = t[t.feature == "amplitude"].groupby(["cls", "kind", "K", "method"]).agg(median=("median", "mean"), frac_better=("frac_locs_better_than_context_mean", "mean"),
                                                                                    ratio=("median_ratio_to_context_mean", "mean")).reset_index()
    summ.to_csv(os.path.join(RESULTS, "D2_summary.csv"), index=False)
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    show = [("N_noise_floor", "k"), ("global_mean", "#7f7f7f"), ("copy_nearest", "#1f77b4"), ("context_mean", "#17becf"), ("linear_in_angle", "#2ca02c"),
            ("polarization_fit", "#bcbd22"), ("gp_over_angle", "#9467bd"), ("ridge", "#d62728"), ("ridge_angle_blind", "#ff9896"), ("mlp", "#8c564b"), ("L_other_location", "#e377c2")]
    for a, c in zip(ax, ["20MHZ", "HT40"]):
        sub = t[(t.cls == c) & (t.feature == "amplitude") & (t.n_loc > 200)]
        tasks = list(dict.fromkeys(sub.task))
        for j, (m, col) in enumerate(show):
            s = sub[sub.method == m].set_index("task").reindex(tasks)
            x = np.arange(len(tasks)) + (j - 5) * 0.07
            a.errorbar(x, s["median"], yerr=[s["median"] - s.ci_lo, s.ci_hi - s["median"]], fmt="o", ms=3, color=col, label=m, lw=1)
        a.set_yscale("log"); a.set_xticks(range(len(tasks))); a.set_xticklabels(tasks, rotation=70, fontsize=7); a.set_title(f"{c}: median shape NMSE on held-out locations (95% CI)"); a.grid(alpha=.3)
    ax[0].legend(fontsize=7, ncol=2); ax[0].set_ylabel("shape NMSE")
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "D2_fewshot.png"), dpi=130)
