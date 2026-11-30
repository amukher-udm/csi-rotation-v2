"""Held-out-orientation link identification with link-level uncertainty, on the filtered set and
on all usable positions, plus the checks the external reviews asked for.

Protocol: a link is one transmitter-receiver geometry (one receiver position; the AP is fixed).
The observer enrols K orientations of every candidate link and probes with an orientation that is
NOT enrolled. Gallery size is fixed at G = 83 candidate links. Folds are disjoint by location;
anything tuned (the power/shape weight) is tuned on training locations only.

Matchers: amplitude shape, received power, combined power+shape, complex CSI (after the best
scalar and linear phase), power-delay profile. Reference: shuffled links (labels permuted)."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, ANG, CORE, MIN_PK, STATIC, pdp_feat, pdp_nmse

G, NF, NREP = 83, 5, 20


def dist_mats(c, d, ok, with_complex):
    """Pairwise distances between (link, angle) items. Returns dict name -> D[(L,5),(L,5)]."""
    amp = d["amp"][ok][:, CORE].astype(float); L = len(amp)
    a = amp.reshape(L * 5, -1); a = a / np.linalg.norm(a, axis=1, keepdims=True)
    D = {"shape": 1 - (a @ a.T) ** 2}
    r = d["rssi"][ok][:, CORE].astype(float).reshape(-1)
    D["power"] = np.abs(r[:, None] - r[None, :])
    if with_complex:
        cx = d["cx"][ok][:, CORE].astype(complex).reshape(L * 5, -1); k = d["k"]; kc = k - k.mean()
        cxn = cx / np.linalg.norm(cx, axis=1, keepdims=True)
        best = np.zeros((L * 5, L * 5))
        for s in np.linspace(-0.25, 0.25, 101):
            best = np.maximum(best, np.abs((np.conj(cxn) * np.exp(-1j * s * kc)[None, :]) @ cxn.T) ** 2)
        D["complex"] = 1 - best
        P = pdp_feat(d["cx"][ok][:, CORE], c).reshape(L * 5, -1)
        bestp = np.full((L * 5, L * 5), np.inf)
        for sh in range(-4, 5):
            q = np.roll(P, sh, axis=1); qn = q / np.linalg.norm(q, axis=1, keepdims=True); pn = P / np.linalg.norm(P, axis=1, keepdims=True)
            bestp = np.minimum(bestp, 1 - (qn @ pn.T) ** 2)
        D["delay_profile"] = bestp
    return D, L


def identify(Dm, L, links, probe_angle, enrolled):
    """Dm: (L*5, L*5) distance. links: candidate link indices. Returns per-link correct (bool) and rank."""
    pi = links * 5 + probe_angle
    S = np.min(np.stack([Dm[np.ix_(links * 5 + b, pi)] for b in enrolled]), 0)     # (gallery, probe)
    S = S + 1e-12 * np.random.default_rng(1).standard_normal(S.shape)
    true = np.diag(S)
    return (S < true[None, :]).sum(0)


def run_set(c, d, ok, tag, rng, with_complex):
    D, L = dist_mats(c, d, ok, with_complex)
    grp = STATIC[ok]
    folds = np.random.default_rng(SEED).permutation(L) % NF
    names = list(D) + ["power+shape", "shuffled_links"]
    hits = {m: np.zeros(L) for m in names}; tries = np.zeros(L); weights = []
    per_angle = {m: np.zeros(5) for m in names}; per_angle_n = np.zeros(5)
    sc_shape = np.median(D["shape"]); sc_pow = np.median(D["power"])
    def comb(w): return (1 - w) * D["shape"] / sc_shape + w * D["power"] / sc_pow
    for f in range(NF):
        te = np.where(folds == f)[0]; tr = np.where(folds != f)[0]
        # tune the weight on training locations (galleries of G drawn from the training set)
        best_w, best = 0.0, -1
        for w in np.linspace(0, 1, 11):
            Dc = comb(w); acc = []
            for rep in range(4):
                links = rng.choice(tr, G, replace=False)
                acc += [np.mean(identify(Dc, L, links, a, [b for b in range(5) if b != a]) == 0) for a in range(5)]
            if np.mean(acc) > best: best, best_w = np.mean(acc), w
        weights.append(float(best_w)); Dc = comb(best_w)
        for rep in range(NREP):
            links = rng.choice(te, min(G, len(te)), replace=False)
            perm = rng.permutation(len(links))
            for a in range(5):
                enr = [b for b in range(5) if b != a]
                for m in names:
                    if m == "shuffled_links":
                        rk = identify(D["shape"], L, links, a, enr); S_ok = (rk[perm] == 0) & False  # placeholder, replaced below
                        # shuffled reference: probe i is scored against the gallery entry of a random other link
                        pi = links * 5 + a
                        S = np.min(np.stack([D["shape"][np.ix_(links * 5 + b, pi)] for b in enr]), 0)
                        claimed = S[perm, np.arange(len(links))]
                        okm = (S < claimed[None, :]).sum(0) == 0
                    else:
                        Dm = Dc if m == "power+shape" else D[m]
                        okm = identify(Dm, L, links, a, enr) == 0
                    hits[m][links] += okm; per_angle[m][a] += okm.sum()
                tries[links] += 1; per_angle_n[a] += len(links)
    res = {"n_links": int(L), "gallery_size": int(min(G, L // NF)), "chance_top1": float(1 / min(G, L // NF)), "tuned_power_weight_per_fold": weights}
    for m in names:
        p = hits[m] / np.maximum(tries, 1)                       # per-link accuracy over its probes
        bs = [np.mean(p[rng.integers(0, L, L)]) for _ in range(2000)]
        res[m] = dict(correct=int(hits[m].sum()), total=int(tries.sum()), top1=float(hits[m].sum() / tries.sum()),
                      ci95_link_bootstrap=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      links_ever_identified_share=float(np.mean(hits[m] > 0)),
                      top1_by_held_out_angle={str(int(ANG[CORE[a]])): float(per_angle[m][a] / per_angle_n[a]) for a in range(5)})
        if grp.any():
            res[m]["top1_low_change_links"] = float(hits[m][grp].sum() / tries[grp].sum()); res[m]["top1_other_links"] = float(hits[m][~grp].sum() / tries[~grp].sum())
            res[m]["n_low_change_links"] = int(grp.sum())
    # verification AUC (same link / other orientation versus different link), link-bootstrap interval
    for m in list(D) + ["power+shape"]:
        Dm = comb(float(np.median(weights))) if m == "power+shape" else D[m]
        T = Dm.reshape(L, 5, L, 5)
        iu = np.triu_indices(5, 1)
        pos = np.stack([T[np.arange(L), i, np.arange(L), j] for i, j in zip(*iu)], 1)          # (L, 10)
        oth = rng.integers(0, L - 1, (L, 40)); oth = oth + (oth >= np.arange(L)[:, None])
        ai, aj = rng.integers(0, 5, (L, 40)), rng.integers(0, 5, (L, 40))
        neg = T[np.arange(L)[:, None], ai, oth, aj]                                              # (L, 40)
        def auc(ix): return roc_auc_score(np.r_[np.ones(pos[ix].size), np.zeros(neg[ix].size)], -np.r_[pos[ix].ravel(), neg[ix].ravel()])
        bs = [auc(rng.integers(0, L, L)) for _ in range(300)]
        res[m]["verification_auc"] = float(auc(np.arange(L))); res[m]["auc_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    # number of enrolled orientations K = 1..4 (shape, power, combined), probe never enrolled
    curve = {}
    for K in [1, 2, 3, 4]:
        acc = {m: [] for m in ["shape", "power", "power+shape"]}
        for f in range(NF):
            te = np.where(folds == f)[0]; Dc = comb(weights[f])
            for rep in range(6):
                links = rng.choice(te, min(G, len(te)), replace=False)
                for a in range(5):
                    enr = list(rng.choice([b for b in range(5) if b != a], K, replace=False))
                    for m in acc:
                        acc[m].append(np.mean(identify(Dc if m == "power+shape" else D[m], L, links, a, enr) == 0))
        curve[K] = {m: float(np.mean(v)) for m, v in acc.items()}
    res["top1_vs_enrolled_orientations"] = curve
    return res, D, L


if __name__ == "__main__":
    rng = np.random.default_rng(SEED); out = {}; keep = {}
    for c in ["HT40", "20MHZ"]:
        d = load(c); n = d["n"]; usable = (n[:, CORE] >= MIN_PK).all(1)
        for tag, ok in [("filtered", usable & ~STATIC), ("all_usable", usable)]:
            res, D, L = run_set(c, d, ok, tag, rng, with_complex=(tag != "low_change_only"))
            out[f"{c}_{tag}"] = res
            if tag == "all_usable":
                # how much of the all-usable result comes from the low-change links
                pass
            if c == "HT40" and tag == "filtered": keep = (D, L, d, ok)
            print(c, tag, {m: (round(v["top1"], 4), [round(x, 4) for x in v["ci95_link_bootstrap"]], round(v.get("verification_auc", float("nan")), 3)) for m, v in res.items() if isinstance(v, dict) and "top1" in v}, flush=True)
    json.dump(out, open(os.path.join(RESULTS, "P2_identification.json"), "w"), indent=1)
    # distribution figure (HT40, filtered): within capture, cross-orientation same link, different link
    D, L, d, ok = keep
    T = D["shape"].reshape(L, 5, L, 5); iu = np.triu_indices(5, 1)
    cross = np.concatenate([T[np.arange(L), i, np.arange(L), j] for i, j in zip(*iu)])
    diff = T[np.triu_indices(L, 1)[0], 0, np.triu_indices(L, 1)[1], 0]
    within = sym_nmse(d["ampT1"][ok][:, CORE].astype(float), d["ampT2"][ok][:, CORE].astype(float)).ravel()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    bins = np.linspace(-6, 0, 90)
    for v, lab in [(within, "within one capture (split half)"), (cross, "same link, other orientation"), (diff, "different link, same orientation")]:
        ax.hist(np.log10(np.maximum(v, 1e-6)), bins, alpha=.55, density=True, label=lab)
    ax.set_xlabel("log10 shape distance (1 - cos^2), HT40, filtered set"); ax.set_ylabel("density"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "P2_distance_distributions.png"), dpi=130)
    out["distance_overlap_HT40_filtered"] = dict(cross_orientation_quartiles=np.percentile(cross, [25, 50, 75]).tolist(), different_link_quartiles=np.percentile(diff, [25, 50, 75]).tolist(),
                                                 within_capture_quartiles=np.percentile(within, [25, 50, 75]).tolist(),
                                                 share_of_cross_orientation_below_different_link_median=float(np.mean(cross < np.median(diff))))
    json.dump(out, open(os.path.join(RESULTS, "P2_identification.json"), "w"), indent=1)
    print(json.dumps(out["distance_overlap_HT40_filtered"]))
    for k in out:
        if "top1_vs_enrolled_orientations" in out[k]: print(k, out[k]["top1_vs_enrolled_orientations"], out[k]["tuned_power_weight_per_fold"])
