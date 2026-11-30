"""Rotation as a defence against CSI link fingerprinting: stronger attackers and the link cost.

Setting: an attacker with one sniffer has enrolled the CSI of a static link at some antenna angles
and later sees the same link at a new angle. Can the attacker re-identify (link) it?

Attackers
  A0  raw amplitude-shape matcher (no adaptation)
  A1  received power only (RSSI)
  A2  hand-made rotation-robust statistics (power, delay spread, flatness, notch depth, ...)
  A3  LDA embedding learned on other links (classes = links, within-class = rotation)
  A4  neural embedding trained with a supervised contrastive loss on other links
All learned attackers are trained on training links and tested on held-out links (5 folds), so
they model an adaptive attacker who knows the defence and has collected rotating links elsewhere.
Control: same-angle re-identification (first half of a file enrolled, second half probed)."""
import os, sys, json
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, ANG, CORE, MIN_PK, STATIC, pdp_feat

torch.manual_seed(SEED); torch.set_num_threads(8)
NF = 5


def stats_feats(amp, cx, rssi, c):
    P = pdp_feat(cx, c); P = P / P.sum(-1, keepdims=True)
    N = P.shape[-1]; tap = (np.arange(N)[None, None, :] - P.argmax(-1)[..., None] + N // 2) % N - N // 2
    mu = (P * tap).sum(-1); rms = np.sqrt((P * (tap - mu[..., None]) ** 2).sum(-1))
    pw = amp ** 2
    fc8 = np.array([[np.corrcoef(a[:-8], a[8:])[0, 1] for a in row] for row in amp])
    # aligned PDP: 12 taps starting 2 before the strongest
    idx = (P.argmax(-1)[..., None] + np.arange(-2, 10)) % N
    Pal = np.take_along_axis(P, idx, -1)
    S = np.stack([rssi, rms, P.max(-1), pw.std(-1) / pw.mean(-1), 10 * np.log10(pw.min(-1) / pw.mean(-1)), fc8], -1)
    return S, Pal


def identify(sim_fn, G, Pq):
    """G: (L, n_gallery_angles, F) enrolled, Pq: (L, F) probe. Returns top1, top5, mean normalised rank."""
    S = np.max(np.stack([sim_fn(G[:, j], Pq) for j in range(G.shape[1])]), 0)   # (gallery, probe)
    S = S + 1e-9 * np.random.default_rng(0).standard_normal(S.shape)   # random tie-break (quantised RSSI ties)
    true = np.diag(S); rank = (S > true[None, :]).sum(0)
    return float(np.mean(rank == 0)), float(np.mean(rank < 5)), float(np.mean(rank) / (len(S) - 1))


def verify_auc(sim_fn, X, rng):
    """AUC for 'same link, different angle' against 'different link' pairs. X: (L, 5, F)."""
    L = len(X); pos, neg = [], []
    for i in range(5):
        for j in range(i + 1, 5):
            S = sim_fn(X[:, i], X[:, j])
            pos.append(np.diag(S)); off = S[~np.eye(L, dtype=bool)]; neg.append(rng.choice(off, min(len(off), 20 * L), replace=False))
    pos, neg = np.concatenate(pos), np.concatenate(neg)
    return float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))


cos = lambda A, B: (A / np.linalg.norm(A, axis=1, keepdims=True)) @ (B / np.linalg.norm(B, axis=1, keepdims=True)).T
negdist = lambda A, B: -np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)


class Net(nn.Module):
    def __init__(s, d):
        super().__init__(); s.f = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 32))
    def forward(s, x):
        return nn.functional.normalize(s.f(x), dim=-1)


def supcon(z, y, t=0.1):
    S = z @ z.T / t; eye = torch.eye(len(z), dtype=torch.bool)
    S = S.masked_fill(eye, -1e9); pos = (y[:, None] == y[None, :]) & ~eye
    lp = S - torch.logsumexp(S, 1, keepdim=True)
    return -(lp * pos).sum(1).div(pos.sum(1).clamp(min=1)).mean()


def train_embed(Xtr, epochs=400):
    L, A, F = Xtr.shape
    net = Net(F); opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    X = torch.tensor(Xtr, dtype=torch.float32); y = torch.arange(L).repeat_interleave(A)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(L)
        for b in range(0, L, 64):
            ids = perm[b:b + 64]
            xb = X[ids].reshape(-1, F); yb = y.reshape(L, A)[ids].reshape(-1)
            xb = xb + 0.02 * torch.randn_like(xb)
            loss = supcon(net(xb), yb); opt.zero_grad(); loss.backward(); opt.step()
    net.eval(); return net


def run(c, rng):
    d = load(c); n = d["n"]
    ok = (n[:, CORE] >= MIN_PK).all(1) & ~STATIC
    amp = d["amp"][ok][:, CORE].astype(float); cx = d["cx"][ok][:, CORE]; rssi = d["rssi"][ok][:, CORE].astype(float)
    a1 = d["ampT1"][ok][:, CORE].astype(float); a2 = d["ampT2"][ok][:, CORE].astype(float)
    S, Pal = stats_feats(amp, cx, rssi, c)
    L = len(amp); folds = np.random.default_rng(SEED).permutation(L) % NF
    full = np.concatenate([amp, np.sqrt(Pal) * 3, S], -1)          # everything the attacker can compute
    res = {"n_links": int(L), "held_out_links_per_fold": int(L // NF), "chance_top1": float(NF / L), "chance_top5": float(5 * NF / L)}
    acc = {k: [] for k in ["A0_raw_shape", "A1_power_only", "A2_robust_statistics", "A3_lda", "A4_contrastive_net", "control_same_angle"]}
    auc = {k: [] for k in acc}
    for f in range(NF):
        te = folds == f; tr = ~te
        sc = StandardScaler().fit(S[tr].reshape(-1, S.shape[-1]))
        Sz = sc.transform(S.reshape(-1, S.shape[-1])).reshape(S.shape)
        scf = StandardScaler().fit(full[tr].reshape(-1, full.shape[-1]))
        Fz = scf.transform(full.reshape(-1, full.shape[-1])).reshape(full.shape)
        lda = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(Fz[tr].reshape(-1, Fz.shape[-1]), np.repeat(np.arange(tr.sum()), 5))
        W = lda.scalings_[:, :40]
        Z3 = Fz @ W
        net = train_embed(Fz[tr])
        with torch.no_grad():
            Z4 = net(torch.tensor(Fz.reshape(-1, Fz.shape[-1]), dtype=torch.float32)).numpy().reshape(L, 5, -1)
        reps = {"A0_raw_shape": (amp, cos), "A1_power_only": (rssi[..., None], negdist), "A2_robust_statistics": (Sz, negdist),
                "A3_lda": (Z3, cos), "A4_contrastive_net": (Z4, cos)}
        for k, (X, fn) in reps.items():
            Xt = X[te]
            r = [identify(fn, Xt[:, [b for b in range(5) if b != a]], Xt[:, a]) for a in range(5)]
            acc[k].append(np.mean(r, 0)); auc[k].append(verify_auc(fn, Xt, rng))
        r = [identify(cos, a1[te][:, [a]], a2[te][:, a]) for a in range(5)]
        acc["control_same_angle"].append(np.mean(r, 0))
        S_ = [cos(a1[te][:, a], a2[te][:, a]) for a in range(5)]
        pos = np.concatenate([np.diag(s) for s in S_]); neg = np.concatenate([s[~np.eye(len(s), dtype=bool)] for s in S_])
        auc["control_same_angle"].append(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))], np.r_[pos, neg]))
        print(c, "fold", f, {k: np.round(acc[k][-1], 3).tolist() + [round(auc[k][-1], 3)] for k in acc}, flush=True)
    for k in acc:
        m = np.mean(acc[k], 0); sd = np.std(acc[k], 0)
        res[k] = dict(top1=float(m[0]), top1_sd_over_folds=float(sd[0]), top5=float(m[1]), mean_normalised_rank=float(m[2]),
                      verification_auc=float(np.mean(auc[k])), auc_sd_over_folds=float(np.std(auc[k])))
    # how much does a growing enrolment set help the best attacker? (number of enrolled angles 1..4), raw shape and power
    grow = {}
    for K in [1, 2, 3, 4]:
        r0, r1 = [], []
        for a in range(5):
            oth = [b for b in range(5) if b != a][:K]
            for f in range(NF):
                te = folds == f
                r0.append(identify(cos, amp[te][:, oth], amp[te][:, a])[0]); r1.append(identify(negdist, rssi[te][:, oth][..., None], rssi[te][:, a][:, None])[0])
        grow[K] = dict(raw_shape_top1=float(np.mean(r0)), power_only_top1=float(np.mean(r1)))
    res["top1_vs_number_of_enrolled_angles"] = grow
    # link cost of rotating for privacy (dB relative to the upright position and to the best angle)
    up = rssi[:, 2]; best = rssi.max(1)
    cost = {"uniform_random_angle_vs_upright_db_mean": float((rssi.mean(1) - up).mean()),
            "uniform_random_angle_vs_best_db_mean": float((rssi.mean(1) - best).mean()),
            "p_random_angle_more_than_3db_below_upright": float(np.mean(rssi - up[:, None] < -3)),
            "p_random_angle_more_than_6db_below_upright": float(np.mean(rssi - up[:, None] < -6))}
    srt = np.sort(rssi, 1)[:, ::-1]
    for m in [2, 3]:
        cost[f"random_among_best_{m}_vs_upright_db_mean"] = float((srt[:, :m].mean(1) - up).mean())
        cost[f"random_among_best_{m}_vs_best_db_mean"] = float((srt[:, :m].mean(1) - best).mean())
    res["link_cost"] = cost
    return res


if __name__ == "__main__":
    rng = np.random.default_rng(SEED); out = {}
    for c in ["HT40", "20MHZ"]:
        out[c] = run(c, rng)
    json.dump(out, open(os.path.join(RESULTS, "S2_privacy.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))
