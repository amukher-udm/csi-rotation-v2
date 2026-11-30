"""Held-out-orientation identification versus the number of candidate links, and the
seven-orientation locations (0 to 180 degrees) as a larger-state case. Unlearned matchers only,
so every link can serve as a candidate. Intervals are bootstrapped over links."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, ANG, CORE, MIN_PK, STATIC

rng = np.random.default_rng(SEED); out = {}


def dmats(d, ok, idx):
    amp = d["amp"][ok][:, idx].astype(float); L, A = amp.shape[:2]
    a = amp.reshape(L * A, -1); a /= np.linalg.norm(a, axis=1, keepdims=True)
    D = {"shape": 1 - (a @ a.T) ** 2}
    r = d["rssi"][ok][:, idx].astype(float).reshape(-1); D["power"] = np.abs(r[:, None] - r[None, :])
    cx = d["cx"][ok][:, idx].astype(complex).reshape(L * A, -1); cx /= np.linalg.norm(cx, axis=1, keepdims=True)
    kc = d["k"] - d["k"].mean(); best = np.zeros((L * A, L * A))
    for s in np.linspace(-0.25, 0.25, 101):
        best = np.maximum(best, np.abs((np.conj(cx) * np.exp(-1j * s * kc)[None, :]) @ cx.T) ** 2)
    D["complex"] = 1 - best
    return D, L, A


def ident(Dm, A, links, probe, enrolled):
    pi = links * A + probe
    S = np.min(np.stack([Dm[np.ix_(links * A + b, pi)] for b in enrolled]), 0)
    S = S + 1e-12 * np.random.default_rng(1).standard_normal(S.shape)
    return (S < np.diag(S)[None, :]).sum(0) == 0


for c in ["HT40", "20MHZ"]:
    d = load(c); n = d["n"]
    ok = (n[:, CORE] >= MIN_PK).all(1) & ~STATIC
    D, L, A = dmats(d, ok, CORE)
    res = {"n_links": int(L)}
    for G in [10, 20, 40, 83, 160, 320, L]:
        hits = {m: np.zeros(L) for m in D}; tries = np.zeros(L)
        for rep in range(max(4, int(40 * 83 / G))):
            links = rng.choice(L, G, replace=False)
            for a in range(A):
                enr = [b for b in range(A) if b != a]
                for m in D: hits[m][links] += ident(D[m], A, links, a, enr)
                tries[links] += 1
        r = {"chance": 1 / G}
        for m in D:
            p = hits[m] / np.maximum(tries, 1); bs = [np.mean(p[rng.integers(0, L, L)]) for _ in range(1000)]
            r[m] = dict(top1=float(hits[m].sum() / tries.sum()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                        ratio_to_chance=float(hits[m].sum() / tries.sum() * G))
        res[f"G={G}"] = r
    out[c] = res
    # seven-orientation locations
    idx7 = list(range(7)); ok7 = (n >= MIN_PK).all(1) & ~STATIC
    if ok7.sum() >= 20:
        D7, L7, A7 = dmats(d, ok7, idx7); links = np.arange(L7); r7 = {"n_links": int(L7), "chance": 1 / L7}
        for m in D7:
            per = np.stack([ident(D7[m], A7, links, a, [b for b in range(A7) if b != a]) for a in range(A7)])   # (7, L)
            p = per.mean(0); bs = [np.mean(p[rng.integers(0, L7, L7)]) for _ in range(1000)]
            r7[m] = dict(top1=float(per.mean()), ci95=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                         by_held_out_angle={str(int(ANG[a])): float(per[a].mean()) for a in range(A7)})
        # same links, five-orientation protocol, for a like-for-like comparison
        for m in D7:
            core = [1, 2, 3, 4, 5]
            per = np.stack([ident(D7[m], A7, links, a, [b for b in core if b != a]) for a in core])
            r7[m]["top1_same_links_five_orientations"] = float(per.mean())
        out[c + "_seven_orientations"] = r7
json.dump(out, open(os.path.join(RESULTS, "P3_scaling.json"), "w"), indent=1)
for c in ["HT40", "20MHZ"]:
    print(c, {g: {m: (round(v[m]["top1"], 4), round(v[m]["ratio_to_chance"], 2)) for m in ["shape", "power", "complex"]} for g, v in out[c].items() if g.startswith("G=")})
    if c + "_seven_orientations" in out: print(json.dumps(out[c + "_seven_orientations"]))

INK, MUTED, SURF = "#0b0b0b", "#52514e", "#fcfcfb"; COL = {"complex": "#2a78d6", "shape": "#eb6834", "power": "#1baf7a"}
fig, ax = plt.subplots(figsize=(6.5, 4), facecolor=SURF); ax.set_facecolor(SURF)
r = out["HT40"]; Gs = [int(g[2:]) for g in r if g.startswith("G=")]
for m in ["complex", "shape", "power"]:
    y = [r[f"G={g}"][m]["top1"] for g in Gs]; lo = [r[f"G={g}"][m]["ci95"][0] for g in Gs]; hi = [r[f"G={g}"][m]["ci95"][1] for g in Gs]
    ax.plot(Gs, y, "-o", color=COL[m], lw=2, ms=5, label={"complex": "complex CSI", "shape": "amplitude shape", "power": "received power"}[m]); ax.fill_between(Gs, lo, hi, color=COL[m], alpha=.15, lw=0)
ax.plot(Gs, [1 / g for g in Gs], "--", color=INK, lw=1, label="chance (1 / candidates)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of candidate links", fontsize=9, color=MUTED); ax.set_ylabel("top-1 identification rate", fontsize=9, color=MUTED)
ax.set_title("Identifying a link at an orientation that was not enrolled (40 MHz frames)", fontsize=10, color=INK, loc="left")
ax.grid(color="#e7e6e1", lw=0.6); ax.tick_params(colors=MUTED, labelsize=8); ax.legend(fontsize=8, frameon=False)
for s in ["top", "right"]: ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "P3_scaling.png"), dpi=140, facecolor=SURF)
