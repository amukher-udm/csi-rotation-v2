"""Are there residual single-tone spikes in the per-file estimates, and do they change the results?"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, CORE, MIN_PK, STATIC

rng = np.random.default_rng(0); out = {}
for c in ["20MHZ", "HT40"]:
    d = load(c); ok = (d["n"][:, CORE] >= MIN_PK).all(1) & ~STATIC
    A = d["amp"][ok][:, CORE].astype(float)
    rep, _ = hampel_amp(A)
    big = np.abs(A - rep) / rep > 0.2            # tone more than 20 % off its 5-tone local median
    pk = d["pk"][ok][:, CORE].astype(float); r2, _ = hampel_amp(pk); b2 = np.abs(pk - r2) / r2 > 0.2
    L = len(A); perm = rng.permutation(L); r = {}
    r["estimates_tones_off_pct"] = float(100 * big.mean()); r["estimates_files_with_any_pct"] = float(100 * big.any(-1).mean())
    r["estimates_worst_tone_share_of_files_pct"] = float(100 * big.reshape(-1, A.shape[-1]).mean(0).max())
    r["single_packets_tones_off_pct"] = float(100 * b2.mean()); r["single_packets_with_any_pct"] = float(100 * b2.any(-1).mean())
    for name, X in [("as_used", A), ("spike_repaired", rep)]:
        r[f"R30_{name}"] = float(np.median(np.concatenate([sym_nmse(X[:, i], X[:, i + 1]) for i in range(4)])))
        r[f"L_{name}"] = float(np.median(np.concatenate([sym_nmse(X[:, i], X[perm, i]) for i in range(5)])))
    out[c] = r
json.dump(out, open(os.path.join(RESULTS, "Q_spike_check.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
