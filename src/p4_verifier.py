"""What happens to a CSI-fingerprint verifier when the AP antenna orientation changes?

A verifier accepts a probe if its shape distance to the enrolled fingerprint is below a threshold.
Genuine probes: the same link at an orientation that was not enrolled (nearest of the enrolled
ones is used). Impostor probes: a different link at an enrolled orientation. Reference genuine
probes with no orientation change: the other half of the same capture."""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, CORE, MIN_PK, STATIC

rng = np.random.default_rng(SEED); out = {}
for c in ["HT40", "20MHZ"]:
    d = load(c); ok = (d["n"][:, CORE] >= MIN_PK).all(1) & ~STATIC
    A = d["amp"][ok][:, CORE].astype(float); A1 = d["ampT1"][ok][:, CORE].astype(float); A2 = d["ampT2"][ok][:, CORE].astype(float)
    L = len(A)
    same = sym_nmse(A1, A2).ravel()                                             # genuine, orientation unchanged
    gen_one = np.concatenate([sym_nmse(A[:, i], A[:, j]) for i in range(5) for j in range(5) if i != j])        # one enrolled orientation
    gen_four = np.concatenate([np.min(np.stack([sym_nmse(A[:, a], A[:, b]) for b in range(5) if b != a]), 0) for a in range(5)])  # best of four enrolled
    perm = rng.permutation(L); perm = np.where(perm == np.arange(L), np.roll(perm, 1), perm)
    imp_one = np.concatenate([sym_nmse(A[:, a], A[perm, a]) for a in range(5)])                                  # impostor against one enrolled fingerprint
    imp_four = np.concatenate([np.min(np.stack([sym_nmse(A[perm, a], A[:, b]) for b in range(5) if b != a]), 0) for a in range(5)])
    r = {"n_links": int(L)}
    for name, thr in [("threshold_0.03_(ICWMC)", 0.03), ("threshold_accepting_99.9pct_of_unchanged_genuine", float(np.percentile(same, 99.9)))]:
        r[name] = dict(threshold=thr, genuine_accepted_orientation_unchanged=float(np.mean(same < thr)),
                       genuine_accepted_new_orientation_one_enrolled=float(np.mean(gen_one < thr)),
                       genuine_accepted_new_orientation_four_enrolled=float(np.mean(gen_four < thr)),
                       impostor_accepted_one_enrolled=float(np.mean(imp_one < thr)), impostor_accepted_four_enrolled=float(np.mean(imp_four < thr)))
    # if the verifier loosens the threshold until 90 % / 95 % of genuine new-orientation probes pass, how many impostors pass?
    for q in [50, 90, 95]:
        t1 = float(np.percentile(gen_one, q)); t4 = float(np.percentile(gen_four, q))
        r[f"loosened_to_accept_{q}pct_genuine_new_orientation"] = dict(one_enrolled=dict(threshold=t1, impostor_accepted=float(np.mean(imp_one < t1))),
                                                                       four_enrolled=dict(threshold=t4, impostor_accepted=float(np.mean(imp_four < t4))))
    # equal error rate for new-orientation genuine against impostors
    def eer(g, i):
        ts = np.quantile(np.r_[g, i], np.linspace(0, 1, 2001)); frr = np.array([np.mean(g >= t) for t in ts]); far = np.array([np.mean(i < t) for t in ts])
        k = np.argmin(np.abs(frr - far)); return float((frr[k] + far[k]) / 2)
    r["equal_error_rate"] = dict(orientation_unchanged=eer(same, imp_one), new_orientation_one_enrolled=eer(gen_one, imp_one), new_orientation_four_enrolled=eer(gen_four, imp_four))
    out[c] = r
json.dump(out, open(os.path.join(RESULTS, "P4_verifier.json"), "w"), indent=1); print(json.dumps(out, indent=1))
