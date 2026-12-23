"""Same shape statistics as run_rotation_sim.m, on the 408 capture locations (stick wiper, 5.19 GHz)."""
import json, os, sys, numpy as np
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(R, "src"))
from common import MASKS
E = np.load(sys.argv[1]); C = [1, 2, 3, 4, 5]; n = E["HT40__n"][:, C]; loc = np.arange(1, len(n) + 1)
ok = (n >= 100).all(1) & ~np.isin(loc, np.r_[62:66, 384:451, 468:473])
a = E["HT40__amp"][ok][:, C].astype(float); a /= np.sqrt((a ** 2).mean(-1, keepdims=True))
z = a - a.mean((0, 1)); v = (z ** 2).mean()
nm = lambda p, q: 1 - (p * q).sum(-1) ** 2 / ((p ** 2).sum(-1) * (q ** 2).sum(-1))
L = np.median(nm(a, np.roll(a, 1, 0)))
out = dict(n_locations=int(ok.sum()), shape_correlation={str(30 * k): round(float((z[:, :-k] * z[:, k:]).mean() / v), 3) for k in (1, 2, 3, 4)},
           change_30deg_over_other_location=round(float(np.median(nm(a[:, :-1], a[:, 1:])) / L), 3))
h = {}
for D, me, un in ((60, [0, 2, 4], [1, 3]),):
    p = np.stack([(z[:, 0] + z[:, 2]) / 2, (z[:, 2] + z[:, 4]) / 2], 1); h[f"straight_line_{D}"] = round(float(1 - ((z[:, un] - p) ** 2).sum() / (z[:, un] ** 2).sum()), 3)
out["share_explained"] = h
json.dump(out, open(os.path.join(R, "results", "RS_real_reference.json"), "w"), indent=1); print(json.dumps(out, indent=1))
