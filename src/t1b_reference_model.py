"""T1, exploratory follow-up (written after seeing the T1 result): is the tilt gain only fading?

Compares the measured fade with a model in which every tilt gives a new, unrelated Rayleigh channel with
an exponential delay profile. Its only parameter, the delay spread, is the value already estimated for
these links (results/Q_delay_spread.json), so nothing is fitted here. Gains are over a randomly picked
tilt (the dB average of the five), so a choice that is worth nothing scores 0 dB.

usage: python src/t1b_reference_model.py [NAME=block_power.csv ...]   (extra curves, e.g. simulated rooms)
Reads results/T1_block_power.csv, writes results/T1b_reference_model.json and figures/T1b_tilt_carryover.png."""
import csv, json, os, sys
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import RESULTS, FIGURES, SEED

BLOCK = (6, 24, 45, 67, 86, 107)                               # first tone of each 5 MHz block, as in T1
MID = (np.array(BLOCK) + 7.5) * 0.3125
rng = np.random.default_rng(SEED)


def read(path):
    rows = list(csv.DictReader(open(path))); g = lambda c: np.array([float(r[c]) for r in rows]).reshape(-1, 5)
    B = [np.stack([g(f"block{j}_dbm_t{t}") for j in range(6)], -1) for t in (1, 2)]
    return dict(low=(g("lower_dbm_t1"), g("lower_dbm_t2")), up=(g("upper_dbm_t1"), g("upper_dbm_t2")), blocks=B)


def model(tau_ns, n=20000):
    tone = np.array([t for t in range(128) if 6 <= t < 63 or 67 <= t < 123]); dl = np.arange(0, 8 * tau_ns, 5.0) * 1e-9
    w = np.exp(-dl / (tau_ns * 1e-9)); w /= w.sum(); ph = np.exp(-2j * np.pi * np.outer(dl, (tone - 64) * 312.5e3))
    h = (rng.standard_normal((n, 5, len(dl))) + 1j * rng.standard_normal((n, 5, len(dl)))) * np.sqrt(w / 2)
    P = np.abs(h @ ph) ** 2; d = lambda m: 10 * np.log10(P[..., m].mean(-1)); b = np.stack([d((tone >= s) & (tone < s + 16)) for s in BLOCK], -1)
    return dict(low=(d(tone < 64),) * 2, up=(d(tone > 64),) * 2, blocks=[b, b])


def over_random(choose, score):
    r = score - score.mean(1, keepdims=True)
    return r[np.arange(len(r)), choose.argmax(1)], r.max(1), (choose.argmax(1) == score.argmax(1)).astype(float)


def analyse(d):
    n = len(d["low"][0]); pick = rng.integers(0, n, (2000 if n < 5000 else 200, n)); ci = lambda v: [round(float(x), 2) for x in np.percentile(v[pick].mean(1), [2.5, 97.5])]
    kept, possible, same = over_random(d["low"][0], d["up"][1]); share = kept[pick].mean(1) / possible[pick].mean(1)
    out = dict(n=n, halves=dict(kept_db=round(float(kept.mean()), 2), kept_ci=ci(kept), possible_db=round(float(possible.mean()), 2), share_kept=round(float(kept.mean() / possible.mean()), 2),
               share_ci=[round(float(x), 2) for x in np.percentile(share, [2.5, 97.5])], same_tilt=round(float(same.mean()), 2)), by_separation=[])
    pairs = {}
    for i in range(6):
        for j in range(6):
            pairs.setdefault(round(abs(MID[i] - MID[j]) / 6), []).append((abs(MID[i] - MID[j]), over_random(d["blocks"][0][..., i], d["blocks"][1][..., j])))
    for k in sorted(pairs):
        c, p, s = (np.mean([x[1][q] for x in pairs[k]], 0) for q in range(3))
        out["by_separation"].append(dict(mhz=round(float(np.mean([x[0] for x in pairs[k]])), 1), kept_db=round(float(c.mean()), 2), kept_ci=ci(c), possible_db=round(float(p.mean()), 2), same_tilt=round(float(s.mean()), 3), same_ci=[round(float(v), 3) for v in np.percentile(s[pick].mean(1), [2.5, 97.5])]))
    return out


tau = json.load(open(os.path.join(RESULTS, "Q_delay_spread.json")))["HT40"]["pooled_tau_ns"]
out = {"note": "Exploratory, decided after seeing T1. Gains are over a randomly picked tilt.", "delay_spread_ns": round(tau, 1),
       "measured": analyse(read(os.path.join(RESULTS, "T1_block_power.csv"))), "every_tilt_a_new_channel": analyse(model(tau))}
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1); out[name] = analyse(read(path))
json.dump(out, open(os.path.join(RESULTS, "T1b_reference_model.json"), "w"), indent=1)
for k, v in out.items():
    if isinstance(v, dict): print(k, v["halves"], [(r["mhz"], r["kept_db"], r["same_tilt"]) for r in v["by_separation"]])

style = {"measured": dict(color="#2a6fd6", marker="o", lw=2, label=f"measured ({out['measured']['n']} locations)"),
         "every_tilt_a_new_channel": dict(color="#222222", ls="--", label="model: every tilt a new, unrelated channel"),
         "simulated_room_los": dict(color="#a5a5a0", ls="-", label="simulated room, line of sight"), "simulated_room_nlos": dict(color="#a5a5a0", ls=":", label="simulated room, no line of sight")}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.9))
for name, st in style.items():
    if name not in out: continue
    r = out[name]["by_separation"]; x = [q["mhz"] for q in r]
    for a, y, ci in ((ax[0], "kept_db", "kept_ci"), (ax[1], "same_tilt", "same_ci")):
        v = np.array([q[y] for q in r]); c = np.array([q[ci] for q in r])
        a.errorbar(x, v, [v - c[:, 0], c[:, 1] - v] if name == "measured" else None, capsize=3 if name == "measured" else 0, **st)
ax[0].axhline(0, color="#a5a5a0", lw=0.8); ax[0].text(0, 0.06, "no better than a random tilt", fontsize=8, color="#666660")
ax[1].axhline(0.2, color="#a5a5a0", lw=0.8); ax[1].text(0, 0.21, "chance", fontsize=8, color="#666660"); ax[1].set_ylim(0, 1.05)
ax[0].set_ylabel("Gain of the chosen tilt over a random tilt (dB)"); ax[1].set_ylabel("Share of locations with the same best tilt")
for a in ax: a.set_xlabel("Distance from the 5 MHz block used for the choice (MHz)"); a.spines[["top", "right"]].set_visible(False)
ax[0].legend(frameon=False, fontsize=8); fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "T1b_tilt_carryover.png"), dpi=160)
