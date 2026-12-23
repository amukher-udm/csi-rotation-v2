"""Experiment T1: does the best antenna tilt at one frequency stay the best at another?

For every usable location, choose the best of the five tilts (30 to 150 degrees) from the power in the
lower 20 MHz of the HT40 frames, then score that tilt on the upper 20 MHz. The gain of a tilt is its
power over the mean power of the five tilts, in dB. Also run with the halves swapped, in 5 MHz blocks
against their separation, with the tilt chosen from beacons, and on the locations where the antenna
did not turn.

The expected values in results/T1_simulated_prediction.json and the reading rule below were written
down before this script was run on the captures.

usage: python src/t1_tilt_carryover.py [--est path/to/est.npz] [--tag NAME] [--all-turn]
Reads cache/est.npz (made by a0_build_cache.py and a1_estimates.py). Writes results/T1_*.json and .csv
and figures/T1_*.png."""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CACHE, RESULTS, FIGURES, MASKS, SEED

TILT = np.array([30, 60, 90, 120, 150])
CORE = [1, 2, 3, 4, 5]                                         # positions of TILT among the seven stored angles
NO_TURN = np.r_[62:66, 384:451, 468:473]                       # servo failures, confirmed by the owner
MIN_HT40, MIN_BEACON = 100, 8
MHZ = 0.3125                                                   # tone spacing
MOSTLY_LASTS, MOSTLY_FADES = 0.80, 0.50                        # reading rule: share of the possible gain kept

db = lambda x: 10 * np.log10(x)


def gain(p):
    """Power of each tilt over the mean of the five tilts, dB. p: (locations, 5)."""
    return db(p) - db(p.mean(1, keepdims=True))


def carry(choose, score):
    """Choose the tilt on `choose`, score it on `score`. Returns per-location columns."""
    i = np.arange(len(choose)); b = choose.argmax(1); g = gain(score)
    return dict(on_spot=gain(choose)[i, b], carried=g[i, b], possible=g.max(1), same=(b == score.argmax(1)).astype(float))


def summary(c, n_boot=2000):
    """Means over locations with 95 % bootstrap intervals (resampling locations)."""
    rng = np.random.default_rng(SEED); n = len(c["carried"]); pick = rng.integers(0, n, (n_boot, n)); out = {"n_locations": n}
    ci = lambda v: [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]
    for k, v in c.items():
        out[k] = round(float(v.mean()), 3); out[k + "_ci"] = ci(v[pick].mean(1))
    share = c["carried"][pick].mean(1) / c["possible"][pick].mean(1)
    out["share_kept"] = round(float(c["carried"].mean() / c["possible"].mean()), 3); out["share_kept_ci"] = ci(share)
    out["share_of_locations_worse_than_average_tilt"] = round(float((c["carried"] < 0).mean()), 3)
    out["share_of_locations_within_1db_of_possible"] = round(float((c["possible"] - c["carried"] < 1).mean()), 3)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--est", default=os.path.join(CACHE, "est.npz")); ap.add_argument("--tag", default="T1")
    ap.add_argument("--all-turn", action="store_true", help="simulated input: no location is excluded as a servo failure"); a = ap.parse_args()
    E = np.load(a.est); assert list(E["angles"][CORE]) == list(TILT)
    n = E["HT40__n"][:, CORE]; loc = np.arange(1, len(n) + 1); enough = (n >= MIN_HT40).all(1); still = np.isin(loc, [] if a.all_turn else NO_TURN)
    tone = np.where(MASKS["HT40"])[0]; low, up = tone < 64, tone > 64

    def tone_power(ok, field):
        """Power per tone (locations, tilts, tones), mW: shape from the CSI, level from the RSSI of the whole 40 MHz frame."""
        s = E[f"HT40__{field}"][ok][:, CORE].astype(float) ** 2
        return s / s.mean(-1, keepdims=True) * 10 ** (E["HT40__rssi"][ok][:, CORE].astype(float) / 10)[..., None]

    out = {"reading_rule": {"mostly_lasts_if_share_kept_at_least": MOSTLY_LASTS, "mostly_fades_if_share_kept_below": MOSTLY_FADES}}
    half = lambda P, m: P[..., m].mean(-1)
    ok = enough & ~still
    # choose on the first half of the packets, score on the second half, so packet noise cannot help the choice
    P1, P2 = tone_power(ok, "ampT1"), tone_power(ok, "ampT2")
    main_c = carry(half(P1, low), half(P2, up))
    out["choose_lower_score_upper"] = summary(main_c)
    out["choose_upper_score_lower"] = summary(carry(half(P1, up), half(P2, low)))
    out["choose_lower_score_lower"] = summary(carry(half(P1, low), half(P2, low)))
    out["choose_whole_40mhz_score_upper"] = summary(carry(P1.mean(-1), half(P2, up)))

    # references: one tilt for every location, another location's choice
    g = gain(half(P2, up)); fixed = int(gain(half(P1, low)).mean(0).argmax()); rng = np.random.default_rng(SEED); b = half(P1, low).argmax(1)
    out["references_on_upper_half"] = dict(
        average_gain_of_a_random_tilt=round(float(g.mean()), 3), best_single_tilt_for_all_locations=int(TILT[fixed]), its_gain=round(float(g[:, fixed].mean()), 3),
        choice_borrowed_from_another_location=round(float(np.mean([g[np.arange(len(g)), rng.permutation(b)].mean() for _ in range(500)])), 3),
        chosen_tilt_counts_30_60_90_120_150=np.bincount(b, minlength=5).tolist())

    # beacons use the lower 20 MHz only and carry their own RSSI, so this choice shares no measurement with the score
    nb = E["20MHZ__n"][:, CORE]; okb = ok & (nb >= MIN_BEACON).all(1); sub = okb[ok]
    bp = 10 ** (E["20MHZ__rssi"][okb][:, CORE].astype(float) / 10)
    out["choose_by_beacon_rssi_score_upper"] = summary(carry(bp, half(P2, up)[sub])); out["choose_by_beacon_rssi_score_lower"] = summary(carry(bp, half(P2, low)[sub]))
    # is the reported RSSI the power of the whole 40 MHz? Compare its lower-half share with the beacon RSSI, within locations
    r = E["HT40__rssi"][okb][:, CORE].astype(float); x = db(half(P2, low)[sub]); y = db(bp); c0 = lambda v: v - v.mean(1, keepdims=True)
    out["rssi_check_residual_db"] = dict(rssi_covers_whole_40mhz=round(float((c0(x) - c0(y)).std()), 3), rssi_covers_lower_half_only=round(float((c0(r) - c0(y)).std()), 3))
    P1l, P2l = (P * (10 ** (E["HT40__rssi"][ok][:, CORE].astype(float) / 10) / half(P, low))[..., None] for P in (P1, P2))
    out["choose_lower_score_upper_if_rssi_covers_lower_half_only"] = summary(carry(half(P1l, low), half(P2l, up)))

    # decay with separation: 16-tone (5 MHz) blocks inside each half, all ordered pairs
    blocks = [np.arange(s, s + 16) for s in (6, 24, 45, 67, 86, 107)]; at = {t: j for j, t in enumerate(tone)}
    idx = [[at[t] for t in bl if t in at] for bl in blocks]; mid = np.array([bl.mean() for bl in blocks]) * MHZ
    B1 = np.stack([P1[..., j].mean(-1) for j in idx], -1); B2 = np.stack([P2[..., j].mean(-1) for j in idx], -1)
    pairs = {}
    for i in range(len(blocks)):
        for j in range(len(blocks)):
            pairs.setdefault(round(abs(mid[i] - mid[j]) / 6), []).append((abs(mid[i] - mid[j]), carry(B1[..., i], B2[..., j])))
    curve = []
    for d in sorted(pairs):
        cc = {k: np.mean([c[k] for _, c in pairs[d]], 0) for k in ("on_spot", "carried", "possible", "same")}
        s = summary(cc); curve.append(dict(separation_mhz=round(float(np.mean([m for m, _ in pairs[d]])), 1), n_pairs=len(pairs[d]), **{k: s[k] for k in ("carried", "carried_ci", "possible", "share_kept", "share_kept_ci", "same", "same_ci")}))
    out["decay_5mhz_blocks"] = curve

    # control: locations where the servo did not turn, so there is nothing to gain
    okc = enough & still
    if okc.sum() > 1:
        out["control_antenna_did_not_turn"] = summary(carry(half(tone_power(okc, "ampT1"), low), half(tone_power(okc, "ampT2"), up)))

    s = out["choose_lower_score_upper"]["share_kept"]
    out["verdict"] = "mostly lasts" if s >= MOSTLY_LASTS else "mostly fades" if s < MOSTLY_FADES else "partly lasts"
    json.dump(out, open(os.path.join(RESULTS, f"{a.tag}_tilt_carryover.json"), "w"), indent=1)
    with open(os.path.join(RESULTS, f"{a.tag}_block_power.csv"), "w") as fh:            # enough to redo every number above without the raw captures
        fh.write("location,tilt,rssi_dbm,beacon_rssi_dbm,lower_dbm_t1,lower_dbm_t2,upper_dbm_t1,upper_dbm_t2," + ",".join(f"block{j}_dbm_t{t}" for t in (1, 2) for j in range(6)) + "\n")
        rs, bs = E["HT40__rssi"][ok][:, CORE], E["20MHZ__rssi"][ok][:, CORE]; q = [db(half(P, m)) for m in (low, up) for P in (P1, P2)]
        for i, l in enumerate(loc[ok]):
            for t in range(5):
                fh.write(f"{l},{TILT[t]},{rs[i, t]:.3f},{bs[i, t]:.3f}," + ",".join(f"{v[i, t]:.3f}" for v in q) + "," + ",".join(f"{db(B[i, t, j]):.3f}" for B in (B1, B2) for j in range(6)) + "\n")
    print(json.dumps(out, indent=1))
    figure(out, a.tag)


def figure(out, tag):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pred = os.path.join(RESULTS, "T1_simulated_prediction.json"); pred = json.load(open(pred)) if os.path.exists(pred) else None
    c = out["decay_5mhz_blocks"]; x = [r["separation_mhz"] for r in c]; blue, grey = "#2a6fd6", "#8a8a85"
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for k, key, name in ((0, "carried", "Gain kept over the average tilt (dB)"), (1, "same", "Locations where the same tilt is best")):
        y = np.array([r[key] for r in c]); e = np.array([r[key + "_ci"] for r in c])
        ax[k].errorbar(x, y, [y - e[:, 0], e[:, 1] - y], color=blue, marker="o", capsize=3, label=f"2023 captures ({out['choose_lower_score_upper']['n_locations']} locations)")
        if pred:
            for room, ls in (("LOS", "-"), ("NLOS", "--")):
                p = pred["rooms"][room]["decay_5mhz_blocks"]; ax[k].plot([r["separation_mhz"] for r in p], [r[key] for r in p], color=grey, ls=ls, label=f"simulation, {'with' if room == 'LOS' else 'no'} line of sight")
        ax[k].set_xlabel("Distance between the two 5 MHz blocks (MHz)"); ax[k].set_ylabel(name); ax[k].spines[["top", "right"]].set_visible(False)
    ax[0].axhline(0, color=grey, lw=0.8); ax[1].set_ylim(0); ax[1].axhline(0.2, color=grey, lw=0.8, ls=":"); ax[1].text(max(x), 0.21, "chance", ha="right", va="bottom", color=grey, fontsize=8); ax[0].legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, f"{tag}_tilt_carryover.png"), dpi=160)


if __name__ == "__main__":
    main()
