"""Audit of the low-change locations (those where CSI barely changes across angle files).

Questions: are the angle files distinct captures (not copied files or reused packets)? Do they
sit in contiguous sessions? How does their cross-file distance grow with time gap, compared with
within-capture drift everywhere else? Are they otherwise ordinary links (RSSI, packet counts)?"""
import os, sys, json, hashlib
import numpy as np, h5py, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, ANG, CORE, MIN_PK, STATIC, STATIC_COUNT

out = {}
man = pd.read_csv(os.path.join(RESULTS, "manifest.csv"))
h = h5py.File(CACHE_H5, "r")
fid = h["file_id"][:]; loc = h["location"][:]; ang = h["angle"][:]; ts = h["ts"][:]; seq = h["seq"][:]; fc = h["fc"][:]
files = [f.decode() for f in h["files"][:]]
bounds = np.r_[0, np.where(np.diff(fid))[0] + 1, len(fid)]
frange = {(int(loc[b0]), int(ang[b0])): (b0, b1) for b0, b1 in zip(bounds[:-1], bounds[1:])}

# ---- accounting for all 500 positions
acc = {}
for c in ["20MHZ", "HT40"]:
    n = E_n = load(c)["n"]
    usable = (n[:, CORE] >= MIN_PK).all(1)
    acc[c] = dict(total=500, low_change=int(STATIC.sum()), low_change_usable=int((usable & STATIC).sum()),
                  other_usable=int((usable & ~STATIC).sum()), not_usable_fewer_than_8_packets_at_some_angle=int((~usable).sum()),
                  not_usable_ids=(np.where(~usable)[0] + 1).tolist())
out["accounting"] = acc
sl = np.where(STATIC)[0] + 1
out["low_change_ids"] = sl.tolist()
out["near_identical_pairs_of_10_histogram"] = {int(k): int(v) for k, v in zip(*np.unique(STATIC_COUNT[STATIC_COUNT >= 0], return_counts=True))}

# ---- 1. are the angle files distinct captures?
def sha(path):
    return hashlib.sha1(open(path, "rb").read()).hexdigest()
dup_files, shared_pkts, ts_overlap, seq_cont = 0, [], 0, []
csi = h["csi"]
def pkt_hashes(b0, b1):
    a = csi[b0:b1]
    return {hashlib.md5(r.tobytes()).hexdigest() for r in a}
def audit(locs_):
    res = dict(n_locations=len(locs_), identical_files=0, file_pairs=0, pairs_with_any_shared_packet=0, max_shared_packet_fraction=0.0,
               time_overlapping_pairs=0, seq_restart_pairs=0)
    for l in locs_:
        A = [a for a in [30, 60, 90, 120, 150] if (l, a) in frange]
        hs = {a: sha(os.path.join(DATA_DIR, f"test{l}_{a}.pcap")) for a in A}
        ph = {a: pkt_hashes(*frange[(l, a)]) for a in A}
        for i in range(len(A)):
            for j in range(i + 1, len(A)):
                a, b = A[i], A[j]; res["file_pairs"] += 1
                res["identical_files"] += hs[a] == hs[b]
                sh = len(ph[a] & ph[b]) / max(1, min(len(ph[a]), len(ph[b])))
                res["pairs_with_any_shared_packet"] += sh > 0; res["max_shared_packet_fraction"] = max(res["max_shared_packet_fraction"], sh)
                ra, rb = frange[(l, a)], frange[(l, b)]
                ta, tb = (ts[ra[0]], ts[ra[1] - 1]), (ts[rb[0]], ts[rb[1] - 1])
                res["time_overlapping_pairs"] += not (ta[1] < tb[0] or tb[1] < ta[0])
    return res
rng = np.random.default_rng(SEED)
others = rng.choice(np.setdiff1d(np.arange(1, 501), sl), 76, replace=False)
out["distinct_capture_check_low_change"] = audit(sl.tolist())
out["distinct_capture_check_76_random_other_locations"] = audit(others.tolist())

# 802.11 sequence numbers of the ping replies: do they keep counting across the angle files?
def seq_progress(l):
    v = []
    for a in [30, 60, 90, 120, 150]:
        b0, b1 = frange[(l, a)]; m = fc[b0:b1] == 0x88
        s = (seq[b0:b1][m] >> 4)
        if len(s): v.append((ts[b0], int(s[0]), int(s[-1])))
    v.sort()
    # sequence counter advance between the end of one file and the start of the next (mod 4096), with time gap
    return [((v[i + 1][1] - v[i][2]) % 4096, v[i + 1][0] - v[i][0]) for i in range(len(v) - 1)]
adv_s = [x for l in sl for x in seq_progress(l)]; adv_o = [x for l in others for x in seq_progress(l)]
out["seq_counter_advance_between_files"] = dict(low_change_median=float(np.median([a for a, _ in adv_s])), other_median=float(np.median([a for a, _ in adv_o])),
                                                 low_change_zero_advance=int(sum(a == 0 for a, _ in adv_s)), n_low_change=len(adv_s))

# ---- 2. session context
m = man.groupby("location").agg(t0=("ts_first", "min"), t1=("ts_last", "max")).reset_index()
m["static"] = STATIC[m.location.values - 1]
m["start"] = pd.to_datetime(m.t0, unit="s")
m = m.sort_values("t0").reset_index(drop=True)
m["gap_from_prev_s"] = m.t0.diff()
blocks = []
run = None
for _, r in m.iterrows():
    if r.static and run is None: run = [r.location, r.location, r.start, r.start, r.gap_from_prev_s]
    elif r.static: run[1], run[3] = r.location, r.start
    elif run is not None:
        blocks.append(dict(first_id=int(run[0]), last_id=int(run[1]), start=str(run[2]), end=str(run[3]), gap_before_block_s=float(run[4]), gap_after_block_s=float(r.gap_from_prev_s)))
        run = None
out["low_change_blocks_in_time_order"] = blocks
out["typical_gap_between_locations_s"] = float(m.gap_from_prev_s.median())

# ---- 3. transitions into and out of the blocks (partial locations)
dH = load("HT40"); A = dH["amp"][:, CORE].astype(float)
iu = np.triu_indices(5, 1)
def pairmat(l):
    a = A[l - 1]; M = sym_nmse(a[:, None, :], a[None, :, :]); return np.round(M, 4).tolist()
edge = {}
for l in [61, 62, 63, 64, 65, 66, 383, 384, 385, 386, 450, 451, 467, 468, 469, 472, 473]:
    edge[l] = dict(low_change=bool(STATIC[l - 1]), near_identical_pairs=int(STATIC_COUNT[l - 1]),
                   adjacent_angle_nmse=[round(float(sym_nmse(A[l - 1, i], A[l - 1, i + 1])), 4) for i in range(4)],
                   rssi_by_angle=np.round(dH["rssi"][l - 1, CORE], 1).tolist())
out["block_edges_HT40"] = edge
# 0 and 180 files in low-change locations that have them
seven = [int(l) for l in sl if (dH["n"][l - 1] >= MIN_PK).all()]
out["low_change_locations_with_0_and_180"] = seven
if seven:
    a7 = dH["amp"][np.array(seven) - 1].astype(float)
    out["low_change_0_180_vs_others_nmse"] = dict(pair_0_30=np.round(sym_nmse(a7[:, 0], a7[:, 1]), 4).tolist(), pair_150_180=np.round(sym_nmse(a7[:, 5], a7[:, 6]), 4).tolist(),
                                                  pair_0_180=np.round(sym_nmse(a7[:, 0], a7[:, 6]), 4).tolist())

# ---- 4. distance versus time gap
t0 = dH["t0"][:, CORE]; n = dH["n"][:, CORE]
us = (n >= MIN_PK).all(1)
rows = []
for tag, mask in [("low_change", us & STATIC), ("other", us & ~STATIC)]:
    L = np.where(mask)[0]
    d = sym_nmse(A[L][:, iu[0]], A[L][:, iu[1]]); dt = np.abs(t0[L][:, iu[0]] - t0[L][:, iu[1]])
    dr = np.abs(dH["rssi"][L][:, CORE][:, iu[0]] - dH["rssi"][L][:, CORE][:, iu[1]])
    for lo, hi in [(0, 9), (9, 15), (15, 21), (21, 30), (30, 1e9)]:
        k = (dt >= lo) & (dt < hi)
        if k.sum():
            rows.append(dict(set=tag, gap_s=f"{lo}-{hi if hi < 1e8 else 'inf'}", n_pairs=int(k.sum()), median_nmse=float(np.median(d[k])), p90_nmse=float(np.percentile(d[k], 90)),
                             median_abs_rssi_change_db=float(np.median(dr[k]))))
within = sym_nmse(dH["ampT1"][:, CORE][us].astype(float), dH["ampT2"][:, CORE][us].astype(float)).ravel()
rows.append(dict(set="within one capture (first vs second half, about 1 s)", gap_s="1", n_pairs=int(len(within)), median_nmse=float(np.median(within)), p90_nmse=float(np.percentile(within, 90))))
out["nmse_vs_time_gap_HT40"] = rows

# ---- 5. are the low-change links otherwise ordinary?
rs = dH["rssi"][:, CORE]
cmp = {}
for tag, mask in [("low_change", us & STATIC), ("other", us & ~STATIC)]:
    cmp[tag] = dict(n=int(mask.sum()), rssi_dbm_quartiles=np.round(np.percentile(rs[mask].mean(1), [25, 50, 75]), 1).tolist(),
                    packets_per_file_median=float(np.median(dH["n"][mask][:, CORE])),
                    shape_flatness_cv_median=float(np.median((A[mask] ** 2).std(-1) / (A[mask] ** 2).mean(-1))),
                    gain_states_gt1_share=float(np.mean(man[man.location.isin(np.where(mask)[0] + 1) & man.angle.isin([30, 60, 90, 120, 150])].gain_states_HT40 > 1)))
out["low_change_vs_other_links"] = cmp
# distribution gap: how separated are the two populations? (number of near-identical pairs per location)
allpair = sym_nmse(A[us][:, iu[0]], A[us][:, iu[1]])
med = np.median(allpair, 1)
out["per_location_median_cross_angle_nmse"] = dict(low_change_max=float(med[STATIC[us]].max()), other_min=float(med[~STATIC[us]].min()),
                                                    other_p01=float(np.percentile(med[~STATIC[us]], 1)), n_between_0p005_and_0p03=int(((med > 0.005) & (med < 0.03)).sum()))
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.hist(np.log10(med[~STATIC[us]]), 60, alpha=.7, label="other locations"); ax.hist(np.log10(med[STATIC[us]]), 30, alpha=.7, label="low-change locations")
ax.set_xlabel("log10 median cross-angle shape NMSE per location (HT40)"); ax.set_ylabel("locations"); ax.legend()
fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "P1_low_change_separation.png"), dpi=130)
json.dump(out, open(os.path.join(RESULTS, "P1_exclusion_audit.json"), "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
