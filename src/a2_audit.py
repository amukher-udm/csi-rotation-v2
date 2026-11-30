"""Experiment A: manifest, inventory, verification of the section 2.1 priors, reader cross-check."""
import os, sys, json
import numpy as np, h5py, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *

out = {}
raw = pd.read_csv(os.path.join(CACHE, "manifest_raw.csv"))
st = pd.read_csv(os.path.join(CACHE, "file_stats.csv"))
man = raw.merge(st, on=["file", "location", "angle"])
man["channel"] = man.chanspecs.map(lambda s: ",".join(str(int(k, 16) & 0xFF) for k in json.loads(s)))
man["duration_s"] = man.ts_last - man.ts_first
man = man.sort_values(["location", "angle"])
man.to_csv(os.path.join(RESULTS, "manifest.csv"), index=False)

# ---- inventory
per_loc = man.groupby("location").angle.apply(lambda s: tuple(sorted(s)))
out["n_files"] = len(man); out["n_locations"] = int(per_loc.size)
out["angle_sets"] = {str(k): int(v) for k, v in per_loc.value_counts().items()}
out["locations_with_0_180"] = sorted(int(l) for l, a in per_loc.items() if 0 in a and 180 in a)
out["records_per_file"] = {str(k): int(v) for k, v in man.n_records.value_counts().items()}
out["locations_with_500_record_files"] = sorted(int(x) for x in man[man.n_records < 900].location.unique())
out["skipped_odd_length_total"] = int(man.skip_odd_length.sum())
out["skipped_other_total"] = int(man[["skip_not_ipv4_udp", "skip_wrong_port", "skip_bad_magic", "skip_truncated"]].values.sum())
for c in ["variants", "macs", "chanspecs", "chips", "core_ss", "fc_counts", "nsub_counts"]:
    tot = {}
    for s in man[c]:
        for k, v in json.loads(s).items():
            tot[k] = tot.get(k, 0) + v
    out[c] = tot
for c in CLASSES:
    out[f"{c}_packets_fc"] = int(man[f"n_{c}_fc"].sum()); out[f"{c}_packets_used"] = int(man[f"n_{c}_used"].sum())
    out[f"{c}_median_per_file"] = float(man[f"n_{c}_used"].median())
    out[f"{c}_gain_states_per_file"] = {str(int(k)): int(v) for k, v in man[f"gain_states_{c}"].dropna().value_counts().items()}
    out[f"{c}_outlier_rejected"] = int(man[f"n_{c}_outlier_reject"].sum())
out["fc_spectrum_disagree"] = int(man.n_fc_spec_disagree.sum())
q = man.ht40_half_ratio_db_sd.dropna()
out["HT40_upper_lower_power_ratio_sd_db_within_file"] = dict(median=float(q.median()), p95=float(q.quantile(.95)))

# ---- timing
g = man.sort_values(["location", "ts_first"]).copy()
g["gap"] = g.groupby("location").ts_first.diff()
q = g.gap.dropna()
out["gap_between_angles_s"] = dict(median=float(q.median()), p05=float(q.quantile(.05)), p95=float(q.quantile(.95)), max=float(q.max()))
span = g.groupby("location").apply(lambda d: d.ts_last.max() - d.ts_first.min(), include_groups=False)
out["location_span_s"] = dict(median=float(span.median()), p95=float(span.quantile(.95)), max=float(span.max()))
out["duration_s"] = dict(median=float(man.duration_s.median()), p95=float(man.duration_s.quantile(.95)), max=float(man.duration_s.max()))
ls = g.groupby("location").ts_first.min().sort_index()
d = np.diff(ls.values)
out["gap_between_locations_s"] = dict(median=float(np.median(d)), p05=float(np.percentile(d, 5)), p95=float(np.percentile(d, 95)))
out["capture_days"] = {str(k): int(v) for k, v in pd.to_datetime(ls, unit="s").dt.date.value_counts().sort_index().items()}
out["angle_time_order"] = {str(k): int(v) for k, v in g.groupby("location").angle.apply(tuple).value_counts().items()}
out["repeat_captures_same_angle"] = int(man.duplicated(["location", "angle"]).sum())

# ---- per-class median amplitude per index (mask verification)
h = h5py.File(CACHE_H5, "r")
fc = h["fc"][:]
fig, ax = plt.subplots(3, 1, figsize=(9, 7), sharex=True)
emp = {}
for i, (c, fcs) in enumerate([("20MHZ", (0x80, 0x50)), ("HT40", (0x88,)), ("DUP40", (0x94,))]):
    idx = np.where(np.isin(fc, fcs))[0]
    idx = idx[:: max(1, len(idx) // 20000)]
    a = np.abs(h["csi"][:][idx]) if i == 0 else np.abs(csi_all[idx])
    if i == 0:
        csi_all = h["csi"][:]
        a = np.abs(csi_all[idx])
    med = np.median(a, 0)
    ref = np.median(med[MASKS[c]])
    occ = med > 0.25 * ref
    occ[JUNK] = False
    emp[c] = occ
    out[f"{c}_mask_matches_prior"] = bool((occ == MASKS[c]).all())
    out[f"{c}_mask_diff_indices"] = np.where(occ != MASKS[c])[0].tolist()
    ax[i].semilogy(med + 1, lw=1); ax[i].fill_between(np.arange(128), 1, 1e5, where=MASKS[c], alpha=.12, color="g")
    ax[i].set_ylabel(f"{c}\nmedian |H|"); ax[i].set_ylim(1, 1e5)
ax[2].set_xlabel("index after fftshift (shaded = mask from the brief)")
fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "A_median_amp_per_class.png"), dpi=130); plt.close(fig)
sub = csi_all[::997][:, JUNK]
out["junk_bins_abs_median"] = dict(zip(map(str, JUNK.tolist()), np.round(np.median(np.abs(sub), 0), 1).tolist()))
out["junk_bins_abs_std"] = dict(zip(map(str, JUNK.tolist()), np.round(np.abs(sub).std(0), 1).tolist()))
out["rssi_percentiles_1_50_99"] = np.percentile(h["rssi"][:], [1, 50, 99]).tolist()

# ---- repeatability, drift, phase, format mismatch (from the estimates cache)
e = np.load(os.path.join(CACHE, "est.npz"))
rng = np.random.default_rng(SEED)
for c in CLASSES:
    pk = e[f"{c}__pk"]; n = e[f"{c}__n"]
    okf = n >= 8
    a = pk[okf][:, 0::2].reshape(-1, pk.shape[-1]).astype(float); b = pk[okf][:, 1::2].reshape(-1, pk.shape[-1]).astype(float)
    dd = sym_nmse(a, b)
    out[f"{c}_same_file_packet_pairs"] = dict(n=int(len(dd)), median=float(np.median(dd)), p95=float(np.percentile(dd, 95)), frac_gt_0p03=float((dd > 0.03).mean()))
    t = sym_nmse(e[f"{c}__ampT1"][okf].astype(float), e[f"{c}__ampT2"][okf].astype(float))
    s = sym_nmse(e[f"{c}__ampA"][okf].astype(float), e[f"{c}__ampB"][okf].astype(float))
    out[f"{c}_first_vs_second_half_estimate"] = dict(n=int(len(t)), median=float(np.median(t)), p95=float(np.percentile(t, 95)))
    out[f"{c}_odd_vs_even_estimate"] = dict(n=int(len(s)), median=float(np.median(s)), p95=float(np.percentile(s, 95)))
    dur = (e[f"{c}__t1"] - e[f"{c}__t0"])[okf]
    lg = dur > 20
    if lg.sum() > 5:
        out[f"{c}_first_vs_second_half_long_files_gt20s"] = dict(n=int(lg.sum()), median=float(np.median(t[lg])), p95=float(np.percentile(t[lg], 95)),
                                                                 odd_even_median=float(np.median(s[lg])))
    out[f"{c}_phase"] = dict(slope_median=float(np.nanmedian(e[f"{c}__slope_med"])), slope_sd_median=float(np.nanmedian(e[f"{c}__slope_sd"])),
                             coherence_median=float(np.nanmedian(e[f"{c}__coh_med"])), coherence_p05_median=float(np.nanmedian(e[f"{c}__coh_p05"])))
# HT40 phase step across the centre gap (tones 60..62 vs 67..69) after de-sloping; a systematic
# +-pi/2 here would mean the 40 MHz tone rotation is still in the data
cx = e["HT40__cx"][e["HT40__n"] >= 8]
iht_ = np.where(MASKS["HT40"])[0]
lo3 = cx[:, np.isin(iht_, [60, 61, 62])].mean(1); up3 = cx[:, np.isin(iht_, [67, 68, 69])].mean(1)
step = np.angle(up3 * np.conj(lo3))
out["HT40_centre_phase_step_rad"] = dict(circular_mean=float(np.angle(np.exp(1j * step).mean())), resultant_length=float(np.abs(np.exp(1j * step).mean())),
                                         quartiles=np.percentile(step, [25, 50, 75]).tolist())
# format mismatch on shared tones
i20 = np.where(MASKS["20MHZ"])[0]; iht = np.where(MASKS["HT40"])[0]; idu = np.where(MASKS["DUP40"])[0]
def shared(ca, ia, cb, ib, tones):
    ok = (e[f"{ca}__n"] >= 8) & (e[f"{cb}__n"] >= 8)
    A = e[f"{ca}__amp"][ok][:, np.isin(ia, tones)].astype(float); B = e[f"{cb}__amp"][ok][:, np.isin(ib, tones)].astype(float)
    d = sym_nmse(A, B)
    return dict(n=int(ok.sum()), median=float(np.median(d)), p95=float(np.percentile(d, 95)))
lo = np.r_[6:32, 33:59]
out["format_mismatch_20MHZ_vs_HT40_lower"] = shared("20MHZ", i20, "HT40", iht, lo)
out["format_mismatch_20MHZ_vs_DUP40_lower"] = shared("20MHZ", i20, "DUP40", idu, lo)
out["format_mismatch_HT40_vs_DUP40_all"] = shared("HT40", iht, "DUP40", idu, np.r_[6:32, 33:59, 70:96, 97:123])
# same-format control on the same tones: odd/even split of each class
for c, ii in [("20MHZ", i20), ("HT40", iht)]:
    ok = e[f"{c}__n"] >= 8
    d = sym_nmse(e[f"{c}__ampA"][ok][:, np.isin(ii, lo)].astype(float), e[f"{c}__ampB"][ok][:, np.isin(ii, lo)].astype(float))
    out[f"format_mismatch_control_{c}_odd_even_lower"] = dict(median=float(np.median(d)), p95=float(np.percentile(d, 95)))

# ---- independent reader cross-check (csiread)
try:
    import csiread
    files = sorted(os.listdir(DATA_DIR)); pick = rng.choice(len(files), 5, replace=False)
    res = []
    for j in pick:
        p = os.path.join(DATA_DIR, files[j])
        mine, _ = read_nexmon_pcap(p)
        mc = np.stack(mine["csi"])
        r = csiread.Nexmon(p, chip="43455c0", bw=40, if_report=False); r.read()
        oc = np.asarray(r.csi)[np.array(mine["rec"])]  # csiread keeps the odd-length records; align on record number
        same_shape = oc.shape == mc.shape
        m1 = same_shape and np.array_equal(oc, mc)
        m2 = same_shape and np.array_equal(np.fft.fftshift(oc, axes=1), mc)
        res.append(dict(file=files[j], mine=list(mc.shape), csiread=list(oc.shape), equal_as_is=bool(m1), equal_after_fftshift=bool(m2)))
    out["csiread_crosscheck"] = res
except Exception as ex:
    out["csiread_crosscheck"] = f"failed: {ex!r}"

json.dump(out, open(os.path.join(RESULTS, "A_audit.json"), "w"), indent=1)
for k, v in out.items():
    if k not in ("locations_with_0_180",):
        print(k, ":", v)
