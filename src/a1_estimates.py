"""Classify frames, sanitize, and build one clean estimate per (location, angle, class).

Outputs cache/est.npz and cache/file_stats.csv (per-file class counts and filter log)."""
import os, sys
import numpy as np, h5py, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

ANGLES = [0, 30, 60, 90, 120, 150, 180]
AIDX = {a: i for i, a in enumerate(ANGLES)}
NKEEP = 8  # sanitized packets kept per file and class for packet-level statistics
FC_CLASS = {0x80: "20MHZ", 0x50: "20MHZ", 0x08: "20MHZ", 0x88: "HT40", 0x94: "DUP40"}
EST_FC = {"20MHZ": (0x80, 0x50), "HT40": (0x88,), "DUP40": (0x94,)}  # 0x08 excluded from estimates (see audit)

LO_CORE = np.r_[6:32, 33:59]
UP_CORE = np.r_[70:96, 97:123]


def spectrum_class(csi):
    p = np.abs(csi) ** 2
    pl = p[:, LO_CORE].mean(1) + 1e-9
    pu = p[:, UP_CORE].mean(1) + 1e-9
    # nulls are judged against the neighbouring tones, so a deep fade is not mistaken for a null
    n32 = p[:, 32] / (p[:, [30, 31, 33, 34]].mean(1) + 1e-9)
    n96 = p[:, 96] / (p[:, [94, 95, 97, 98]].mean(1) + 1e-9)
    out = np.zeros(len(csi), np.int8)  # REJECT
    half = pu / pl < 0.005
    both = (pu / pl > 0.01) & (pu / pl < 100)
    out[half & (n32 < 0.02)] = CLS_ID["20MHZ"]
    out[both & (n32 >= 0.02) & (n96 >= 0.02)] = CLS_ID["HT40"]
    out[both & (n32 < 0.02) & (n96 < 0.02)] = CLS_ID["DUP40"]
    return out


def coherent(hn, k):
    """De-slope, align to the file mean, return aligned packets and coherence to mean."""
    h2, slope = remove_linear_phase(hn, k)
    kc = k - k.mean()
    adj = np.diff(k) == 1
    for _ in range(2):
        ref = h2.mean(0)
        g = h2 * np.conj(ref)[None, :]
        ds = np.angle(np.sum((g[:, 1:] * np.conj(g[:, :-1]))[:, adj], axis=1))
        h2 = h2 * np.exp(-1j * ds[:, None] * kc[None, :])
        h2 = h2 * np.exp(-1j * np.angle(np.sum(h2 * np.conj(ref)[None, :], axis=1)))[:, None]
    ref = h2.mean(0)
    coh = np.abs(h2 @ np.conj(ref)) / (np.linalg.norm(h2, axis=1) * np.linalg.norm(ref) + 1e-30)
    return h2, slope, coh


def main():
    rng = np.random.default_rng(SEED)
    h = h5py.File(CACHE_H5, "r")
    fid = h["file_id"][:]
    files = [f.decode() for f in h["files"][:]]
    fc_all, rssi_all, loc_all, ang_all, ts_all = h["fc"][:], h["rssi"][:], h["location"][:], h["angle"][:], h["ts"][:]
    bounds = np.r_[0, np.where(np.diff(fid))[0] + 1, len(fid)]
    nloc = int(loc_all.max())
    E = {}
    for c in CLASSES:
        nt = int(MASKS[c].sum())
        E[c] = dict(
            amp=np.full((nloc, 7, nt), np.nan, np.float32),       # per-tone median amplitude
            ampA=np.full((nloc, 7, nt), np.nan, np.float32),      # odd packets
            ampB=np.full((nloc, 7, nt), np.nan, np.float32),      # even packets
            ampT1=np.full((nloc, 7, nt), np.nan, np.float32),     # first half in time
            ampT2=np.full((nloc, 7, nt), np.nan, np.float32),     # second half in time
            cx=np.full((nloc, 7, nt), np.nan, np.complex64),      # coherent mean
            cxA=np.full((nloc, 7, nt), np.nan, np.complex64),
            cxB=np.full((nloc, 7, nt), np.nan, np.complex64),
            pk=np.full((nloc, 7, NKEEP, nt), np.nan, np.float32),  # sample of sanitized packets (amp)
            pkc=np.full((nloc, 7, NKEEP, nt), np.nan, np.complex64),
            n=np.zeros((nloc, 7), np.int32), rssi=np.full((nloc, 7), np.nan, np.float32),
            rssi_sd=np.full((nloc, 7), np.nan, np.float32),
            rms_raw=np.full((nloc, 7), np.nan, np.float32), coh_med=np.full((nloc, 7), np.nan, np.float32),
            coh_p05=np.full((nloc, 7), np.nan, np.float32), slope_med=np.full((nloc, 7), np.nan, np.float32),
            slope_sd=np.full((nloc, 7), np.nan, np.float32), t0=np.full((nloc, 7), np.nan), t1=np.full((nloc, 7), np.nan))
    stats = []
    for b0, b1 in zip(bounds[:-1], bounds[1:]):
        f = fid[b0]
        loc, ang = int(loc_all[b0]), int(ang_all[b0])
        li, ai = loc - 1, AIDX[ang]
        csi = h["csi"][b0:b1].astype(np.complex128)
        fc, rssi, ts = fc_all[b0:b1], rssi_all[b0:b1], ts_all[b0:b1]
        fcc = np.array([CLS_ID[FC_CLASS.get(int(x), "REJECT")] for x in fc], np.int8)
        spc = spectrum_class(csi)
        row = dict(file=files[f], location=loc, angle=ang, n_fc_other=int((fcc == 0).sum()),
                   n_fc_spec_disagree=int(((fcc != spc) & (fcc != 0)).sum()))
        for c in CLASSES:
            cid = CLS_ID[c]
            row[f"n_{c}_fc"] = int((fcc == cid).sum())
            sel = (fcc == cid) & (spc == cid) & np.isin(fc, EST_FC[c])
            row[f"n_{c}_confirmed"] = int(((fcc == cid) & (spc == cid)).sum())
            m = MASKS[c]
            k = np.where(m)[0].astype(float)
            x = csi[sel][:, m]
            a = np.abs(x)
            ok = a.sum(1) > 0
            row[f"n_{c}_outlier_reject"] = 0
            row[f"n_{c}_used"] = int(ok.sum())
            if ok.sum() < 4:
                continue
            x, a = x[ok], a[ok]
            # AGC: only the shape is meaningful, so every packet is scaled to unit mean power
            scale = np.sqrt(np.mean(a ** 2, axis=1, keepdims=True))
            an = a / scale
            # Packet-level outlier rejection against the per-file median profile (spikes, level
            # steps, corrupted packets). The threshold is robust and has a floor, so it never
            # cuts into the tight core of a file.
            good = np.ones(len(an), bool)
            for _ in range(2):
                med = np.median(an[good], 0)
                r = np.sum((an - med) ** 2, 1) / np.sum(med ** 2)
                r0 = np.median(r[good]); mad = 1.4826 * np.median(np.abs(r[good] - r0))
                good = r <= max(r0 + 6 * mad, 0.01)
            row[f"n_{c}_outlier_reject"] = int((~good).sum())
            row[f"n_{c}_used"] = int(good.sum())
            row[f"resid_med_{c}"] = float(r0)
            if good.sum() < 4:
                continue
            if c == "HT40":
                p = np.abs(csi[sel][ok][good]) ** 2
                row["ht40_half_ratio_db_sd"] = float(np.std(10 * np.log10(p[:, UP_CORE].mean(1) / p[:, LO_CORE].mean(1))))
            an, x, scale = an[good], x[good], scale[good]
            hn, slope, coh = coherent(x / scale, k)
            n = len(an)
            e = E[c]
            e["amp"][li, ai] = np.median(an, 0)
            e["ampA"][li, ai] = np.median(an[0::2], 0)
            e["ampB"][li, ai] = np.median(an[1::2], 0)
            e["ampT1"][li, ai] = np.median(an[: n // 2], 0)
            e["ampT2"][li, ai] = np.median(an[n // 2:], 0)
            e["cx"][li, ai] = hn.mean(0)
            e["cxA"][li, ai] = hn[0::2].mean(0)
            e["cxB"][li, ai] = hn[1::2].mean(0)
            pick = rng.choice(n, min(NKEEP, n), replace=False)
            e["pk"][li, ai, : len(pick)] = an[pick]
            e["pkc"][li, ai, : len(pick)] = hn[pick]
            e["n"][li, ai] = n
            r = rssi[sel][ok][good].astype(float)
            e["rssi"][li, ai] = r.mean(); e["rssi_sd"][li, ai] = r.std()
            e["rms_raw"][li, ai] = np.median(scale)
            e["coh_med"][li, ai] = np.median(coh); e["coh_p05"][li, ai] = np.percentile(coh, 5)
            e["slope_med"][li, ai] = np.median(slope); e["slope_sd"][li, ai] = slope.std()
            tt = ts[sel][ok][good]
            e["t0"][li, ai] = tt.min(); e["t1"][li, ai] = tt.max()
            # gain states: number of distinct raw RMS clusters (ratio > 1.15 apart)
            s = np.sort(scale[:, 0]); row[f"gain_states_{c}"] = int(1 + (s[1:] / s[:-1] > 1.15).sum())
        stats.append(row)
    pd.DataFrame(stats).to_csv(os.path.join(CACHE, "file_stats.csv"), index=False)
    flat = {f"{c}__{k}": v for c in CLASSES for k, v in E[c].items()}
    np.savez(os.path.join(CACHE, "est.npz"), angles=np.array(ANGLES), **flat)
    s = pd.DataFrame(stats)
    print(s.drop(columns=["file", "location", "angle"]).sum())
    print(s[[f"n_{c}_used" for c in CLASSES]].describe())


if __name__ == "__main__":
    main()
