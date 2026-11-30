"""Experiment C: is rotation low-dimensional? Rank test with null control, and the
|h|^2 = A + B cos(2 theta) + C sin(2 theta) fit residual with RSSI-scaled power."""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, med_ci, ANG, CORE, MIN_PK, STATIC


def energy_fracs(M):
    """M: (n, rows, tones). Cumulative energy fraction of the top 1..3 singular values."""
    s = np.linalg.svd(M, compute_uv=False) ** 2
    return np.cumsum(s, axis=1)[:, :3] / s.sum(1, keepdims=True)


def basis(theta_deg):
    t = np.deg2rad(np.asarray(theta_deg, float))
    return np.stack([np.ones_like(t), np.cos(2 * t), np.sin(2 * t)], 1)


def fit_resid(P, theta):
    """Least-squares fit of the 3-parameter model per tone; returns unexplained fraction of the
    variance across angles (after removing the per-tone mean), per matrix."""
    X = basis(theta)
    H = X @ np.linalg.pinv(X)
    R = P - np.einsum("ij,njk->nik", H, P)
    Pc = P - P.mean(1, keepdims=True)
    return (R ** 2).sum((1, 2)) / (Pc ** 2).sum((1, 2))


def run(c, rng):
    d = load(c)
    n = d["n"]
    out = {}
    for label, idx in [("5_angles", CORE), ("7_angles", list(range(7)))]:
        valid = (n[:, idx] >= MIN_PK).all(1) & ~STATIC
        locs = np.where(valid)[0]
        th = ANG[idx]
        shape = d["amp"][locs][:, idx].astype(float) ** 2                 # unit mean power per row
        shapeA = d["ampT1"][locs][:, idx].astype(float) ** 2
        shapeB = d["ampT2"][locs][:, idx].astype(float) ** 2
        gain = 10 ** (d["rssi"][locs][:, idx].astype(float) / 10)
        gain = gain / gain.mean(1, keepdims=True)
        absP = shape * gain[:, :, None]                                   # RSSI-scaled power
        # null: each row from a different random location (same angle slot)
        def null_of(X):
            out_ = np.empty_like(X)
            for r in range(X.shape[1]):
                out_[:, r] = X[rng.permutation(len(X)), r]
            return out_
        r = {"n_locations": int(len(locs))}
        ef = energy_fracs(shape); en = np.concatenate([energy_fracs(null_of(shape)) for _ in range(5)])
        for kk in range(3):
            r[f"energy_top{kk + 1}_real"] = med_ci(ef[:, kk], locs)
            r[f"energy_top{kk + 1}_null"] = med_ci(en[:, kk], np.tile(locs, 5))
        r["residual_beyond_rank3_real"] = med_ci(1 - ef[:, 2], locs)
        r["residual_beyond_rank3_null"] = med_ci(1 - en[:, 2], np.tile(locs, 5))
        # mean-removed version (the common smooth profile dominates otherwise): share of the
        # across-angle variance captured by 1 and 2 components (the model allows 2 after centring)
        cen = lambda X: X - X.mean(1, keepdims=True)
        efc = energy_fracs(cen(shape)); enc = np.concatenate([energy_fracs(cen(null_of(shape))) for _ in range(5)])
        for kk in range(2):
            r[f"centred_energy_top{kk + 1}_real"] = med_ci(efc[:, kk], locs)
            r[f"centred_energy_top{kk + 1}_null"] = med_ci(enc[:, kk], np.tile(locs, 5))
        # noise ceiling: how much of the across-angle variance is measurement noise
        noise = ((shapeA - shapeB) ** 2).sum((1, 2)) / 2 / (cen(shape) ** 2).sum((1, 2))
        r["noise_share_of_across_angle_variance"] = med_ci(noise, locs)
        # 3-parameter fit residual (RSSI-scaled power and unit-power shape)
        r["fit_unexplained_abs_real"] = med_ci(fit_resid(absP, th), locs)
        nullabs = np.concatenate([fit_resid(null_of(shape) * gain[:, :, None], th) for _ in range(5)])
        r["fit_unexplained_abs_null"] = med_ci(nullabs, np.tile(locs, 5))
        r["fit_unexplained_shape_real"] = med_ci(fit_resid(shape, th), locs)
        r["fit_unexplained_shape_null"] = med_ci(np.concatenate([fit_resid(null_of(shape), th) for _ in range(5)]), np.tile(locs, 5))
        # expected unexplained share for angle-independent rows: (rows - 3) / (rows - 1)
        r["fit_unexplained_expected_if_unstructured"] = (len(idx) - 3) / (len(idx) - 1)
        # RSSI across angles
        rs = d["rssi"][locs][:, idx].astype(float)
        r["rssi_range_db_across_angles"] = med_ci(rs.max(1) - rs.min(1), locs)
        r["rssi_by_angle_mean_db"] = dict(zip(map(str, th.tolist()), np.round(rs.mean(0), 2).tolist()))
        r["rssi_minus_location_mean_by_angle_db"] = dict(zip(map(str, th.tolist()), np.round((rs - rs.mean(1, keepdims=True)).mean(0), 2).tolist()))
        X = basis(th); H = X @ np.linalg.pinv(X)
        g = 10 ** (rs / 10); res = g - g @ H.T
        r["rssi_power_fit_unexplained"] = med_ci((res ** 2).sum(1) / ((g - g.mean(1, keepdims=True)) ** 2).sum(1), locs)
        out[label] = r
        if label == "5_angles":
            fig_data = (1 - ef[:, 2], 1 - en[:, 2], fit_resid(absP, th), nullabs)
    return out, fig_data


if __name__ == "__main__":
    rng = np.random.default_rng(SEED)
    out, figs = {}, {}
    for c in ["20MHZ", "HT40"]:
        out[c], figs[c] = run(c, rng)
    json.dump(out, open(os.path.join(RESULTS, "C_model.json"), "w"), indent=1)
    rows = []
    for c in out:
        for lab in out[c]:
            for k, v in out[c][lab].items():
                if isinstance(v, dict) and "median" in v:
                    rows.append(dict(cls=c, angles=lab, quantity=k, **v))
                else:
                    print(c, lab, k, v)
    t = pd.DataFrame(rows); t.to_csv(os.path.join(RESULTS, "C_table.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(t[["cls", "angles", "quantity", "n", "median", "ci_lo", "ci_hi", "p25", "p75"]].to_string(float_format=lambda x: f"{x:.5f}"))
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.6))
    for i, c in enumerate(["20MHZ", "HT40"]):
        a, b, f, g = figs[c]
        ax[2 * i].hist(np.log10(a), 50, alpha=.6, label="same location", density=True); ax[2 * i].hist(np.log10(b), 50, alpha=.6, label="null (rows from different locations)", density=True)
        ax[2 * i].set_title(f"{c}: energy beyond rank 3 (log10)"); ax[2 * i].legend(fontsize=7)
        ax[2 * i + 1].hist(f, 50, alpha=.6, density=True, range=(0, 1)); ax[2 * i + 1].hist(g, 50, alpha=.6, density=True, range=(0, 1))
        ax[2 * i + 1].axvline(0.5, color="k", ls=":"); ax[2 * i + 1].set_title(f"{c}: cos/sin(2theta) fit, unexplained share")
    fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "C_model.png"), dpi=130)
