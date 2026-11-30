"""How do the recorded links compare with the IEEE 802.11n (TGn) channel models in delay spread?

TGn rms delay spreads: A 0 ns (flat), B 15 ns, C 30 ns, D 50 ns, E 100 ns, F 150 ns.

Estimator: the correlation of per-tone power across frequency lag. For a Rayleigh channel with
an exponential power-delay profile of rms delay spread tau, the power correlation at frequency
separation df is 1 / (1 + (2 pi df tau)^2). Each link gives five nearly independent realisations
(the five antenna angles), which are pooled. The estimator is calibrated by pushing synthetic
channels of known tau through exactly the same tone grid and the same code, so finite-band bias
and estimator spread are accounted for. Synthetic channels use an exponential profile with the
TGn rms values (and an optional Rician first tap); the TGn cluster tables are not reproduced."""
import os, sys, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from b_structure import load, CORE, MIN_PK, STATIC

DF = 312.5e3
LAGS = np.arange(1, 25)
TAUS = np.array([5, 10, 15, 20, 25, 30, 40, 50, 65, 80, 100, 150]) * 1e-9
rng = np.random.default_rng(SEED)


def power_corr(P, k):
    """P: (links, realisations, tones) per-tone power. Returns (links, lags) correlation of power at
    tone lags LAGS, pooled over realisations, using only tone pairs exactly `lag` apart."""
    X = P / P.mean(-1, keepdims=True)
    Xc = X - X.mean(-1, keepdims=True)
    var = (Xc ** 2).mean((-1, -2))
    out = np.empty((len(P), len(LAGS)))
    for i, lag in enumerate(LAGS):
        a = np.where(np.isin(k + lag, k))[0]; b = np.searchsorted(k, k[a] + lag)
        out[:, i] = (Xc[:, :, a] * Xc[:, :, b]).mean((-1, -2)) / var
    return out


def synth(tau, n_links, n_real, k, kfac=0.0):
    """Exponential PDP, 5 ns tap spacing out to 10 tau, Rayleigh taps, optional Rician first tap."""
    d = np.arange(0, max(10 * tau, 50e-9), 5e-9)
    p = np.exp(-d / tau); p /= p.sum()
    g = (rng.standard_normal((n_links, n_real, len(d))) + 1j * rng.standard_normal((n_links, n_real, len(d)))) * np.sqrt(p / 2)
    if kfac > 0:
        g *= np.sqrt(1 / (1 + kfac)); g[..., 0] += np.sqrt(kfac / (1 + kfac))
    f = (k - 64) * DF
    H = g @ np.exp(-2j * np.pi * np.outer(d, f))
    return np.abs(H) ** 2


def fit_tau(C, table):
    """Nearest calibrated curve (least squares over lags), then parabolic refinement on log tau."""
    err = ((C[:, None, :] - table[None, :, :]) ** 2).sum(-1)
    return err.argmin(1), err


out = {}
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for ci, c in enumerate(["HT40", "20MHZ"]):
    d = load(c); n = d["n"]; k = d["k"].astype(int)
    ok = (n[:, CORE] >= MIN_PK).all(1) & ~STATIC
    P = d["amp"][ok][:, CORE].astype(float) ** 2
    C = power_corr(P, k)
    # calibration tables: mean estimator output for each tau (Rayleigh) and its spread for 5 realisations
    dense = np.geomspace(4e-9, 200e-9, 60)
    table = np.stack([power_corr(synth(t, 1500, 5, k), k).mean(0) for t in dense])
    idx, _ = fit_tau(C, table); tau_hat = dense[idx]
    r = {"n_links": int(ok.sum()), "tau_hat_ns_percentiles_5_25_50_75_95": np.round(np.percentile(tau_hat * 1e9, [5, 25, 50, 75, 95]), 1).tolist()}
    # pooled estimate (all links together): fit the mean correlation curve
    pooled = dense[((C.mean(0)[None, :] - table) ** 2).sum(1).argmin()]
    r["pooled_tau_ns"] = float(pooled * 1e9)
    # what would the estimator report if EVERY link were one TGn model? (estimator spread for 5 realisations)
    ref = {}
    for name, t in [("B_15ns", 15e-9), ("C_30ns", 30e-9), ("D_50ns", 50e-9), ("E_100ns", 100e-9)]:
        Cs = power_corr(synth(t, len(P), 5, k), k); th = dense[fit_tau(Cs, table)[0]] * 1e9
        ref[name] = np.round(np.percentile(th, [5, 25, 50, 75, 95]), 1).tolist()
    r["estimator_output_if_all_links_were_one_model_ns_5_25_50_75_95"] = ref
    # classify each link by the nearest model's rms (log scale), boundaries at geometric means
    b = [np.sqrt(15 * 30), np.sqrt(30 * 50), np.sqrt(50 * 100)]
    t_ns = tau_hat * 1e9
    lower = np.sqrt(5 * 15)
    r["share_nearest_model"] = {"flatter_than_B(<8.7ns)": float(np.mean(t_ns < lower)), "B_15ns": float(np.mean((t_ns >= lower) & (t_ns < b[0]))),
                                "C_30ns": float(np.mean((t_ns >= b[0]) & (t_ns < b[1]))), "D_50ns": float(np.mean((t_ns >= b[1]) & (t_ns < b[2]))),
                                "E_100ns_or_more": float(np.mean(t_ns >= b[2]))}
    # same classification for a synthetic population that is entirely model C or D (how blurred is it?)
    for name, t in [("C_30ns", 30e-9), ("D_50ns", 50e-9)]:
        th = dense[fit_tau(power_corr(synth(t, len(P), 5, k), k), table)[0]] * 1e9
        r[f"share_nearest_model_if_all_{name}"] = {"B": float(np.mean((th >= lower) & (th < b[0]))), "C": float(np.mean((th >= b[0]) & (th < b[1]))),
                                                   "D": float(np.mean((th >= b[1]) & (th < b[2]))), "E+": float(np.mean(th >= b[2])), "flat": float(np.mean(th < lower))}
    # Rician sensitivity: a line-of-sight component lowers power variation; report the K factor proxy
    X = P / P.mean(-1, keepdims=True)
    cv = X.std(-1).mean(1)                                   # per link, mean over angles; Rayleigh gives about 1 before band-limiting
    cv_ref = {name: float((lambda S: (S / S.mean(-1, keepdims=True)).std(-1).mean())(synth(t, 800, 5, k))) for name, t in [("B", 15e-9), ("C", 30e-9), ("D", 50e-9)]}
    cv_ref_k = {f"C_30ns_K={kf}": float((lambda S: (S / S.mean(-1, keepdims=True)).std(-1).mean())(synth(30e-9, 800, 5, k, kf))) for kf in [1, 3, 10]}
    r["power_variation_cv_across_tones"] = dict(measured_quartiles=np.round(np.percentile(cv, [25, 50, 75]), 3).tolist(), rayleigh_reference=cv_ref, rician_reference=cv_ref_k)
    r["coherence_bandwidth_MHz_at_0p5_power_corr_pooled"] = float(np.interp(0.5, C.mean(0)[::-1], (LAGS * DF / 1e6)[::-1])) if C.mean(0).min() < 0.5 else None
    out[c] = r
    a = ax[ci]
    a.plot(LAGS * DF / 1e6, C.mean(0), "k-o", ms=3, label="measured, mean over links")
    a.fill_between(LAGS * DF / 1e6, np.percentile(C, 25, 0), np.percentile(C, 75, 0), color="k", alpha=.12, label="measured, quartiles")
    for name, t, col in [("B 15 ns", 15e-9, "#1f77b4"), ("C 30 ns", 30e-9, "#2ca02c"), ("D 50 ns", 50e-9, "#d62728"), ("E 100 ns", 100e-9, "#9467bd")]:
        a.plot(LAGS * DF / 1e6, power_corr(synth(t, 1500, 5, k), k).mean(0), color=col, label=f"model {name} (same estimator)")
    a.set_title(f"{c}: power correlation across frequency"); a.set_xlabel("frequency separation (MHz)"); a.set_ylabel("correlation"); a.grid(alpha=.3); a.legend(fontsize=7)
    if c == "HT40":
        ax[2].hist(np.log10(t_ns), 40, alpha=.7, color="k")
        for v, lab in [(15, "B"), (30, "C"), (50, "D"), (100, "E")]:
            ax[2].axvline(np.log10(v), color="r", ls=":"); ax[2].text(np.log10(v), ax[2].get_ylim()[1] * 0.9, lab, color="r")
        ax[2].set_xlabel("log10 estimated rms delay spread per link (ns), HT40"); ax[2].set_ylabel("links")
fig.tight_layout(); fig.savefig(os.path.join(FIGURES, "Q_delay_spread.png"), dpi=130)
json.dump(out, open(os.path.join(RESULTS, "Q_delay_spread.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
