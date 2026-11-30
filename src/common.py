"""Shared helpers: paths, Nexmon pcap parser, masks, sanitizing, metrics."""
import os
import struct
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("CSI_DATA_DIR", os.path.join(os.path.dirname(ROOT), "nexmon-test-data"))
CACHE = os.path.join(ROOT, "cache")
RESULTS = os.path.join(ROOT, "results")
FIGURES = os.path.join(ROOT, "figures")
for _d in (CACHE, RESULTS, FIGURES):
    os.makedirs(_d, exist_ok=True)
CACHE_H5 = os.path.join(CACHE, "csi.h5")
SEED = 20221001

# ---------------------------------------------------------------- parser

def read_nexmon_pcap(path):
    """Parse a Nexmon CSI pcap (bcm43455c0 int16 format).

    Returns (dict of lists/arrays, dict of skip counts)."""
    d = open(path, "rb").read()
    magic = d[:4]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):
        end = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"):
        end = ">"
    else:
        raise ValueError(f"{path}: not classic pcap")
    ns = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
    linktype = struct.unpack(end + "I", d[20:24])[0]
    if linktype != 1:
        raise ValueError(f"{path}: linktype {linktype}, expected 1 (Ethernet)")
    skip = dict(records=0, not_ipv4_udp=0, wrong_port=0, bad_magic=0, odd_length=0, truncated=0)
    rows, off = [], 24
    while off + 16 <= len(d):
        ts_s, ts_f, incl, orig = struct.unpack(end + "IIII", d[off:off + 16])
        off += 16
        f = d[off:off + incl]
        off += incl
        skip["records"] += 1
        if len(f) < incl:
            skip["truncated"] += 1
            continue
        if len(f) < 42 or f[12:14] != b"\x08\x00" or f[23] != 17:
            skip["not_ipv4_udp"] += 1
            continue
        u = 14 + (f[14] & 0x0F) * 4
        if struct.unpack(">H", f[u + 2:u + 4])[0] != 5500:
            skip["wrong_port"] += 1
            continue
        p = f[u + 8:]
        if p[:4] == b"\x11\x11\x11\x11":
            variant, rssi, fc = "old", None, None
        elif p[:2] == b"\x11\x11":
            variant, rssi, fc = "new", struct.unpack("b", p[2:3])[0], p[3]
        else:
            skip["bad_magic"] += 1
            continue
        mac = p[4:10].hex(":")
        seq, csiconf, chanspec, chip = struct.unpack("<HHHH", p[10:18])
        nsub = (len(p) - 18) // 4
        if nsub not in (64, 128, 256) or len(p) != 18 + 4 * nsub:
            skip["odd_length"] += 1
            continue
        iq = np.frombuffer(p, dtype="<i2", count=2 * nsub, offset=18).astype(np.float64)
        csi = np.fft.fftshift(iq[0::2] + 1j * iq[1::2])
        rows.append((ts_s + ts_f / (1e9 if ns else 1e6), variant, rssi, fc, mac, seq,
                     csiconf & 0x7, (csiconf >> 3) & 0x7, chanspec, chip, csi, skip["records"] - 1))
    keys = ["ts", "variant", "rssi", "fc", "mac", "seq", "core", "ss", "chanspec", "chip", "csi", "rec"]
    out = {}
    for i, k in enumerate(keys):
        if k == "csi":
            # files may in principle mix nsub; keep list if so
            out[k] = [r[i] for r in rows]
        else:
            out[k] = [r[i] for r in rows]
    return out, skip


# ---------------------------------------------------------------- masks (section 2.1 priors)

JUNK = np.r_[0:4, 63:67, 125:128]
CLASSES = ["20MHZ", "HT40", "DUP40"]
CLS_ID = {"REJECT": 0, "20MHZ": 1, "HT40": 2, "DUP40": 3}


def _mask(idx):
    m = np.zeros(128, bool)
    m[idx] = True
    m[JUNK] = False
    return m


MASKS = {
    "20MHZ": _mask(np.r_[4:32, 33:61]),
    "HT40": _mask(np.r_[6:63, 67:123]),
    "DUP40": _mask(np.r_[6:32, 33:59, 70:96, 97:123]),
}
LOWER = _mask(np.r_[4:32, 33:61])
UPPER = _mask(np.r_[68:96, 97:123])


# ---------------------------------------------------------------- sanitizing

def hampel_amp(a, win=5, nsig=3.0):
    """Hampel filter along last axis over a contiguous list of occupied tones.

    a: (..., N) amplitudes. Returns (repaired, spike_flags)."""
    half = win // 2
    N = a.shape[-1]
    pad = np.pad(a, [(0, 0)] * (a.ndim - 1) + [(half, half)], mode="reflect")
    w = np.stack([pad[..., i:i + N] for i in range(win)], axis=-1)
    med = np.median(w, axis=-1)
    mad = np.median(np.abs(w - med[..., None]), axis=-1) * 1.4826
    spike = np.abs(a - med) > nsig * mad + 1e-12
    out = np.where(spike, med, a)
    return out, spike


def unit_power(x, axis=-1):
    p = np.mean(np.abs(x) ** 2, axis=axis, keepdims=True)
    return x / np.sqrt(np.maximum(p, 1e-30))


def remove_linear_phase(h, k):
    """Remove fitted linear phase and mean phase per packet.

    h: (n, N) complex on tone positions k (N,). Slope estimated from the mean
    adjacent-tone phase increment (robust to wraps), then common phase removed."""
    dk = np.diff(k)
    adj = dk == 1
    inc = np.sum((h[:, 1:] * np.conj(h[:, :-1]))[:, adj], axis=1)
    slope = np.angle(inc)
    kc = k - k.mean()
    h2 = h * np.exp(-1j * slope[:, None] * kc[None, :])
    h2 = h2 * np.exp(-1j * np.angle(np.sum(h2, axis=1)))[:, None]
    return h2, slope


# ---------------------------------------------------------------- metrics

def distortion(a, b):
    """Paper curve distortion. a, b: (..., N) amplitude vectors. Broadcasts."""
    r = np.sum(a * b, axis=-1) / np.sum(a * a, axis=-1)
    ra = r[..., None] * a
    return np.sum((ra - b) ** 2, axis=-1) / np.sum(ra ** 2, axis=-1)


def sym_nmse(a, b):
    """Symmetric shape error 1 - cos^2 between real non-negative vectors."""
    c = np.sum(a * b, axis=-1) ** 2 / (np.sum(a * a, axis=-1) * np.sum(b * b, axis=-1))
    return 1 - c


def complex_nmse(x, y, k, slopes=np.linspace(-0.25, 0.25, 201)):
    """NMSE of y against x after the best complex scalar and linear phase on x.

    x, y: (n, N) complex; k: tone positions. Grid search over residual slope
    (inputs are expected to be already de-sloped) then closed-form scalar."""
    kc = k - k.mean()
    best = np.full(x.shape[0], np.inf)
    ey = np.sum(np.abs(y) ** 2, axis=1)
    ex = np.sum(np.abs(x) ** 2, axis=1)
    xy = np.conj(x) * y
    for s in slopes:
        c = np.abs(np.sum(xy * np.exp(-1j * s * kc)[None, :], axis=1)) ** 2
        best = np.minimum(best, 1 - c / (ex * ey))
    return best


def pdp(h_full, nfft=128):
    """Power-delay profile from a complex vector laid on the 128-bin grid (zeros off-mask)."""
    g = np.fft.ifft(np.fft.ifftshift(h_full, axes=-1), n=nfft, axis=-1)
    p = np.abs(g) ** 2
    return p


def boot_ci(per_loc_values, stat=np.median, n=1000, seed=SEED):
    """Bootstrap CI over locations. per_loc_values: list of arrays (one per location)."""
    rng = np.random.default_rng(seed)
    per = [np.asarray(v) for v in per_loc_values if len(v)]
    L = len(per)
    out = np.empty(n)
    for i in range(n):
        pick = rng.integers(0, L, L)
        out[i] = stat(np.concatenate([per[j] for j in pick]))
    return np.percentile(out, [2.5, 97.5])
