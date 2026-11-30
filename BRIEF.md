# CLAUDE.md — Rotational CSI feasibility study (RCSI-AS dataset)

Put this file in the root of the project folder, next to (or one level above) the pcap data.
It is the full brief: what the data is, how to read it, what to test, and how to report.

## 1. Goal

Decide, using an existing dataset only, whether three research ideas are worth new hardware
experiments. This is a **feasibility screen**, not a paper. A clear "no" or "the data cannot
answer this" is a good outcome. Do not tune until something looks positive.

The three ideas (details in section 7):

1. **Few-shot rotational CSI prediction.** Given CSI at a few antenna angles on one link,
   predict CSI at an unseen angle.
2. **Rotation challenge-response PLA** (owner's name: AH-PLA, angle hopping). The verifier
   checks a client at a secret antenna angle. Security rests on an asymmetry: an attacker who
   knows the victim's CSI at one angle cannot predict the others, while the verifier, holding
   several angles, can.
3. **Joint rotation-frequency CSI recovery.** Use CSI from other antenna angles as side
   information to recover CSI in a missing ("punctured") part of the band.

Background the owner already has: the original 2023 project tried to predict CSI at one angle
from CSI at another with neural networks. The error was too large, and the paper pivoted to
anti-spoofing. Working hypothesis for why it failed: the task was ill-posed (one amplitude-only
snapshot carries no angular or polarization information), not badly implemented. Experiment D1
tests that hypothesis directly.

## 2. The dataset

Source: A. Mukherjee, T. Moody, M. Strawn, M. Osti, "Anti-Spoofing for Single-Antenna Devices
using Rotational Channel State Information," ICWMC 2023 (RCSI-AS). Read the paper PDF if it is
in the project folder; sections IV and V define the metric and the published numbers.

Setup, from the paper:

- AP: TP-Link N750 router running OpenWrt. One external antenna is mounted on an SG90 servo
  driven by a Raspberry Pi 3B. The paper states only a single AP antenna was enabled.
- The antenna tilts in a vertical plane about its hinge (paper Fig. 3). 90 degrees is upright;
  0 and 180 are the two horizontal positions.
- CSI receiver: Raspberry Pi 4 (bcm43455c0, one internal antenna) running Nexmon CSI.
- Traffic: a laptop pings the router. The Pi captures frames **transmitted by the AP**, so the
  rotating antenna is on the transmit side of every measured channel.
- 500 experiments. Each experiment is one client (Pi) location; the AP stays put.
  Environments: classrooms, computer labs, offices, moderate human movement.
- Per location: angles 30, 60, 90, 120, 150 degrees. Some locations also have 0 and 180.
- One pcap per (location, angle).

### 2.1 Facts verified on one sample file

Everything in this subsection was measured on a single file, `test3_150.pcap`
(apparently location 3, angle 150). **Treat it as a strong prior, then verify it on the whole
dataset in Experiment A.** If the dataset disagrees, the dataset wins; record the difference.

| Item | Observed |
|---|---|
| Container | classic pcap, little-endian, microsecond timestamps, linktype 1 (Ethernet) |
| Records | 500 records, 26.5 s, median gap 45 ms. 497 usable; 3 records were 4 bytes longer than normal and should be skipped |
| Capture date | October 2022 |
| CSI packets | IPv4/UDP, 10.10.10.10 to 255.255.255.255, dst port 5500, 572-byte frames, 530-byte UDP payload |
| Header variant | new Nexmon format: magic `0x1111`, then RSSI and frame-control bytes |
| Source MAC | one value, `90:f6:52:be:4a:a8` (TP-Link OUI, the AP) |
| Chanspec | `0xd826`: 5 GHz, 40 MHz capture centred on channel 38 (5190 MHz), primary channel 36 |
| Chip field | `0x0065` |
| Core / stream | core 0, spatial stream 0 only |
| CSI size | **128 complex values per packet (40 MHz), not 64** |
| RSSI | -48 to -53 dBm, integer dB, aligned with the same packet (correlation with frame type 0.96 at lag 0) |

The capture is 40 MHz wide, but the AP sends three different PHY formats, identified by the
frame-control byte. They occupy different subcarriers and **must never be mixed**:

| fc byte | Frame type | Share in sample | Format | Occupied indices (after fftshift, 0..127) |
|---|---|---|---|---|
| `0x80`, `0x50`, `0x08` | beacon, probe response, data | 258 + 3 + 1 | 20 MHz, lower half only | 4-31 and 33-60; null at 32; upper half is noise |
| `0x88` | QoS data (the ping replies) | 147 | HT 40 MHz | 6-62 and 67-122; no null at 32 or 96 |
| `0x94` | BlockAck | 88 | non-HT duplicate over 40 MHz | 6-31, 33-58 and 70-95, 97-122; nulls at 32 and 96 |

Index convention used here: after `np.fft.fftshift` on the 128 raw values, index `i` is
subcarrier `i - 64` of the 40 MHz channel. The lower 20 MHz channel is centred on index 32,
the upper on index 96. Subcarrier spacing is 312.5 kHz.

Other measured properties:

- **Junk bins.** Indices 0-3, 63-66 and 125-127 hold constant garbage (values up to 35000)
  that is identical across packets. Always mask them.
- **Gain states.** Raw amplitude scale jumps between discrete levels from packet to packet
  (for beacons, RMS about 1040 or about 770) with identical shape. Amplitude scale alone means
  nothing; compare shapes, or rescale with RSSI (section 4.4).
- **Repeatability.** With the paper's distortion metric (section 5), two packets of the same
  type from the same file give a median of 0.0004 to 0.002 and a 95th percentile of 0.010 to
  0.017. Up to about 1 percent of same-file pairs exceed the paper's 0.03 threshold.
- **Format mismatch.** On shared subcarriers, beacon and BlockAck shapes agree (distortion
  about 0.0001). Beacon and HT40 QoS-data shapes differ systematically (about 0.0135, which is
  20 to 30 times the noise floor). Cause unknown. One possible cause is that HT frames leave
  the AP on more than one chain, which would dilute the rotation effect for that frame type.
- **Single-tone spikes** occur in roughly 10 percent of beacons (one subcarrier far off its
  neighbours). A few packets are grossly corrupted.
- **Phase.** Each packet has a random common phase and a random linear slope across
  subcarriers (beacons: median -0.62 rad per subcarrier, standard deviation 0.28). After
  removing a fitted line, beacons in one file are coherent (median normalized correlation
  0.999, 5th percentile 0.70).
- **Drift.** No measurable drift across the 26 s file (first 30 versus last 30 beacons,
  distortion 0.0002).

Two of the paper's unexplained artifacts are probably this format mix: "CSI recorded for only
half the bandwidth" matches 20 MHz frames inside a 40 MHz capture, and "edges attenuate"
matches the different edge subcarriers of the three formats. Confirm or refute in Experiment A.

### 2.2 Not known yet — find out, do not guess

- Folder layout and naming. The one known name is `test3_150.pcap`, which suggests
  `test<location>_<angle>.pcap`. Verify against the full listing.
- Whether every file uses channel 36/38, 40 MHz, and the new header variant.
- Whether the "single antenna enabled" claim holds for HT data frames.
- Time gap between the angle captures of one location.
- Which frame types the original students used. The paper says "64 subcarriers, 20 MHz."
- Which locations have 0 and 180 degrees.

If a location or angle label cannot be determined with certainty from names or folders, stop
and ask the owner. Do not infer labels from the CSI.

## 3. Reading the pcap files

Reference: https://github.com/seemoo-lab/nexmon_csi (README section "Analyzing the CSI",
`src/csi_extractor.c`, and `utils/matlab/csireader.m`). The layout below was checked against
that source and against the sample file.

UDP payload, all multi-byte fields little-endian:

| Offset | Size | Field |
|---|---|---|
| 0 | 2 | magic `0x1111` (old firmware: 4 bytes `0x11111111`, and then no RSSI or fc) |
| 2 | 1 | RSSI, signed int8, dBm |
| 3 | 1 | frame control, first byte (type and subtype) |
| 4 | 6 | source MAC of the frame that triggered the CSI |
| 10 | 2 | sequence control (sequence number is `value >> 4`; `0xffff` for control frames) |
| 12 | 2 | core and stream: bits 0-2 core, bits 3-5 spatial stream |
| 14 | 2 | chanspec (low byte is the channel number) |
| 16 | 2 | chip identifier |
| 18 | 4 x N | CSI: N pairs of int16 real, int16 imaginary. N = 64, 128 or 256 for 20, 40 or 80 MHz |

The raw CSI is in FFT order (DC first). Apply `np.fft.fftshift` so index 0 is the most negative
subcarrier. The bcm43455c0 uses plain int16 pairs; the packed-float decoding in the Nexmon
repo is for other chips and does not apply.

Reference parser. It was tested on the sample file and on synthetic packets of both header
variants. It uses only the standard library and NumPy.

```python
import struct, numpy as np

def read_nexmon_pcap(path):
    """Parse a Nexmon CSI pcap (bcm43455c0 int16 format). Returns a dict of lists/arrays."""
    d = open(path, "rb").read()
    magic = d[:4]
    if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1"):   end = "<"
    elif magic in (b"\xa1\xb2\xc3\xd4", b"\xa1\xb2\x3c\x4d"): end = ">"
    else: raise ValueError(f"{path}: not classic pcap (pcapng? use dpkt or scapy)")
    ns = magic in (b"\x4d\x3c\xb2\xa1", b"\xa1\xb2\x3c\x4d")
    linktype = struct.unpack(end + "I", d[20:24])[0]
    if linktype != 1: raise ValueError(f"{path}: linktype {linktype}, expected 1 (Ethernet)")
    rows, off = [], 24
    while off + 16 <= len(d):
        ts_s, ts_f, incl, orig = struct.unpack(end + "IIII", d[off:off+16]); off += 16
        f = d[off:off+incl]; off += incl
        if len(f) < 42 or f[12:14] != b"\x08\x00" or f[23] != 17: continue   # IPv4 + UDP only
        u = 14 + (f[14] & 0x0F) * 4
        if struct.unpack(">H", f[u+2:u+4])[0] != 5500: continue               # UDP dst port
        p = f[u+8:]
        if p[:4] == b"\x11\x11\x11\x11":   variant, rssi, fc = "old", None, None
        elif p[:2] == b"\x11\x11":         variant, rssi, fc = "new", struct.unpack("b", p[2:3])[0], p[3]
        else: continue
        mac = p[4:10].hex(":")
        seq, csiconf, chanspec, chip = struct.unpack("<HHHH", p[10:18])
        nsub = (len(p) - 18) // 4
        if nsub not in (64, 128, 256) or len(p) != 18 + 4 * nsub: continue    # odd-length record
        iq = np.frombuffer(p, dtype="<i2", count=2 * nsub, offset=18).astype(np.float64)
        csi = np.fft.fftshift(iq[0::2] + 1j * iq[1::2])                       # index 0 = subcarrier -nsub/2
        rows.append((ts_s + ts_f / (1e9 if ns else 1e6), variant, rssi, fc, mac, seq,
                     csiconf & 0x7, (csiconf >> 3) & 0x7, chanspec, chip, csi))
    keys = ["ts", "variant", "rssi", "fc", "mac", "seq", "core", "ss", "chanspec", "chip", "csi"]
    return {k: (np.stack([r[i] for r in rows]) if k == "csi" and rows else [r[i] for r in rows])
            for i, k in enumerate(keys)}
```

Rules for the reader:

- Count and log every skipped record per file (wrong port, bad magic, odd length).
- Cross-check 5 random files against an independent reader (`csiread.Nexmon` or `CSIKit`,
  both on PyPI). Shapes and values must match after the same fftshift.
- Do not decode band or bandwidth from chanspec bits; the bit layout differs between firmware
  generations. Use the low byte as the channel number, and the payload length for bandwidth.
- Parse once. Cache everything to one file (`cache/csi.h5` or `.npz`) with columns:
  location, angle, file, packet index, timestamp, fc, rssi, seq, chanspec, and the complex
  CSI. All experiments read the cache.

## 4. Preprocessing

### 4.1 Frame classification
Use the fc byte first, then confirm by spectrum: compute mean power in the lower-half and
upper-half occupied indices and check for nulls at 32 and 96. Assign each packet to
`20MHZ`, `HT40`, `DUP40`, or `REJECT`. Report counts per file.

### 4.2 Subcarrier masks
Build one mask per class from section 2.1, always excluding junk bins 0-3, 63-66, 125-127.
Verify the masks empirically on the full dataset (median amplitude per index per class).
Pilot tones (20 MHz: lower-channel subcarriers +-7 and +-21, which are indices 11, 25, 39, 53)
carry valid CSI, because CSI comes from the training field. Keep them, except when reproducing
the paper.

### 4.3 Outlier handling
- Reject a packet if more than 30 percent of its occupied tones are spikes (paper rule).
- Repair isolated spikes with a Hampel filter, window 5 (paper rule).
- Do **not** reject packets on raw amplitude level; that only reflects the gain state.

### 4.4 Amplitude scale
Normalize each packet to unit mean power over its mask. When absolute level matters
(Experiment C), multiply by `10 ** (rssi / 20)`. RSSI is integer dB, so average over many
packets and treat level differences below about 1 dB as unresolved.

### 4.5 Phase
Between packets, the common phase and the linear slope are unobservable. Therefore:
- Within a packet, remove the fitted linear phase (fit on the unwrapped phase, or align the
  strongest delay tap), then remove the mean phase.
- Never interpret the phase difference between two angles as physical. Every complex
  comparison must first align with the best complex scalar and linear phase, or use
  quantities that are invariant to them (power-delay profile, amplitude, subspace rank).

### 4.6 One clean estimate per (location, angle, class)
After sanitizing, average coherently within a file (or take the per-tone median amplitude) to
get a low-noise estimate. Keep the per-packet data too; noise floors need it.

## 5. Paper metric and numbers to reproduce

For two amplitude vectors a and b over N subcarriers:

- alignment ratio `r = sum(a*b) / sum(a*a)`
- curve distortion `eps = sum((r*a - b)**2) / sum((r*a)**2)`
- spoof detection value for a set of angles C: `gamma = max over angles of eps`
- decision threshold 0.03 (below means "same user")

Paper pipeline: 20 MHz, 64 subcarriers; remove null and pilot tones; drop 6 tones from each
end (40 remain); spike rule; half-band rule (drop if the two halves differ in mean power by
more than 10x); Hampel window 5; scale so the maximum amplitude is 1.

Published results (use as a pipeline sanity check, Experiment E0):

| Quantity | Paper value |
|---|---|
| Different locations judged "same", 1 angle | 8.98 % |
| Same, 2 angles (mean over the 10 pairs) | 1.1 % |
| Same, 3 angles | about 0.31 % (accuracy 99.69 %) |
| Same, 5 angles | 0.16 % |
| Same location judged "different", 1 angle | under 5 % |
| Same location judged "different", 3 angles | about 7 % |

The false-negative test took one random packet per location and compared all location pairs.
The false-positive test used more than 4800 same-location packet pairs taken a short time apart.

Useful prior from these numbers: if angles were independent, 2, 3 and 5 angles would give
0.81 %, 0.07 % and 0.0006 %. The published values correspond to only about 1.9, 2.4 and 2.7
effectively independent angles. Something correlates the angles, or correlates location pairs.

## 6. Experiments

Run in order. A and B gate everything else.

### A. Inventory and data audit
1. Build `manifest.csv`: file, location, angle, size, packet counts per class, skipped
   records, channel, header variant, first and last timestamp, source MACs.
2. Report: locations per angle (which have 0 and 180), missing or duplicate files, files with
   unexpected channel, bandwidth or MAC, time gaps between angles within a location.
3. Verify section 2.1 on the full dataset, per class. State which claims held.
4. Check the format-mix explanation for the paper's two artifacts.
5. Chain check: compare rotation sensitivity (distortion between angles at the same location)
   for `20MHZ` versus `HT40` frames. Clearly weaker sensitivity for HT40 suggests more than one
   transmit chain was active for data frames.

Stop and report to the owner if labels are ambiguous, if fewer than about 300 locations have
all five angles, or if section 2.1 is badly wrong.

### B. Noise floor and angular structure
Per class, with location-level bookkeeping, compute the distortion distribution for:

- **N** (noise): same location, same angle, different packets
- **R(d)** (rotation): same location, angles d degrees apart, d = 30 ... 180
- **L** (location): different locations, same angle

Questions:
- Is R(d) between N and L, or the same as L? Does it grow smoothly with d?
- Does R(180) for the 0/180 pair differ from R(d) at other separations? At 0 and 180 the
  antenna axis is the same and only its position differs, so this pair separates the
  polarization effect from the displacement effect.
- Effective number of independent angles, Q_eff: for location pairs, compare
  P(collision at angle j given collision at angle i) with the unconditional rate, and report
  `log(miss rate with C angles) / log(miss rate with 1 angle)`. Raw angle count is not the
  security parameter; Q_eff is.
- Repeat with amplitude features, power-delay profiles, and sanitized complex CSI.

### C. Low-dimensional rotation model
If rotation acted only through polarization, each subcarrier would satisfy
`h(theta) = a*cos(theta) + b*sin(theta)`, so power follows
`|h|^2 = A + B*cos(2*theta) + C*sin(2*theta)` (three real parameters per subcarrier).

1. Scale-free rank test: for each location, stack per-angle power profiles into an
   angles-by-subcarriers matrix. Report the energy fraction in the top 1, 2 and 3 singular
   values. Row scaling does not change rank, so unknown gain does not matter.
2. Null control (required): the same statistic for matrices whose rows come from different
   locations. Narrowband channels are smooth, so even unrelated rows look low-rank.
3. Fit test: with RSSI-scaled power, fit A, B, C on three angles and predict the others.
   Locations with 0 and 180 give seven angles and are the most informative.

### D. Prediction benchmarks
All splits are by location (never put packets from one location in both train and test).
Report every error next to the noise floor N and the cross-location level L from B. Metrics:
paper distortion on amplitude, and NMSE after optimal scalar and linear-phase alignment.

- **D1, one angle to another** (the 2023 task, and the attacker's task in idea 2): map CSI at
  angle X to angle Y across locations. Models: ridge, k-nearest neighbours, a small MLP, a
  small 1-D CNN. Baselines: copy the input, predict the dataset mean profile.
- **D2, few-shot within a link** (the verifier's task): from K = 2, 3, 4 measured angles at a
  location, predict a held-out angle. Methods: linear interpolation in angle, the C-model fit,
  Gaussian-process regression over angle, and a learned model that takes K (angle, CSI) pairs.
  Separate interpolation (predict 90 from 60 and 120) from extrapolation (predict 150 from
  30, 60, 90).
- **D3, asymmetry**: the gap between D2 and D1 at the same target angle.

### E. Authentication re-evaluation
- **E0**: reproduce section 5. Try (a) `20MHZ` frames only and (b) lower-half of all frames, and
  report which matches the published 8.98 %. If neither is within about 2 points, stop and
  report; do not adjust until it matches.
- **E1**: ROC and equal error rate per number of angles, with the threshold chosen on one set
  of locations and tested on another. Do it per frame class.
- **E2**: does the roughly 9 % single-angle collision rate drop with better features (56 tones,
  HT40's 113 tones, power-delay profile, sanitized complex CSI)?
- **E3, simulated informed attacker**: the attacker knows the victim's true CSI at one angle
  and must guess the others with the best D1 model. Report acceptance rate at the other angles.
- **E4, fresh-angle verification**: the verifier enrols K angles and checks a held-out angle
  against its D2 prediction. Report acceptance of the genuine client versus the E3 attacker.

E3 and E4 are simulations on recorded data. They are gating evidence only. They are not an
attack demonstration: replaying real per-angle CSI as a "forgery" is the same comparison
RCSI-AS already made. Say so in the report.

### F. Rotation-aided band recovery
Use `HT40` frames (and `DUP40` as a second check).

1. Hide the upper 20 MHz of the target (location, angle). Recover it from:
   - F-a: the target's own lower 20 MHz only (sparse delay-domain fit, plus a simple learned
     extrapolator);
   - F-b: F-a plus full-band CSI from the other angles at the same location, sharing delay
     support (simultaneous OMP or group-sparse fit);
   - F-c (control): F-b with side information taken from a different location.
2. Repeat hiding the lower 20 MHz, and hiding an interior block.
3. If the owner's punctured-CSI recovery code is in the project, add it as a baseline.

F-b must beat both F-a and F-c to count. This is an analog only: real 802.11be puncturing
removes 20 MHz from 80 MHz or more.

## 7. Decision criteria

| Idea | Supported if | Not supported if | Inconclusive if |
|---|---|---|---|
| 1 | D2 error is well below L and clearly below the copy and mean baselines, on held-out locations, for interpolation at least | D2 is no better than baselines even for interpolation and C shows no structure beyond the null | B shows R(30) already equals L. Then 30-degree steps are too coarse to judge |
| 2 | D1 is at baseline (attacker cannot predict) **and** D2 is clearly better (verifier can), and E4 separates genuine from attacker | D1 predicts well (asymmetry gone), or D2 fails and Q_eff stays near 2-3 | D2 fails only because of angle spacing |
| 3 | F-b beats F-a and F-c by more than the noise floor | F-b is about F-a or about F-c | too few clean HT40 packets per file |

## 8. What this dataset cannot answer

State these limits in the report instead of working around them.

- Bandwidth is 20 or 40 MHz (25 ns, about 7.5 m of delay resolution). Indoor paths are not
  separable, so the per-path rotation model proposed for 160/320 MHz cannot be tested.
- No second fixed antenna. "Rotation versus an extra antenna" cannot be compared.
- Angles are 30 degrees apart. At 5.2 GHz the wavelength is 5.8 cm, and the antenna's centre
  probably moves most of a wavelength per step. A failure to interpolate here does not prove
  failure at fine steps.
- No real attacker transmissions. Nothing here demonstrates a physical forgery.
- Angles at one location were captured at different times. Rotation and time drift are
  confounded unless the audit finds repeat captures.
- The data is 802.11n-era. It says nothing direct about 802.11be or 802.11bn.

## 9. Working rules

- Raw pcaps are read-only. Never move, rename or rewrite them. All outputs go under
  `cache/`, `results/` and `figures/`.
- Python 3.10+, NumPy, SciPy, pandas, scikit-learn, matplotlib, h5py. PyTorch only if D needs
  it. Put code in `src/`, one script per experiment, with fixed random seeds.
- Never mix frame classes in one comparison. Never split train and test within a location.
- Every result is reported with the noise floor N, the cross-location level L, and a sample
  count. Give confidence intervals by bootstrapping over locations.
- Log how many packets each filter removes.
- Negative and inconclusive results are reported as plainly as positive ones. Do not add
  model capacity or tune thresholds to rescue an idea.
- Ask the owner before any run expected to take more than about an hour.

## 10. Deliverable

`results/REPORT.md`, with:

1. Dataset audit summary and every deviation from section 2.1.
2. One table and one or two figures per experiment.
3. A verdict per idea (supported, not supported, inconclusive) with the single number that
   decided it.
4. What a follow-on hardware experiment would need to settle each inconclusive item (angle
   step, bandwidth, receiver).
5. `manifest.csv` and the scripts needed to regenerate every number.
