# Additional analyses requested in review

Locked test bed: 408 links for 40 MHz data frames, 417 for 20 MHz beacons, 76 static-antenna
positions as a baseline. Script `src/r_reviewer_checks.py`; numbers in `R_reviewer_checks.json`;
figure `figures/R_reviewer_checks.png`. Distance is 1 - cos^2 between unit-power amplitude
fingerprints unless stated.

## R1. A harder "unchanged" baseline

The unchanged reference so far compared two halves of one 2 s capture. Here it uses the static
baseline: the same link, antenna untouched, in separate captures 6 to 33 s apart (median 12 s).

| 40 MHz frames | Two halves of one capture | Separate captures, antenna untouched | New orientation |
|---|---|---|---|
| Median distance | 0.00005 | 0.0003 | 0.235 |
| 95th / 99th percentile | 0.0004 / 0.001 | 0.002 / 0.015 | |
| Verifier equal error rate | 0.06 % | 0.5 % | 48.7 % |
| Identification among 76 candidates | 100 % | 99.7 % (four captures enrolled), 99.5 % (one enrolled), 98.7 % (only the capture farthest in time) | 1.7 % (1.3-2.7) |

Beacons: equal error rate 0.3 % / 0.8 % / 49.2 %; identification 99.7 % against 1.8 %.
A verifier set to accept 99 % of genuine separate-capture probes (threshold 0.015) accepts 0.07 %
of genuine links at a new orientation and 0.02 % of impostors.

The harder baseline costs the unchanged case about half a percentage point of equal error rate.
The contrast with re-orientation is unchanged.

## R2. Removing the common profile, and whitening

A profile shared by all links carries 86 % of fingerprint energy (89 % for beacons), which is why
any two fingerprints have a squared cosine near 0.76. Three transforms, all learnt on training
links and applied to held-out links (five folds): subtract the common profile; divide by it and
take the log; subtract it and PCA-whiten (40 components, 25 for beacons). Distance is then
1 - cosine, which is 1.0 for unrelated vectors.

| 40 MHz frames | Same link, other orientation | Different link | AUC | Identification among 81 (chance 1.2 %) |
|---|---|---|---|---|
| Original | 0.238 | 0.244 | 0.52 | 2.1 % |
| Common profile subtracted | 0.983 | 1.007 | 0.52 | 1.8 % |
| Divided by common profile, log | 0.990 | 1.006 | 0.52 | 1.7 % |
| **Subtracted and whitened** | **0.925** | **0.999** | **0.64** | **10.0 % (8.6-11.8)** |

Beacons: 2.1 %, 2.1 % and 4.5 % (3.5-5.7) for the three transforms; whitened AUC 0.53.

**Removing the common profile changes nothing: the two distributions still coincide.**
**Whitening does not: it exposes a weak link-specific component in the 40 MHz frames.** A whitened
matcher identifies the link at a new orientation 10 % of the time, about eight times chance, with
a verifier equal error rate of 40 % (48 % for beacons). This qualifies the statement that no
matcher does better than about 2 %.

Where the information sits and what it tracks:

- **Low-variance fine structure.** Whitened components 1-5 and 6-15 give 2.0 % and 2.3 %;
  components 16-40 alone give 10.2 % (AUC 0.68). The large-scale shape of the fingerprint carries
  nothing; the leak is in small ripples that whitening amplifies.
- **It follows recording time, not only the link.** Whitened distance between *different* links
  grows with how far apart they were recorded: 0.948 for the next position (about a minute
  later), 0.955 at 2-5 positions, 0.969 at 6-20, 0.989 at 21-59, 1.009 at 60 or more. Same-link
  captures, 6-24 s apart, are at 0.916. The plain distance shows no such gradient (0.247 / 0.240 /
  0.242).
- **It does not follow received power.** Different-link whitened distance is 1.00 whatever the
  power difference.
- **Beacons show much less of it** and no recording-time gradient.

Reading: the component behaves like a slowly drifting hardware response (transmit or receive
chain) superimposed on the channel, visible in the 40 MHz frames once the channel-dominated
directions are scaled down. Captures taken close in time share it whether or not they are the
same link. Part of the 10 % therefore reflects that enrolment and probe were recorded seconds
apart, which a real observer enrolling earlier would not have. The data has no long-gap repeat
captures, so how much of it would persist over hours cannot be measured here. It should be
reported as a residual leak with this caveat, not dismissed.

## R3. Reference level: unrelated simulated channels

Rayleigh channels drawn from the IEEE 802.11 TGn tap profiles, sampled on the same tones, same
metric. (Tap tables entered from memory: they reproduce rms delay spreads of 15.6, 33.4 and
50.2 ns for B, C and D. Model C should be 30 ns, so its table needs checking against the standard.)

| Median distance between two unrelated channels | 40 MHz layout | 20 MHz layout |
|---|---|---|
| Model B (15 ns) | 0.209 | 0.127 |
| Model C (30 ns) | 0.273 | 0.204 |
| Model D (50 ns) | 0.300 | 0.245 |
| Exponential profile at the measured 26 ns | 0.250 | 0.176 |
| **Measured, different links** | **0.244** | **0.166** |
| **Measured, same link at another orientation** | **0.235** | **0.161** |

Two different measured links are as far apart as two unrelated simulated channels of the measured
delay spread, and so is one link at two orientations. The absolute level of about 0.24 is what
independent channels give on this tone layout; it is set by the delay spread, not by the hardware.

## R4. Interpolation control

Predicting the fingerprint at 90 degrees. Median distance to the measured fingerprint, 40 MHz
frames, 95 % interval over links.

| Predictor | 60 + 120 -> 90 | 30 + 150 -> 90 |
|---|---|---|
| Interpolate between the link's own 60 and 120 (30 and 150) | 0.177 (0.164-0.194) | 0.183 (0.172-0.202) |
| Interpolate between the same orientations of one unrelated link | 0.196 (0.181-0.212) | 0.182 (0.166-0.195) |
| Interpolate between fingerprints of two unrelated links | 0.191 (0.177-0.204) | 0.187 (0.176-0.201) |
| One neighbouring orientation of the same link | 0.231 | 0.249 |
| One fingerprint of an unrelated link | 0.235 | 0.248 |

Averaging any two fingerprints moves the prediction toward the common profile and lowers the error
from about 0.235 to about 0.19, whether or not they come from the link. The link's own neighbours
do slightly better than unrelated ones at 30 degree distance (0.177 against 0.191, intervals
overlapping) and no better at 60 degrees. Beacons: 0.120 against 0.132. Nearly all of the
apparent interpolation gain is averaging; any same-link contribution is at most about 0.015.

## R5. Filter report

- 424 positions had the antenna re-oriented. The 100-packet rule removed 16 (17 orientation
  captures below 100 usable 40 MHz packets; 3 had none). Kept: 408.
- Dropped and kept links have the same received power: beacon power quartiles -56.3 / -54.1 /
  -50.2 dBm for the dropped links against -55.6 / -54.2 / -52.3 dBm for the kept ones. Capture
  duration is the same (2.1 s). The dropped captures simply contain few data frames.
- Per-link rms delay spread (40 MHz frames): 5th / 25th / 50th / 75th / 95th percentile 14 / 20 /
  27 / 32 / 41 ns. An estimator fed a single 26 ns population returns 15 / 21 / 26 / 31 / 41 ns,
  so the observed spread is that of the estimator. Histogram: 10-15 ns 25 links, 15-20 ns 85,
  20-25 ns 76, 25-30 ns 87, 30-40 ns 110, 40-50 ns 23, above 50 ns 2.

## R6. Capture order and elapsed time

Orientations were captured in increasing order, about 6 s apart, at 393 of 408 links, so angular
separation and elapsed time are confounded by design. Bounds:

- **Static baseline.** With the antenna untouched, median distance is 0.0002 at 6 s, 0.0003 at
  12 s, 0.0004 at 18 s and 0.0004 at 24 s (95th percentiles 0.001 to 0.004). The linear trend is
  0.00009 per second. The 99th percentile over all gaps is 0.015.
- **Share of the effect.** Re-orientation gives a median of 0.235. Elapsed time accounts for
  0.2 % of that at the median and at most 6 % at the 99th percentile of the static baseline.
- **Within the re-oriented set**, distance does not depend on the gap: 0.230 at 6 s, 0.238 at
  12 s, 0.234 at 18 s, 0.236 at 24 s, 0.249 beyond 30 s. A joint regression gives +0.002 per
  30 degrees and +0.0002 per 6 s, both negligible against an intercept of 0.251.
- **The 15 links captured in a different order** show the same adjacent-orientation distance
  (0.255 against 0.228).
- **Drift inside a capture** is 0.00004 to 0.00005 at every orientation, so position in the
  sequence does not matter.

## R7. How many transmit chains were active?

**What the captures can say directly: nothing.** Each record is the receiver chip's report (RSSI,
frame-control byte, source MAC, sequence number, receive core, spatial-stream index, chanspec, chip
id, CSI). There is no radiotap header and no copy of the 802.11 frame, so the MCS index, stream
count and transmit-chain mask are not recorded. All 2.63 M reports carry receive core 0 and stream
index 0, but the extractor was set to report one core and one stream, so that shows what was
reported, not how many chains transmitted.

**Three indirect tests, all consistent with one active chain, the re-oriented one.**

1. **Beacon and data-frame power move together across orientations.** Beacons occupy the lower
   20 MHz, so data-frame power is taken in that band. Regressing the change in data-frame power on
   the change in beacon power across the five orientations of a link gives a slope of 1.01
   (1.00-1.02), correlation 0.99, residual 0.5 dB. A fixed offset of 4.5 dB separates the two
   frame types and does not vary with orientation (0.4 dB within a link). If data frames also left
   by antennas that did not move, their power would vary less than the beacons' and the slope would
   fall below 1. (Comparing against the full 40 MHz power gives a slope of 0.60, but that is the
   band mismatch, not chains.)
2. **Beacon and data-frame fingerprints agree in the same capture.** On the tones both occupy, they
   differ by 0.015 (0.012 to 0.018 at each orientation), against 0.158 between a beacon at one
   orientation and data frames at another. A simulation shows that if fixed chains carried a share
   f of the data frames' power, the difference would be 0.011 at f = 5 %, 0.024 at 10 %, 0.074 at
   33 % and 0.144 at 67 %. Attributing the whole 0.015 to extra chains bounds their share at about
   6 %.
3. **No orientation-invariant component in either frame type.** If a fixed chain carried a share f
   of the power, the same link at two orientations would be closer than two different links: the
   simulated ratio of the two medians is 0.92 at f = 33 %, 0.78 at 50 % and 0.61 at 67 %. Measured:
   0.97 (0.95-1.01) for data frames and 1.02 (0.96-1.08) for beacons. This test is coarse and only
   rules out shares of roughly a third or more.

So the headers cannot confirm it, but beacons and data frames behave as transmissions from the
same single re-oriented antenna, with at most a few percent of data-frame power from anything
else. Whether the MCS changed across orientations cannot be read from the captures; the constant
4.5 dB offset and the stable beacon-to-data shape difference give no sign of a change in transmit
configuration with orientation.

## What changes in the paper's claims

- Unchanged-baseline numbers can be quoted from separate captures (R1); they barely move.
- "Distributions coincide" survives common-profile removal (R2) and matches unrelated simulated
  channels (R3).
- **"No matcher exceeds about 2 %" must be qualified**: a whitened matcher reaches 10 % on the
  40 MHz frames, from low-variance fine structure that also tracks recording time (R2).
- Interpolation gains are averaging (R4). Elapsed time is bounded at a fraction of a percent of
  the effect (R6). The single-active-antenna assumption is supported indirectly (R7).
