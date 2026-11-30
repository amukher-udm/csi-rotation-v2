# Idea 1 feasibility report: few-shot rotational CSI prediction (RCSI-AS dataset)

Scope: idea 1 only, with the data audit it depends on (experiments A, B, C and D2 of the brief).
Ideas 2 and 3 (D1, D3, E, F) have not been run.

## Verdict

**Idea 1 is not supported at the 30-degree angle spacing of this dataset, and the dataset cannot
say whether it would work at finer spacing (inconclusive for the idea itself).**

The number that decides it: rotating the antenna by one 30-degree step changes the CSI shape
almost as much as moving the client to a different location. For beacons, the median shape error
between two angles 30 degrees apart is **R(30) = 0.151** (95 % CI 0.140 to 0.160), against
**L = 0.165** (0.162 to 0.169) between different locations and a noise floor of **N = 0.0001**.
R does not grow with separation; it is already saturated at the first step.

Consistent with that, no few-shot predictor does better than ignoring the link entirely. On
held-out locations, predicting 90 degrees from 60 and 120 degrees gives 0.120 with linear
interpolation, 0.090 with a learned ridge model, and 0.090 with the **dataset-mean profile**,
which uses no measurement of the link at all. All are about 1000 times the noise floor.

This matches the brief's "inconclusive" condition (R(30) already equals L, so 30-degree steps are
too coarse) together with its "not supported" evidence (D2 no better than baselines, C shows no
structure beyond the null).

## Metric and preprocessing

The students' pipeline from sections 4 and 5 of the brief was not recreated. What was done instead:

- **Parser.** The brief's reference parser with per-reason skip counts. Cross-checked on 5 random
  files against `csiread`; values are identical after the same fftshift.
- **Frame class.** By frame-control byte, confirmed by spectrum (upper/lower half power, and nulls
  at indices 32 and 96 judged against neighbouring tones so a deep fade is not mistaken for a null).
- **Masks.** The brief's per-class masks, verified against the median amplitude per index over the
  whole dataset. They match exactly for all three classes.
- **Scale.** Every packet is scaled to unit mean power over its mask. Nexmon does not report AGC
  gain (nexmon_csi issues #93, #125), so only shape is used; RSSI is used only in experiment C.
- **Outliers.** Nexmon captures contain spikes and sudden level changes (issue #233). Packets are
  compared with the per-file median profile and rejected if their residual is beyond a robust
  threshold (median + 6 MAD, with a floor of 0.01). This removed 3.2 % of beacons and 2.0 % of
  HT40 packets. No per-tone repair is applied; the per-file estimate is a per-tone median.
- **Phase.** Per packet, the linear phase slope (from adjacent-tone phase increments) and the
  common phase are removed; packets are then aligned to the file mean and averaged coherently.
- **One estimate per (location, angle, class)**: per-tone median amplitude and coherent complex
  mean, plus split-half estimates for the noise floor.
- **Metric.** Shape NMSE = 1 - cos^2 between two profiles. It is scale-invariant and, for small
  values, equal to the paper's curve distortion. The complex version takes the best complex scalar
  and linear phase first.

Other Nexmon quirks checked: narrower frames inside a wider capture appear as empty blocks
(issue #322; confirmed, see A); guard and null bins hold arbitrary values (issues #158, #272;
confirmed and masked); CSI does not reproduce across sessions (issue #158; here all angles of a
location were captured within about 30 s, see A).

## A. Data audit

| Item | Result |
|---|---|
| Files | 2,672, all named `test<location>_<angle>.pcap`, no duplicates, no ambiguous labels |
| Locations | 500; 414 with 30/60/90/120/150, 86 with 0 and 180 as well (ids 1 to 86) |
| Container, MAC, chanspec, chip, core/stream, header variant | identical in every packet: classic pcap, `90:f6:52:be:4a:a8`, `0xd826`, `0x0065`, core 0 / stream 0, new header, 128 tones |
| CSI packets | 2,629,510 parsed; 10,990 records skipped (all the 4-bytes-too-long kind, about 4 per file); nothing else skipped |
| Usable locations (all five angles, at least 8 packets each) | 493 for beacons, 491 for HT40, before the exclusion below |

Deviations from section 2.1 of the brief (which was measured on one file):

1. **Files hold 1000 records over about 2 s**, not 500 over 26 s. Only locations 1 to 9 have
   500-record files, and a few 0/150/180 files in the first 86 locations run 20 to 100 s.
2. **The frame mix is very different.** 94 % of packets are HT40 QoS data (median 952 usable per
   file). Beacons and probe responses are 5.4 % (median 21 per file). BlockAck (DUP40) is 0.5 % and
   absent from most files; only one location has it at all five angles, so DUP40 is unusable.
3. **Junk bins are not constant across packets** (bins 0 to 3 vary a lot), but they are junk and
   are masked as the brief says.
4. Everything else held: masks, gain states (17 % of files for beacons and 28 % for HT40 show two AGC levels), phase
   slopes (median -0.71 rad per tone for beacons), within-file coherence (median 0.9997), no drift
   within a file (first versus second half: 0.00009), and the format mismatch (beacon versus HT40
   on shared tones 0.014; beacon versus BlockAck 0.0001).

Additional findings:

- **Timing.** The angles of one location were captured about 6 s apart, in increasing angle order
  for 484 of 500 locations; a whole location takes about 30 s. Locations follow each other about
  70 s apart, over three days (10, 11 and 16 October 2022). There are no repeat captures of the
  same (location, angle).
- **76 locations show no rotation effect at all** (ids 62 to 65, 384 to 450, 468 to 472; listed in
  `A_no_rotation_locations.csv`). In these, the five angle files are indistinguishable: median
  shape error 0.0003, RSSI change 0.04 dB, against 0.15 and 3 dB elsewhere. The clean block
  structure points to the servo or antenna not moving during those sessions. Labels were not
  changed; these locations are **excluded from every rotation analysis** and used instead as a
  repeat-capture control. They show that a static link reproduces to 0.0003 over 6 to 25 s, so
  time drift does not explain the rotation effect. If they were left in, 15 % of the data would
  look perfectly predictable for the wrong reason.
- **HT40 phase.** The upper 20 MHz carries a constant phase step of about 1.9 rad relative to the
  lower half (consistent with the 40 MHz tone rotation plus a fixed offset). It does not affect
  amplitude or aligned complex comparisons; it is removed before computing power-delay profiles.
- **The paper's two artifacts.** "CSI for only half the bandwidth" is fully explained by 20 MHz
  frames inside the 40 MHz capture. "Edges attenuate" matches the class-dependent edge tones.
- **Chain check.** Rotation sensitivity is not weaker for HT40 than for beacons (R(30)/L is 0.92
  for HT40 and 0.91 for beacons), so there is no sign that extra transmit chains dilute the
  rotation effect for data frames. The beacon/HT40 shape mismatch is real but small (0.014).

After the exclusion, 417 locations (beacons) and 415 (HT40) have all five angles, above the
brief's threshold of 300. Figure: `figures/A_median_amp_per_class.png`.

## B. Noise floor and angular structure

Median shape NMSE of per-file estimates, with 95 % bootstrap CIs over locations.
N = same file, split halves. R(d) = same location, angles d apart. L = different locations, same
angle.

| Class, feature | N | R(30) | R(60) | R(90) | R(120) | L |
|---|---|---|---|---|---|---|
| Beacon 20 MHz, amplitude (417 loc) | 0.0001 | 0.151 (0.140-0.160) | 0.163 | 0.160 | 0.156 | 0.165 (0.162-0.169) |
| Beacon 20 MHz, power-delay profile | 0.00003 | 0.116 | 0.125 | 0.118 | 0.116 | 0.125 |
| Beacon 20 MHz, complex | 0.0003 | 0.269 | 0.303 | 0.287 | 0.264 | 0.302 |
| HT40, amplitude (415 loc) | 0.00005 | 0.223 (0.214-0.234) | 0.235 | 0.232 | 0.228 | 0.243 (0.240-0.246) |
| HT40, power-delay profile | <0.00001 | 0.235 | 0.233 | 0.248 | 0.238 | 0.243 |
| HT40, complex | 0.00001 | 0.449 | 0.462 | 0.458 | 0.454 | 0.478 |

Sample counts: 1,830 pairs for R(30) down to 579 for R(120) (beacons); about 62,000 pairs for L.

- **R(d) is not between N and L; it sits at L.** R(30) is 91 to 94 % of L for every feature, and
  more than 1000 times N.
- **R does not grow with d.** 30, 60, 90 and 120 degrees are indistinguishable.
- **The 0/180 pair** (same antenna axis, different position; 81 locations): R = 0.117
  (0.100-0.155) for beacon amplitude, against 0.115 for the 0/90 pair in the same locations. The
  same-axis pair is not more alike than a perpendicular pair, so position change, not
  polarization, is enough to decorrelate the channel.
- **Single packets** give the same picture (beacons: N 0.0004, R(30) 0.158, L 0.170).
- **Neighbouring location ids** are as different as distant ones (0.168 versus 0.165), so L is not
  inflated or deflated by the capture order.
- **Time-gap control.** Pairs captured with unusually long gaps (20 to 45 s) show the same R as
  pairs captured 6 s apart, and the repeat-capture control above is 0.0003.
- **Effective independent angles** (recorded for idea 2, not analysed further): at a threshold
  giving 9 % single-angle collisions between location pairs, five angles behave like 4.3 to 4.4
  independent ones for both classes.

Figure: `figures/B_structure.png`. Table: `B_table.csv`.

## C. Low-dimensional rotation model

Test of `|h|^2 = A + B cos(2 theta) + C sin(2 theta)` per tone. The null uses matrices whose rows
come from different locations.

| Statistic (5 angles) | Beacons, same location | Beacons, null | HT40, same location | HT40, null |
|---|---|---|---|---|
| Energy outside the top 3 singular values | 1.34 % (1.24-1.44) | 1.46 % (1.41-1.51) | 3.25 % | 3.66 % |
| Share of across-angle variance the model leaves unexplained (RSSI-scaled power) | 0.46 (0.44-0.49) | 0.48 (0.46-0.50) | 0.47 | 0.48 |

For rows with no angular structure, a 3-parameter fit to 5 angles leaves 0.50 unexplained by
construction. The real data leaves 0.46 to 0.47. With 7 angles (81 and 65 locations) the figures
are 0.64 real against 0.66 null, with 0.67 expected for no structure. Measurement noise accounts
for under 0.1 % of the across-angle variance, so this is not a noise limit.

**There is no low-rank or polarization structure beyond the null.** RSSI does vary strongly with
angle (median range 7 dB across the five angles of a location), but not in a cos(2 theta) pattern
either (0.43 unexplained against 0.50 expected).

Figure: `figures/C_model.png`. Table: `C_table.csv`.

## D2. Few-shot prediction within a link

Predict the amplitude profile at a held-out angle from K measured angles of the same location.
Five-fold split by location; every learned quantity is fitted on training locations only. Median
shape NMSE on held-out locations, averaged over the tasks of each kind (K = 2 to 4, 417 / 415
locations).

| Method | Beacons, interpolation | Beacons, extrapolation | HT40, interpolation | HT40, extrapolation |
|---|---|---|---|---|
| Noise floor N | 0.0001 | 0.0001 | 0.00004 | 0.00004 |
| **Dataset-mean profile (no link information)** | **0.092** | **0.091** | **0.134** | **0.134** |
| Copy nearest measured angle | 0.158 | 0.158 | 0.233 | 0.231 |
| Mean of measured angles | 0.112 | 0.116 | 0.161 | 0.171 |
| Linear interpolation in angle | 0.119 | 0.338 | 0.170 | 0.427 |
| Polarization-model fit (K >= 3) | 0.171 | 0.355 | 0.257 | 0.450 |
| Gaussian process over angle | 0.093 | 0.092 | 0.135 | 0.135 |
| Ridge on the K profiles | 0.092 | 0.093 | 0.136 | 0.137 |
| Ridge, angle labels shuffled | 0.092 | 0.092 | 0.134 | 0.138 |
| Small MLP | 0.109 | 0.108 | 0.165 | 0.166 |
| Other location, same angle (L) | 0.170 | 0.170 | 0.238 | 0.238 |

The headline task, 90 degrees from 60 and 120 degrees (beacons): dataset mean 0.090 (0.081-0.098),
ridge 0.090 (0.082-0.101), Gaussian process 0.089 (0.080-0.099), linear interpolation 0.120
(0.106-0.137), copy 0.159 (0.140-0.176), L 0.158.

- **Nothing beats the dataset-mean profile.** The learned models and the Gaussian process only
  match it, and they do so by learning to ignore the link's own measurements: the selected kernels
  put little weight on the context, and shuffling the angle labels changes nothing.
- The physically motivated methods (interpolation, polarization fit) are worse than the dataset
  mean, and far worse when extrapolating.
- Copying a measured angle is as bad as using another location.
- The complex-domain versions agree (beacons, 90 from 60 and 120: dataset mean 0.176, ridge 0.205,
  linear interpolation 0.256, copy 0.288, L 0.287).
- The 7-angle locations (K up to 6) show the same ordering.

The pipeline can detect predictability when it exists: in the 76 excluded no-rotation locations,
copying another angle gives 0.0003.

Figure: `figures/D2_fewshot.png`. Tables: `D2_amplitude_medians.csv`, `D2_complex_medians.csv`,
`D2_table.csv` (all with CIs and per-task rows).

## What this means for the 2023 result

The brief's hypothesis was that the 2023 neural-network attempt failed because the task was
ill-posed (one amplitude snapshot carries no angular information). This screen supports a
stronger statement for this dataset: even with several angles of the same link, complex CSI, and
models trained on about 330 other locations, the CSI at a new angle 30 degrees away is
statistically a fresh draw. D1 itself (one angle to another) was not run, but copy-nearest in D2
is its simplest baseline and sits at L.

## Limits

- Angles are 30 degrees apart. At 5.2 GHz (5.8 cm wavelength) the antenna's phase centre plausibly
  moves most of a wavelength per step, which is enough to decorrelate an indoor multipath channel.
  The failure here says nothing about steps of a few degrees.
- Bandwidth is 20 or 40 MHz; paths are not resolvable, so a per-path rotation model cannot be tested.
- Angles were captured about 6 s apart and never repeated. The no-rotation block gives a
  repeat-capture control by accident, but only for those sessions.
- The reason 76 locations show no rotation is not known from the data.
- 802.11n-era hardware, one receive antenna, one AP.

## What a follow-on experiment would need

To settle idea 1, the open question is the **angular coherence width**: how small a step keeps
R well below L.

- **Angle step:** a sweep at 1 to 2 degree steps over at least 30 degrees, at a handful of
  locations, to find where R(d) leaves the noise floor and where it reaches L. Few-shot prediction
  is only worth testing at steps well inside that width.
- **Geometry:** rotate about the antenna's phase centre (or log the displacement), so polarization
  change and position change can be separated. In this dataset they cannot.
- **Repeat captures:** revisit each angle at least twice per location, so drift is measured
  directly, and log the servo position to catch sessions where the antenna did not move.
- **Bandwidth and receiver:** 80 or 160 MHz with a receiver that reports gain (or a calibrated
  reference chain), so paths can be resolved and absolute power is usable.
- **Frame type:** fix one frame type; 1000 HT40 packets per file was far more than needed, while
  beacons were scarce.

## Reproducing

```
python src/a0_build_cache.py   # parse all pcaps into cache/csi.h5 (about 20 s)
python src/a1_estimates.py     # classify, sanitize, per-file estimates
python src/a2_audit.py         # A: manifest.csv, A_audit.json
python src/b_structure.py      # B: also writes A_no_rotation_locations.csv
python src/c_model.py          # C
python src/d2_fewshot.py       # D2 (about 15 minutes)
```

Raw pcaps are read from `../nexmon-test-data` (override with `CSI_DATA_DIR`) and never written.
Seeds are fixed in `src/common.py`. `results/manifest.csv` lists every file with its packet
counts per class, skipped records, and filter counts.
