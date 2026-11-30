# One antenna tilt, two security consequences: Wi-Fi CSI fingerprints do not survive re-orientation

A measurement study on 408 indoor links, using the dataset collected for Mukherjee et al.,
"Anti-Spoofing for Single-Antenna Devices using Rotational Channel State Information," ICWMC 2023.
That paper matched CSI at corresponding antenna angles to authenticate a location. This study asks
a different question of the same captures: what happens to a link's CSI fingerprint at an antenna
orientation that was not enrolled?

## 1. Result in brief

**The finding.** After the AP's antenna is re-oriented by 30 degrees or more, a link's CSI
fingerprint is as far from its enrolled fingerprint as a different link's is. The effect does not
grow with angular separation, is not explained by a polarisation model, and cannot be predicted
from other orientations.

**Consequence 1: fingerprint-based security is only valid for the orientations enrolled.** A
verifier tuned to accept a link at an unchanged orientation rejects that same link at a new
orientation every time. Loosening it until 95 % of genuine links pass lets 94 % of impostors
through. The equal error rate goes from 0 % to 48 %. Enrolling four orientations instead of one
does not help.

**Consequence 2: a passive fingerprinting observer cannot re-link the device.** An observer who
has enrolled four orientations of every candidate link identifies a link at a fifth 2 % of the
time among 81 candidates, where guessing gives 1.2 %. Amplitude, phase, delay-domain and combined
matchers all land there, as do two learned embeddings trained for rotation invariance. Received
power is the only cue that survives, weakly (verification AUC 0.59).

**Relation to Secur-Fi.** Secur-Fi (INFOCOM 2023) switches among four transmit antennas to stop an
eavesdropper sensing people. This study is complementary: it concerns the link's own fingerprint,
uses re-orientation of one stock antenna, needs no receiver cooperation, and supplies a
measurement of how different and how unpredictable the channel is across antenna states, which
antenna-switching designs take for granted. Section 7 gives the comparison.

**What this is not.** It is evidence for a mechanism from recorded data, not a built defence. It
says nothing about multi-antenna observers, about orientation steps finer than 30 degrees, or
about hiding human activity.

## 2. Test bed

| | |
|---|---|
| Access point | TP-Link N750 (OpenWrt), one external antenna tilted in a vertical plane by a hobby servo; 90 degrees is upright |
| Observer | Raspberry Pi 4 (bcm43455c0, one antenna), Nexmon CSI, channel 36, 40 MHz capture at 5 GHz |
| Links | One receiver position each; the AP is fixed. A "link" is a transmitter-receiver geometry |
| Orientations | 30, 60, 90, 120, 150 degrees everywhere; 0 and 180 as well at 82 locations |
| Captures | One per (location, orientation), about 2 s and 1000 packets, orientations 6 s apart, no repeats |
| Environment | Classrooms, labs, offices. Pooled rms delay spread 26 to 29 ns, close to 802.11n model C; models B and D are not represented as distinct groups |

**Location accounting.**

| | Count |
|---|---|
| Recorded | 500 |
| Removed: sessions where the antenna was not rotating (ids 62-65, 384-450, 468-472) | 76 |
| Remaining | 424 |
| Usable, 40 MHz data frames, at least 100 packets in every orientation file | **408** |
| Usable, 20 MHz beacons, at least 8 packets in every orientation file | 417 |

The 76 removed locations were found from the data (CSI and received power identical across the
five orientation files, in contiguous recording sessions) and the dataset owner confirmed the
servo was most likely not turning in those sessions. Section 8 gives the evidence. They are
excluded from every result below.

**Frames.** 94 % of packets are 40 MHz HT data frames (113 usable tones, median 914 usable packets
per file at a location's weakest orientation). Beacons are 20 MHz (56 tones, about 21 per file).
The two are analysed separately and never mixed. Headline numbers use the 40 MHz frames; beacons
are the second check.

**Processing.** Guard, DC and edge bins masked. Each packet scaled to unit power (Nexmon does not
report AGC gain). Packets that are robust outliers against their file's median profile are dropped
(2.0 % of 40 MHz packets, 3.2 % of beacons). The file estimate is the per-tone median amplitude
and, for complex CSI, a coherent mean after removing each packet's linear phase slope and common
phase. Single-tone spikes occur in 16 % of raw 40 MHz packets and in 0.6 % of file estimates;
repairing the remainder changes no headline number.

**Distance.** d = 1 - cos^2 between two unit-power amplitude profiles; 0 means identical shape.
For complex CSI the best complex scalar and linear phase are applied first.

## 3. Consequence 1: fingerprint-based security is only valid for the orientations enrolled

CSI fingerprints are used to authenticate a transmitter's location, to localise devices and to
detect tampering. All of these compare a probe with an enrolled fingerprint and accept if the
distance is below a threshold. The table shows what such a verifier does when the AP antenna's
orientation differs from enrolment. Genuine probes are the same link at an orientation that was
not enrolled; impostor probes are a different link at an enrolled orientation.

| Verifier setting (40 MHz frames, 408 links) | Genuine link accepted | Impostor accepted |
|---|---|---|
| Threshold that accepts 99.9 % of genuine probes when orientation is unchanged (0.004) | 0 % | 0 % |
| Threshold 0.03 (the ICWMC paper's value) | 0.4 % | 0.05 % |
| Loosened until 50 % of genuine probes pass | 50 % | 47 % |
| Loosened until 90 % of genuine probes pass | 90 % | 89 % |
| Loosened until 95 % of genuine probes pass | 95 % | 94 % |

| Equal error rate | 40 MHz frames | Beacons |
|---|---|---|
| Orientation unchanged (two halves of one capture) | 0.0 % | 0.3 % |
| New orientation, one orientation enrolled | 48.8 % | 48.8 % |
| New orientation, four orientations enrolled | 47.6 % | 48.6 % |

- **A strict verifier locks the genuine link out.** At any threshold tight enough to be useful, a
  link at a new orientation is rejected essentially always.
- **A loose verifier stops discriminating.** Genuine and impostor acceptance rise together; there
  is no threshold that separates them.
- **Enrolling more orientations does not help.** The verifier still needs the exact orientation.
- **Beacons behave the same**, with slightly higher acceptance of both genuine and impostor probes
  at a fixed threshold because 20 MHz profiles are more alike in general (at 0.03: 5 % genuine,
  4 % impostor).

The practical reading: a fingerprint is bound to the antenna's physical state. An antenna that is
knocked, adjusted or deliberately moved invalidates enrolment without any other change to the
link. Schemes that rotate the antenna on purpose, such as the ICWMC paper's, depend on returning
to exactly the enrolled orientations. This dataset has no repeat visits to an orientation, so how
precisely a servo must return is not measured here.

## 4. Consequence 2: a fingerprinting observer cannot re-link the device

Protocol: 81 candidate links per gallery. Four orientations of each are enrolled; the probe is the
fifth. Each orientation is held out in turn, folds are disjoint by location, and intervals are
bootstrapped over links. Learned attackers are trained on the other 327 links.

| Observer's matcher | Top-1, 40 MHz (95 % CI) | Verification AUC | Top-1, beacons |
|---|---|---|---|
| Chance | 1.2 % | 0.50 | 1.2 % |
| Shuffled-link reference | 1.3 % | | 1.2 % |
| Amplitude shape | 1.9 % (1.2-2.7) | 0.52 | 1.9 % |
| Complex CSI, phase-sanitised | 2.2 % (1.4-3.0) | 0.52 | 2.3 % |
| Power-delay profile | 2.0 % (1.3-2.8) | 0.51 | 1.9 % |
| Received power only | 1.7 % (1.1-2.4) | 0.59 | 2.6 % |
| Power + shape, weight tuned on training links | 2.2 % (1.4-3.0) | 0.58 | 3.4 % |
| Rotation-robust statistics (power, delay spread, flatness, notch depth) | 2.3 % | 0.56 | 3.2 % |
| LDA embedding trained for rotation invariance | 3.1 % | 0.56 | 2.6 % |
| Neural embedding, supervised contrastive loss | 2.3 % | 0.54 | 2.5 % |
| Reference: same orientation, two halves of one 2 s capture | 100 % | 1.00 | 99.9 % |

Counts behind the first rows: 780, 880 and 820 correct of 40,800 probes for shape, complex and
delay profile.

- **More enrolled orientations do not help.** Top-1 for amplitude shape is 1.5 %, 1.8 %, 1.8 %,
  1.9 % with one to four orientations enrolled.
- **The advantage over chance stays small at every gallery size.** With 10 candidates the complex
  matcher is right 13.8 % of the time (1.4 times chance); with all 408 it is right 0.6 % of the
  time (2.4 times chance). Figure `P3_scaling.png`.
- **Seven orientations give the same answer.** At the 64 locations with 0 to 180 degrees, enrolling
  six and probing the seventh gives 3.3 % (1.3-5.8) against 1.6 % for chance.
- **No held-out orientation is recognisably easier.** Per orientation, top-1 ranges from 1.2 % to 3.2 % across the three unlearned matchers, with no consistent ordering.
- **The same-orientation reference is a within-capture comparison.** It shows the fingerprint is
  stable over seconds, not that it would be re-identified on a later visit.

Because four of five orientations are enrolled, this is a conditional result: it describes the
case where the probe orientation is new to the observer.

## 5. Why the fingerprint does not transfer

**Distances.** Median shape distance, 40 MHz frames, 95 % CIs bootstrapped over locations.

| Comparison | Median distance |
|---|---|
| Two halves of one capture | 0.00005 |
| Same link, orientations 30 degrees apart | 0.224 (0.215-0.236) |
| Same link, 60 / 90 / 120 degrees apart | 0.235 / 0.232 / 0.227 |
| Different link, same orientation | 0.242 (0.239-0.245) |

A distance of 0.224 is a squared cosine of 0.776, so profiles at two orientations are still
broadly alike, as any two indoor amplitude profiles are. The point is that they are no more alike
than profiles from two different links. The quartiles of the two distributions coincide: 0.151 /
0.235 / 0.338 for the same link at another orientation, 0.154 / 0.235 / 0.338 for a different
link. Figure `P2_distance_distributions.png`. Beacons show the same pattern (0.151 against 0.165).

- **No dependence on separation.** 30 degrees already gives the full effect.
- **Position, not only polarisation.** At locations with 0 and 180 degrees (same antenna axis,
  displaced), that pair is as different (0.195) as the perpendicular 0 / 90 pair (0.218).
- **No dependence on elapsed time.** Pairs captured 6 s apart and 30 s apart differ equally.

**A polarisation model does not fit.** Fitting per-tone power as A + B cos(2 theta) + C sin(2
theta) leaves 47 % of the across-orientation variance unexplained, against 48 % for rows taken
from unrelated locations and 50 % expected for unstructured data. This rules out that one model at
this spacing; it does not rule out structure at finer steps or in a scalar such as power.

**Prediction fails.** Predicting the profile at 90 degrees from 60 and 120 degrees of the same
link, on held-out locations: dataset-average profile 0.134, Gaussian process over angle 0.135,
ridge regression 0.138, linear interpolation 0.177, copying a neighbour 0.231, a different link
0.229. Nothing using the link's own measurements beats the dataset average.

**Received power.** It varies by a median 6.2 dB across the five orientations of a link (2.6 dB
between a random pair), without a cos(2 theta) pattern. It is the only link property that partly
survives rotation (intraclass correlation about 0.4), which is why power is the observer's best
cue.

**Mechanism.** A hinge-mounted antenna's radiating element moves as it tilts. If that movement is
a sizeable fraction of the 5.8 cm wavelength per step, each orientation samples a different point
of the indoor multipath field. This is a plausible explanation consistent with the 0 / 180
result, alongside changes in polarisation and radiation pattern. The antenna geometry was not
measured, so it is not demonstrated.

## 6. Cost to the link

Measured as received power only. Choosing an orientation uniformly at random costs 0.4 dB on
average against upright. 20 % of choices are more than 3 dB below upright and 6 % more than 6 dB.
Choosing at random between a link's two best orientations is 1.9 dB better than upright but leaves
two states. Throughput, packet delivery and the effect on a separate intended receiver were not
measured.

## 7. Relation to Secur-Fi and other work

**Secur-Fi and this study side by side.**

| | Secur-Fi (INFOCOM 2023) | This study |
|---|---|---|
| What is protected | People in the room: tracking, activity, breathing | The link's own fingerprint, and so the device's position |
| Mechanism | Electronic switching among four separate antennas on a secret schedule | Re-orientation of a single stock antenna |
| Added hardware | Switch board, microcontroller, four antennas | A servo on an existing antenna |
| Legitimate receiver | Needs the secret schedule to undo the switching | Unchanged; it sees an ordinary channel |
| Observer assumed | Multi-antenna, through a wall | Single antenna |
| Evidence that antenna states differ | Shown on example traces | Measured on 408 links, with tests of whether one state predicts another |
| Nature of the work | A built and evaluated system (2 rooms, 7 volunteers) | Measurements from recorded captures |

The two address different leaks through related means. Secur-Fi does not consider whether a static
link can be recognised; this study does not consider whether people can be sensed.

Read status: **[read]** body text read (some partly through an automated summary);
**[abstract]** abstract or search summary only.

| Work | What it does | Relation |
|---|---|---|
| Chan et al., "Physical Tampering Detection Using Single COTS Wi-Fi Endpoint," Sensors 2021 **[read]** | Same chipset and tool (bcm43455c0, Nexmon, channel 36, 40 MHz), two APs, 7 reference points in one lab. A classifier trained at the original orientation is tested with the detector rotated 45 degrees left and right; results are reported for one reference point, where the rotated device is flagged as tampered. Says the waveforms "are not transferrable" and are "vastly different", without a number | The closest precedent for the basic observation. It never trains on several orientations, never reports identification among candidates after rotation, and gives no measure of cross-orientation against cross-location difference |
| ICWMC 2023 (this dataset) **[read]** | Matches corresponding antenna angles to authenticate a location | Same captures, opposite protocol; no cross-orientation or privacy analysis |
| Cominelli et al., Computer Networks 2021 **[read]** | Transmitter randomises the waveform to hide a person's position from a hidden receiver | Signal-domain; different threat (device-free localisation of a person) |
| WiCloak, IPSN 2024 **[read]** | Injects a fake channel at a two-antenna transmitter against time-of-flight localisation of a device; explicitly leaves angle-of-arrival attackers out | Signal-domain; software radio transmitter |
| Stephan et al., IEEE WSA 2025 (arXiv 2508.02553) **[read]** | A 32-antenna receiver removes waveform obfuscation because it is common to all receive antennas; triangulation was barely affected to begin with | Shows why array observers are the hard case. A physical antenna change is not a common filter, but this study cannot test an array |
| IRShield, IEEE S&P 2022 **[read]** | A reflecting surface randomised 20 times a second hides human motion | Physical-channel precedent; different goal; no measurement of state-to-state channel difference |
| Pan et al., arXiv 2106.02731; iJam demo, arXiv 2007.03201 **[read]** | Reconfigurable or rotating antenna randomises the channel for key generation | Same mechanism for a different goal. They assume antenna states give independent channels and do not measure it |
| Taya et al., CCNC 2026 **[read]** | Servo-driven Wi-Fi antenna tuned by Bayesian optimisation on one line-of-sight link | Optimises capacity, a scalar; not comparable with per-tone profile prediction |
| Rotatable-antenna tutorial, arXiv 2603.25559 **[read, partly via summary]** | Models rotation as directional gain plus polarisation with position fixed; single-link prototypes | No multi-link indoor measurement |
| Secur-Fi, INFOCOM 2023 **[read]** | A microcontroller and switch board hop the transmission among four antennas following a secret "behaviour codebook". A through-wall, multi-antenna eavesdropper then cannot sense people (tracking, activity, breathing); an authorised receiver undoes the switching. Two rooms, 7 volunteers, Intel 5300 receivers | The closest antenna-domain defence, and it establishes that changing the transmit antenna to frustrate CSI inference is not a new idea. Its target is sensing of people, not recognition of a static link; it uses electronic switching between separate antennas, not tilting one; it does not measure how different or predictable the channel is across antenna states |
| Wang and Yang, INFOCOM 2011 **[read]** | A six-element smart antenna array on the mobile shapes its radiation pattern so that too few APs hear it, or their RSS misleads localisation. MATLAB simulation only | Antenna-domain location privacy as a concept, for RSS and multiple APs. No CSI, no mechanical movement, no measurement |
| Twirl, MobiSys 2017 poster **[read]** | One AP and one client in three environments (lab, home, classroom), non-line-of-sight, 802.11ac. Rotating the AP base in 30 degree steps or setting each of four antennas to 45 or 90 degrees improves throughput by up to 1.5 times, 1.8 times jointly | Confirms that orientation gains on commodity Wi-Fi are already measured. Throughput only; no CSI and no analysis of how predictable the gain is |

**What is new here.** Not the observation that CSI changes with orientation, which Chan et al.
and the ICWMC paper both rely on, and not the idea of changing the transmit antenna to frustrate
CSI inference, which Secur-Fi implements for sensing of people. New are: the identification protocol with the probe orientation
held out; the scale (408 links against 7 reference points); the comparison showing
cross-orientation distance equals cross-link distance; the failure of adaptive, rotation-trained
matchers; the residual power leak and its size; and the evidence that neither a polarisation model
nor a learned predictor recovers one orientation from others. The last three also supply a
measurement that the antenna-randomisation literature assumes without testing.

## 8. The 76 removed locations

- **Distinct captures.** Across 760 file pairs: no identical files, no shared packets, no
  overlapping timestamps, and the 802.11 sequence counter advances between files by the same
  amount as elsewhere (median 2016 against 2011).
- **Contiguous sessions.** Ids 384 to 450 are 67 consecutive positions recorded between 09:35 and
  10:41 on 16 October 2022; ids 468 to 472 follow 25 minutes later; ids 62 to 65 are on 11 October.
- **An edge where rotation stops.** At location 468 the first step changes the CSI by 0.14 and the
  power by 0.8 dB; the next three steps change nothing.
- **Clean separation.** Per-location median cross-orientation distance is at most 0.008 in this set
  and at least 0.048 everywhere else.
- **Otherwise ordinary links** in power, packet counts and spectral shape.
- **If they were left in**, identification would read 17 %: these links are identified 99.7 % of
  the time and all others 2 %. They also show that a link whose antenna does not move is
  re-identified from captures 6 to 25 s apart, with distances of 0.0002 to 0.0004.

## 9. Limits

1. **Five orientations at 30 degree spacing.** The angular width over which a fingerprint survives
   is unresolved. An observer who has already enrolled an orientation recognises it.
2. **One single-antenna observer.** Angle-of-arrival and array observers are untested, and a hinge
   tilt barely changes the arrival angle.
3. **One AP, candidates are receiver positions.** Device (radiometric) fingerprints are not
   addressed, and MAC-address unlinkability is not shown.
4. **One environment type**, close to 802.11n model C. Near-flat channels may behave differently.
5. **No repeat visits.** Stability is shown over seconds, not hours or days.
6. **Cost measured as received power only.**
7. **Amplitude scale is uncalibrated** (no AGC readout; RSSI is integer dB).
8. **The dataset is the ICWMC 2023 dataset**, reused for a different question.

## 10. Files

| Result | Script | Output |
|---|---|---|
| Parsing and per-file estimates | `a0_build_cache.py`, `a1_estimates.py` | `cache/` (not in the repo) |
| Dataset audit and manifest | `a2_audit.py` | `A_audit.json`, `manifest.csv` |
| Distances, sections 5 and 8 | `b_structure.py`, `p1_exclusion_audit.py` | `B_table.csv`, `P1_exclusion_audit.json`, `A_no_rotation_locations.csv` |
| Polarisation model | `c_model.py` | `C_table.csv` |
| Prediction | `d2_fewshot.py` | `D2_table.csv` |
| Verifier behaviour, section 3 | `p4_verifier.py` | `P4_verifier.json` |
| Identification, section 4 | `p2_identification.py`, `s2_privacy.py`, `p3_scaling.py` | `P2_identification.json`, `S2_privacy.json`, `P3_scaling.json` |
| Delay spread, spikes, packet counts, sample plots | `q_*.py` | `Q_*.json`, `figures/Q_*.png` |

Thresholds live in `src/b_structure.py` (`MIN_PACKETS`, `static_locations`). Earlier write-ups
(the prediction feasibility report, the privacy analysis, the external review brief and the
response to the reviews) are in `results/archive/`.
