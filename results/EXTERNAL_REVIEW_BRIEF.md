# Brief for external review: antenna rotation as a defence against CSI link fingerprinting

**What we are asking you to do.** Independently assess (1) whether the contribution proposed
below is novel, (2) whether the scope is right for the evidence available, and (3) what the
strongest objections are. Please search for prior work yourself; our own search was at abstract
level and may have missed or mischaracterised papers. A conclusion of "not novel" or "not worth
pursuing" is a useful answer. Section 7 lists the specific questions.

## 1. Background

We have an existing dataset and cannot collect new measurements.

- **Setup.** A TP-Link N750 access point (OpenWrt) with one external antenna mounted on a hobby
  servo. The antenna tilts in a vertical plane about its hinge; 90 degrees is upright. A
  Raspberry Pi 4 (bcm43455c0, one antenna) running Nexmon CSI captures frames transmitted by the
  AP on channel 36, 40 MHz capture, 5 GHz.
- **Size.** 500 receiver locations (classrooms, labs, offices), AP fixed. Angles 30, 60, 90, 120,
  150 degrees at every location; 0 and 180 as well at 86 locations. One capture of about 2 s per
  (location, angle), about 1000 packets, angles captured about 6 s apart. No repeat captures.
- **Frames.** 94 % HT40 data frames (113 usable tones), about 21 beacons per file (20 MHz, 56 tones).
- **Origin.** Collected for Mukherjee et al., "Anti-Spoofing for Single-Antenna Devices using
  Rotational Channel State Information," ICWMC 2023. That paper uses CSI at several antenna
  angles as extra evidence to authenticate a client's location. The new work must not be a rehash
  of it.

## 2. What we found (all computed on this dataset)

Metric: shape NMSE = 1 - cos^2 between two unit-power amplitude profiles (0 = identical shape).
Per-file estimates are per-tone medians over about 950 packets.

1. **76 of 500 locations show no rotation effect at all** (contiguous id blocks; CSI and RSSI
   identical across the five angle files). We treat these as sessions where the antenna did not
   move, exclude them, and use them as a repeat-capture control: a static link reproduces to
   0.0003 over 6 to 25 s. 415 to 417 locations remain.
2. **One 30-degree step decorrelates the CSI almost completely.** Beacons: 0.151 between angles
   30 degrees apart at one location (95 % CI 0.140 to 0.160), 0.165 between different locations,
   0.0001 noise floor. The value does not grow at 60, 90 or 120 degrees. The 0/180 pair (same
   antenna axis, different position) is as different as the 0/90 pair.
3. **No low-dimensional structure.** A per-tone fit of power = A + B cos(2 theta) + C sin(2 theta)
   leaves 46 % of the across-angle variance unexplained, against 48 % for rows taken from
   unrelated locations and 50 % expected for unstructured data.
4. **CSI at a new angle cannot be predicted from other angles of the same link.** Linear
   interpolation, the polarisation fit, a Gaussian process over angle, ridge regression and an MLP
   (5-fold by location) all do no better than the dataset-average profile (0.090), about 1000
   times the noise floor.
5. **Received power varies by a median 6 to 7 dB across the five angles** of a location, without a
   cos(2 theta) pattern. Average power is the only link statistic that partly survives rotation
   (intraclass correlation 0.33 to 0.44); delay spread, flatness and notch depth are below 0.1.

Our interpretation: a hinge-mounted antenna's radiating element moves by a sizeable fraction of a
wavelength (5.8 cm) per 30-degree step, so each angle is a fresh spatial sample of the indoor
multipath field. We have not measured the antenna length; this is an inference.

## 3. The proposed contribution

**Claim.** Re-orienting a stock Wi-Fi antenna is a physical-domain CSI obfuscation: it makes a
static link's CSI signature unlinkable across orientations for a passive single-antenna observer,
including one trained for rotation invariance, at a small link-quality cost.

**Threat model.** A passive attacker with one single-antenna sniffer at a fixed spot has enrolled
the CSI of a static transmitter-sniffer link at some antenna orientations. It later observes the
link at a new orientation and tries to re-identify it (for example to link randomised MAC
addresses or to locate a device by fingerprint).

**Evidence so far** (415 links; attacker enrols four angles, probes the fifth; identification
among 83 held-out links, chance 1.2 %; learned attackers trained on the other 332 links):

| Attacker | Top-1 | Verification AUC |
|---|---|---|
| Control: same angle, first half of capture enrolled, second half probed | 100 % | 1.000 |
| Raw amplitude-shape matcher | 2.0 % | 0.52 |
| Received power only | 2.2 % | 0.59 |
| Hand-made rotation-robust statistics | 2.0 % | 0.56 |
| LDA embedding trained for rotation invariance | 3.4 % | 0.57 |
| Neural embedding, supervised contrastive loss | 2.6 % | 0.54 |

Cost: a uniformly random angle is 0.4 dB below upright on average; 20 % of choices are more than
3 dB below upright and 6 % more than 6 dB.

**Intended positioning.** Signal-domain obfuscation needs PHY access and applies one common
filter to every receive antenna, which a multi-antenna receiver can reportedly remove. A physical
change to the antenna is not a common filter. We can argue this but cannot test it.

**Intended scope.** A short measurement paper or letter, not a full systems paper.

## 4. Prior work we know of (please verify)

Marked **[read]** where we read the body text (in some cases partly through an automated
summary), **[abstract]** where we only saw the abstract or a search summary.

- **Signal-domain CSI obfuscation.**
  - Cominelli et al., "IEEE 802.11 CSI randomization to preserve location privacy," Computer
    Networks 2021 **[read]**. Note the threat differs from ours: the attacker has a hidden
    receiver and a neural network and localises a *person* in a room (device-free, 32 target
    positions) from how the body perturbs the AP-to-receiver CSI. The transmitter randomises the
    waveform; accuracy falls below 5 %.
  - AntiSense (Computer Communications 2022), WiCloak (IPSN 2024), seemoo-lab csicloak
    **[abstract]**. WiCloak reportedly injects a fake channel at the transmitter to protect the
    *device's* location.
- **Attack on signal-domain obfuscation.** Stephan, Euchner, ten Brink, arXiv 2508.02553
  **[read]**. A single-antenna device convolves its signal with a random sequence. A 32-antenna
  base station (four distributed 2x4 arrays, industrial hall, about 21,000 samples) removes it,
  because the sequence is common to every receive antenna and appears as a rank-one factor.
  Reported fingerprinting error: 0.12 m original, 3.21 m obfuscated, 0.11 m recovered (check
  Table III). Triangulation was barely affected by the obfuscation in the first place. The paper
  does not discuss defences that change the physical channel; it names multi-antenna devices
  using directivity as future work.
- **Environment-domain obfuscation.** IRShield, IEEE S&P 2022, arXiv 2112.01967 **[read]**. A
  256-element reflecting surface next to the router is randomised 20 times a second. The goal is
  hiding *human motion* from a passive eavesdropper (detection falls to 5 % or less), not location
  or link identity; the authors say other sensing classes "may also" be protected but did not test
  this. It does not quantify how different the channel is between surface states.
- **Antenna-state randomisation for key generation.**
  - Pan et al., arXiv 2106.02731 **[read]**: an electronically reconfigurable antenna switches
    mode every probing round to resist man-in-the-middle key recovery. A rotating log-periodic
    antenna appears only in simulation. The analysis assumes modes are independent and concedes
    correlation between modes; no correlation is measured.
  - "iJam with Channel Randomization" demo, arXiv 2007.03201 **[read]**: a log-periodic antenna
    on a stepper motor, five modes, against a two-antenna eavesdropper. Qualitative results only.
  - Reconfigurable-antenna secrecy capacity (arXiv 1402.0993) and smart-antenna beam switching
    against RSS localisation (T. Wang, Virginia Tech dissertation) **[abstract]**.
- **Rotatable / movable antenna security:** arXiv 2504.10473, 2412.19656 **[abstract]** (theory
  and simulation).
- **Mechanical Wi-Fi antennas for performance.**
  - Taya et al., CCNC 2026, arXiv 2601.18256 **[read]**: servo-driven yaw and roll on two
    antennas, tuned by Bayesian optimisation. One line-of-sight link at 2 m; capacity varies by
    about 70 Mbps with orientation; no comparison numbers against random search.
  - Twirl (MobiSys 2017 poster) **[abstract]**: up to 1.8x throughput from re-orienting an AP's
    antenna and base. Hermes (MobiWac 2018) **[read]** only cites this; it is about AP position.
  - Gowda et al., "If WiFi APs Could Move" **[abstract]**.
- **Rotatable-antenna channel models.** Tutorial arXiv 2603.25559 **[read, partly via summary]**:
  rotation is modelled as a directional gain pattern plus polarisation matching, with antenna
  position fixed. Prototypes are single-link demonstrations (5.8 GHz, about 7 dB SNR gain from
  tracking a receiver). No privacy use is discussed.
- **Device fingerprinting that ignores the channel:** micro-CSI / DeepCRF (arXiv 2411.06925);
  RF-Veil (SIGMETRICS 2021) **[abstract]**.
- **Survey.** "A Survey of Wireless Sensing Security from a Role-Based View," arXiv 2412.03064
  **[read, partly via summary]**: lists signal-domain, RIS and MIMO defences; we found no
  antenna-rotation, antenna-movement or reconfigurable-antenna defence in it.
- **The ICWMC 2023 paper** **[read]**: contains no privacy, unlinkability or obfuscation claim, no
  same-location cross-angle statistics, and no prediction or diversity analysis. Its stated future
  work is reducing probe overhead and high-mobility evaluation.

We found no work that uses mechanical re-orientation of a stock antenna for CSI unlinkability,
none that evaluates an antenna-domain defence against link re-identification on hundreds of links,
and none in the antenna-randomisation literature that measures how independent or predictable the
channel is across antenna states.

## 5. Weaknesses we already know

1. **Five states only.** An attacker who has previously enrolled the same angle matches 100 %.
   A practical defence needs many distinct states. The number available depends on the angular
   coherence width, which 30-degree steps cannot measure.
2. **Single-antenna sniffer.** Angle-of-arrival or multi-antenna attackers cannot be tested, and a
   hinge rotation barely changes the arrival angle. In arXiv 2508.02553, triangulation was the
   localisation method least affected by obfuscation, which suggests geometric attackers are the
   hard case for any CSI-level defence.
3. **One AP.** Device (radiometric) fingerprints are not addressed.
4. **The "links" differ by sniffer position, not transmitter position.** Each location is a
   distinct transmitter-sniffer geometry.
5. **Shared premise with the ICWMC paper.** That paper already relies on CSI differing across
   angles. The objective, attacker model, adaptive-attacker evaluation and cost analysis are new;
   the underlying observation is not.
6. **No sensing-privacy result** (for example hiding human motion).
7. **Time and rotation are partly confounded.** Angles were captured 6 s apart and never repeated;
   the only repeat-capture control comes from the 76 no-rotation locations.

## 6. An alternative framing we considered

"A measured reality check on rotatable-antenna channel models": the rotatable-antenna literature
models rotation as a smooth change in directional gain and polarisation, and recent mechanical
Wi-Fi antenna work assumes the gain-versus-orientation surface is smooth enough to optimise.
Findings 2 to 5 contradict that for a hinge-mounted commodity antenna at 30-degree spacing. The
privacy result would then be one consequence among several (diversity gain following order
statistics; no prediction shortcut).

A second alternative, suggested by the reading in section 4: the antenna-randomisation literature
(key generation, challenge-response authentication, channel randomisation) *assumes* that antenna
states give independent, unpredictable channels and does not measure it. Findings 2 to 4 are a
direct measurement of that assumption on 415 links: states 30 degrees apart are statistically
independent, five states behave like about 4.3 independent ones for location-pair collisions, and
no model predicts one state from the others. That could be framed as "an empirical basis for
antenna-state channel randomisation," with privacy, key generation and authentication as
applications.

## 7. Questions for you

1. Is there prior work that already shows antenna re-orientation, antenna switching or any
   antenna-domain randomisation defeating CSI-based link or location fingerprinting? Please give
   full citations.
2. Have we characterised the papers in section 4 correctly, in particular arXiv 2508.02553, WiCloak
   and IRShield?
3. Given the weaknesses in section 5, is the claim in section 3 publishable as scoped? Which
   weakness is fatal, if any?
4. Are the two framings in section 6 stronger, weaker, or better combined with section 3?
5. Is the novelty sufficiently separate from the ICWMC 2023 paper?
6. What is the smallest additional analysis **on this dataset** that would most strengthen the
   paper? New measurements are not possible.
7. Which venue type fits, and what would a reviewer there ask for first?

## 8. Constraints

- No new hardware experiments. Only the existing pcaps.
- CSI amplitude scale is not calibrated (no AGC readout); RSSI is integer dB.
- Bandwidth is 20 or 40 MHz, 802.11n, one transmit antenna stated, one receive antenna.
