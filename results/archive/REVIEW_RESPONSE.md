# Response to the two external reviews

Review A is the one pasted inline ("Research plan review"). Review B is the attached file
("External Review Feedback"). Both recommend pursuing a short measurement paper. This note
reconciles them, reports the analyses they asked for, and proposes a framing.

## 1. Where the reviews agree and disagree

| Point | Review A | Review B | Position taken here |
|---|---|---|---|
| Worth pursuing | Borderline, leaning positive after an exclusion audit | Viable and publishable | Agreed; the audit is done (section 2) |
| The 76 excluded locations | The key risk; audit them and rerun on all usable positions | Harden the control with distance versus time gap | Both done |
| Dataset reuse | Disclose up front; state the protocol difference from ICWMC | Same | Agreed |
| Five states | Report the result as conditional on the probe being un-enrolled (20 % of cases with four of five enrolled) | Fatal if pitched as a defence; turn it into a state-count bound | Pitch as a measurement, not a defence. The bound needs the antenna length, which has not been measured |
| Multi-antenna attacker | Open question | Do not imply rotation defeats angle-of-arrival | Agreed; scoped out |
| Lead story | Fingerprint transfer across orientations; channel model in the discussion | Channel-model reality check first, unlinkability as the consequence | See section 4 |
| Polarisation-fit and Taya et al. contrast | Be careful: one model failing does not rule out predictability of a scalar such as RSSI; Taya optimises a different quantity | Use Taya and the theory papers as the foil | Review A is right. My full-text read found Taya et al. state no kernel or smoothness assumption and test one line-of-sight link, so Review B's "reported smooth gains" overstates that paper |
| Wording of the distance result | 0.151 means squared cosine 0.849; say within-location distance approaches the between-location level | "Full spatial decorrelation" | Review A is right. "Decorrelates almost completely" in my earlier notes was too strong |
| Venue | IEEE EIT first, ACM WiNTECH second | WiNTECH, WiSec short, CCNC, LCN/WoWMoM, IEEE WCL | WiNTECH appears in both |

New citations to add, with what I could verify:

- Chan et al., "Physical Tampering Detection Using Single COTS Wi-Fi Endpoint," Sensors 2021
  (Review A). Verified: a neural network on CSI from one commodity endpoint detects changes in the
  relative orientation of AP and endpoint (95.9 % true positive rate). It establishes that CSI is
  orientation-sensitive; it does not test re-identification after the change.
- Wang and Yang, antenna pattern synthesis against RSS localisation, INFOCOM 2011 (Review A).
  I found the matching dissertation chapter but not the INFOCOM record itself; check DBLP.
- Secur-Fi, INFOCOM 2023 (Review B). Verified that the paper exists with that title and author
  list; I could not confirm the antenna-switching description. If accurate, it is the closest
  antenna-domain precedent (transmit-antenna switching against activity sensing) and must be cited.
- CO-SKG, arXiv 2112.02273 (Review B). Exists; random antenna scheduling for key generation.
- WiCloak: Review A supplies an open copy and confirms the signal-domain characterisation.

## 2. Audit of the 76 excluded locations

Script `src/p1_exclusion_audit.py`, numbers in `P1_exclusion_audit.json`. I now call them
"low-change" locations, since the antenna state was not logged.

**Accounting for all 500 positions.** 76 low-change, all usable. Of the other 424, 415 are usable
for HT40 and 417 for beacons. The 9 (HT40: ids 2, 5, 7, 8, 106, 107, 110, 356, 357) and 7
(beacons: ids 9, 196 to 201) dropped have fewer than 8 usable packets of that frame type at one
or more angles.

**They are distinct captures, not copied files or reused packets.**

| Check over 760 file pairs | Low-change | 76 random other locations |
|---|---|---|
| Byte-identical files | 0 | 0 |
| File pairs sharing any identical CSI packet | 0 | 0 |
| File pairs with overlapping timestamps | 0 | 0 |
| 802.11 sequence counter advance between consecutive files (median) | 2016 | 2011 |

**The two populations are cleanly separated.** Per-location median cross-angle distance: at most
0.008 for the low-change set, at least 0.048 for every other location. One location in 491 falls
between 0.005 and 0.03. 73 of the 76 have all ten angle pairs near-identical; three have six or
seven. Figure `P1_low_change_separation.png`.

**They form contiguous sessions.** Ids 384 to 450 are 67 consecutive positions recorded between
09:35 and 10:41 on 16 October 2022. Ids 468 to 472 follow 25 minutes later, and ids 62 to 65 are
on 11 October. Locations immediately before and after each block show ordinary changes (3 to 10 dB
of power, distances of 0.1 to 0.7).

**One block edge shows the antenna moving once and then stopping.** At location 468 the first step
changes the CSI by 0.14 and the power by 0.8 dB; the next three steps change nothing (0.0001 to
0.0007). Location 385 shows a small first change (0.016) and then nothing.

**They are otherwise ordinary links.** Power quartiles -53.0 / -50.5 / -47.2 dBm against
-50.7 / -49.2 / -47.2; same packet counts, same spectral flatness, same share of files with two
gain states.

**Distance against time gap (HT40).**

| Gap between captures | Low-change locations | Other locations |
|---|---|---|
| about 1 s (two halves of one capture, all files) | 0.00005 | |
| 6 s | 0.0002 | 0.229 |
| 12 s | 0.0003 | 0.237 |
| 18 s | 0.0004 | 0.233 |
| 24 s | 0.0004 | 0.235 |

In the low-change set the distance creeps up with time and stays a factor of 500 below the other
set, where it does not depend on the gap at all.

**What this does and does not establish.** A file-handling fault is ruled out. An
"orientation-insensitive link" explanation is hard to sustain for 67 consecutive positions with
ordinary neighbours and an edge where rotation visibly stops. A stalled or disconnected servo is
the most plausible cause, but there is no independent log, so it remains an inference. Review A's
circularity point stands: the set was selected for stability, so it cannot by itself prove how
stable a static link is. The within-capture floor and the absence of any gap dependence in the
other 415 locations are the independent evidence that elapsed time is not what changes the CSI.

## 3. Link identification, rerun as both reviews asked

Script `src/p2_identification.py`, numbers in `P2_identification.json`. A link is one
transmitter-receiver geometry (one receiver position; the AP is fixed). The observer enrols four
orientations of each of 83 candidate links and probes with the fifth, which is never enrolled.
Folds are disjoint by location, each angle is held out in turn, and intervals are bootstrapped
over links. Chance is 1.2 %.

| Matcher (HT40) | Filtered: top-1 (95 % CI) | AUC | All usable: top-1 (95 % CI) | of which low-change links | of which other links |
|---|---|---|---|---|---|
| Shuffled-link reference | 1.2 % | | 1.1 % | | |
| Amplitude shape | 2.0 % (1.2-2.8) | 0.52 | 17.5 % (14.5-21.0) | 99.8 % | 2.5 % |
| Received power | 2.1 % (1.4-2.9) | 0.59 | 9.2 % (7.4-11.3) | 47.7 % | 2.2 % |
| Complex CSI, phase-sanitised | 2.9 % (2.1-3.9) | 0.53 | 17.8 % (14.8-21.0) | 99.8 % | 2.8 % |
| Power-delay profile | 1.5 % (0.9-2.1) | 0.51 | 16.9 % (13.8-20.3) | 99.2 % | 1.9 % |
| Power + shape, weight tuned on training links | 2.4 % (1.6-3.3) | 0.57 | 17.6 % (14.5-21.0) | 99.8 % | 2.7 % |

Counts for the filtered set: for example 1220 correct of 41,500 probes for complex CSI.

- **The result is bimodal, not sensitive.** Including the low-change links raises identification
  to 17.5 %, and that is exactly their share of the data (76 of 491) identified almost always,
  plus everything else at 2.5 %. There is no middle ground: a link is either fully recognisable
  or at chance.
- **Phase and delay-domain features do not help** (Review B's first priority). Complex CSI is the
  best single matcher at 2.9 %.
- **Combining power and shape does not help** (Review A's third item).
- **More enrolled orientations do not help.** Top-1 for shape is 1.7 %, 1.8 %, 1.8 %, 2.0 % with
  one to four orientations enrolled.
- **Beacons give the same picture** as HT40: 1.9 % to 3.0 % filtered, 17 % all usable.
- **Per held-out angle** the complex matcher ranges from 1.9 % (150 degrees) to 4.1 % (30 degrees).
- **The distance distributions coincide.** For the filtered set, quartiles of the shape distance
  are 0.150 / 0.234 / 0.338 for the same link at another orientation and 0.153 / 0.235 / 0.339 for
  a different link at the same orientation; within one capture they are 0.00002 / 0.00005 /
  0.0001. Figure `P2_distance_distributions.png`.
- **The 100 % "same angle" figure** quoted earlier is a split-half comparison within one 2 s
  capture. It measures within-capture repeatability, as Review A says, not repeat-state
  performance. The low-change links are the nearest thing to a repeat-state measurement: 99.8 %
  re-identified from captures 6 to 25 s apart.

## 4. Proposed framing

**Title along the lines of Review A:** "Can Wi-Fi CSI fingerprints identify a link after antenna
re-orientation?"

**Lead claim (Review A's):** on 415 indoor links, a CSI fingerprint enrolled at several antenna
orientations does not transfer to an orientation that was not enrolled. Identification is 2 to 3 %
against 1.2 % for chance, for amplitude, complex, delay-domain and combined matchers and for two
learned rotation-invariant embeddings. Received power is the only cue that survives, weakly (AUC
0.59).

**Supporting section (Review B's emphasis, with Review A's caution):** why it does not transfer.
Cross-orientation distance matches cross-link distance, does not grow with angular separation,
is not explained by a polarisation model, and cannot be predicted from other orientations. Hinge
displacement is offered as a plausible mechanism, not a demonstrated one.

**Stated plainly as limits:** five orientations at 30 degree spacing; one AP; one single-antenna
observer; receiver positions as the candidate set; power cost measured as RSSI only; 15 % of
positions show no orientation effect and are reported separately as low-change sessions; the same
dataset as the ICWMC 2023 paper, with a different question.

**Not claimed:** a deployable defence, MAC-address unlinkability, or resistance to arrays.

## 5. What is left before writing

1. Read Secur-Fi, WiCloak (open copy), Chan et al. and Wang and Yang in full, and the Twirl poster.
2. Measure the antenna from the router photographs or the hardware, if the state-count bound is
   wanted. Without it the bound is a guess.
3. Decide the venue. WiNTECH is named by both reviews.
4. Rebuild the report around section 4, with the figures from sections 2 and 3.
