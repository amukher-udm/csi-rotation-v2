# Antenna rotation as a defence against CSI link fingerprinting: novelty and feasibility

Status: screen plus related-work check. Related work was read at abstract and summary level, not
full text, so every citation below needs to be verified before it goes into a paper.

## 1. The idea in one paragraph

A static Wi-Fi transmitter has a stable CSI signature at any fixed sniffer. That signature lets a
passive observer re-identify the link (and so the device's position) across sessions, even when
MAC addresses are randomised. If the transmitter re-orients its antenna, the signature at the
sniffer changes. The question is whether the new signature can still be linked to the old one.
This is the opposite objective to the ICWMC paper: there, rotation adds independent evidence to
*authenticate* a location; here, rotation is used to make a location *unlinkable*.

## 2. What the data shows

415 links (HT40 frames; 417 with beacons), five antenna angles each, the 76 no-rotation locations
excluded. The attacker enrols a link at four angles and must re-identify it at the fifth among 83
held-out links (chance 1.2 % top-1). Learned attackers are trained on the other 332 links, so
they model an adaptive attacker who knows the defence and has collected rotating links elsewhere.

| Attacker | Top-1 (HT40) | Top-5 | Verification AUC | Top-1 (beacons) |
|---|---|---|---|---|
| Control: same angle (no rotation) | 100 % | 100 % | 1.000 | 99.9 % |
| A0 raw amplitude-shape matcher | 2.0 % | 8.7 % | 0.52 | 1.9 % |
| A1 received power only | 2.2 % | 10.1 % | 0.59 | 3.1 % |
| A2 rotation-robust statistics (power, delay spread, flatness, notch depth, frequency correlation) | 2.0 % | 9.6 % | 0.56 | 3.2 % |
| A3 LDA embedding trained for rotation invariance | 3.4 % | 11.5 % | 0.57 | 2.6 % |
| A4 neural embedding, supervised contrastive loss | 2.6 % | 8.9 % | 0.54 | 2.4 % |
| Chance | 1.2 % | 6.0 % | 0.50 | 1.2 % |

- Rotation takes re-identification from 100 % to within a factor of three of chance, and training
  for rotation invariance does not help. Standard deviation over folds is 0.4 to 1.0 points.
- Enrolling more angles does not help the attacker (raw matcher: 1.2 % with one enrolled angle,
  2.0 % with four).
- The only measurable leak is average received power (AUC 0.59), consistent with the earlier
  finding that power is the only link statistic that survives rotation (intraclass correlation
  0.33 to 0.44).
- **Cost.** A uniformly random angle costs 0.4 dB on average against the upright position; 20 % of
  random choices are more than 3 dB below upright and 6 % more than 6 dB. Choosing randomly among
  the two best angles of a link is 1.8 dB *better* than upright, but leaves only two states.

Numbers: `S2_privacy.json`, script `src/s2_privacy.py`.

## 3. Related work and where this sits

| Family | Examples | How it works | Relation |
|---|---|---|---|
| Signal-domain CSI obfuscation | Cominelli et al. (CSI randomisation, Computer Networks 2021; WiNTECH 2020), AntiSense (2022), WiCloak (IPSN 2024), seemoo-lab csicloak | Transmitter pre-distorts the waveform so the estimated CSI is wrong | Closest in goal. Needs PHY access; may need receiver cooperation |
| Attack on that family | Stephan, Euchner, ten Brink, arXiv 2508.02553 (2025) | A multi-antenna receiver removes the distortion by blind channel identification, because it is one common filter on every receive antenna | The main opening: a physical change is not a common filter |
| Environment-domain obfuscation | IRShield (IEEE S&P 2022), RIS masks (RISEC, PrivISAC) | A reconfigurable surface near the router randomises the channel | Same principle (change the real channel) but needs extra hardware and targets motion sensing |
| Antenna-domain randomisation for other goals | Pan et al., rotating log-periodic antenna for key generation and MITM resistance (arXiv 2106.02731, 2007.03201); reconfigurable-antenna secrecy (arXiv 1402.0993); smart-antenna beam switching against RSS localisation (Wang, Virginia Tech) | Antenna state changes the channel | Same mechanism, different goal; small prototypes or theory; none measures CSI linkability |
| Rotatable / movable antenna security | arXiv 2504.10473, 2412.19656 and others | Optimise orientation for secrecy rate | Theory and simulation only |
| Device fingerprinting | micro-CSI / DeepCRF (arXiv 2411.06925), RF-Veil (SIGMETRICS 2021) | Hardware imperfections identify the chipset regardless of channel | A limit: rotation hides the link, not the device |
| Mechanical Wi-Fi antennas for performance | Twirl (MobiSys 2017 poster), Hermes (MobiWac 2018), Taya et al. (CCNC 2026) | Re-orient for throughput | Show the hardware is practical; none looks at privacy |
| ICWMC 2023 (RCSI-AS) | this dataset | Rotation as extra authentication evidence | Same data and mechanism, opposite objective |

**Corrections after reading the closest papers in full** (details and read status per paper are in
`EXTERNAL_REVIEW_BRIEF.md`, section 4):

- Cominelli et al. protect the location of a *person* (device-free localisation by a hidden
  receiver), not a link or device signature. It is the same family of defence but a different
  threat from the one tested here.
- IRShield hides *human motion*, not location, and does not measure how different the channel is
  between states.
- In Pan et al. the mechanical rotation is simulated; the experiments use an electronically
  reconfigurable antenna. The iJam demo does rotate a log-periodic antenna, with five modes and
  qualitative results. Both assume antenna states give independent channels and neither measures it.
- arXiv 2508.02553 does not consider physical-channel defences, and its triangulation attacker
  was barely affected by obfuscation at all. A geometric multi-antenna attacker is the hard case
  for rotation too.
- Taya et al. and the rotatable-antenna tutorial report single line-of-sight links only.
- The ICWMC paper contains no privacy claim and no same-location cross-angle statistics.

A consequence: the measured independence and unpredictability of antenna states is itself new for
the antenna-randomisation literature, which assumes it.

I found no work that uses mechanical re-orientation of a stock antenna as a CSI obfuscation
defence, and none that evaluates any antenna-domain defence against link re-identification on
hundreds of real links.

## 4. The novelty claim that can be defended

1. **First large-scale measurement of physical-domain CSI obfuscation by antenna re-orientation**:
   415 indoor links on commodity hardware, against five attackers including two trained for
   rotation invariance.
2. **A quantified residual leak**: only average power survives, and it is worth an AUC of 0.59.
3. **A quantified cost**: 0.4 dB on average, with the privacy-versus-link-quality trade-off from
   restricting the angle set.
4. **Positioning against signal-domain defences**: no PHY modification, no receiver cooperation,
   and not a common filter. This last point is an argument, not something the data proves.
5. **The idea 1 result as supporting evidence**: an attacker cannot predict the CSI at a new angle
   from other angles, by interpolation, a physical model, or a learned model.

## 5. What a reviewer will attack, and whether the data can answer

| Objection | Can this data answer it? |
|---|---|
| Only five states. An attacker who has seen the same angle before matches 100 % (the control). | No. The defence needs many distinct states, and the number available depends on the angular coherence width, which 30-degree steps cannot measure. This is the biggest gap. |
| A multi-antenna attacker uses angle of arrival, which a hinge rotation barely changes. | No. The sniffer has one antenna. |
| Device fingerprints (micro-CSI, CFO) survive. | No. There is one AP. It has to be scoped out. |
| The "links" differ by sniffer position, not transmitter position. | Partly. Each location is a distinct transmitter-sniffer geometry, so it is a link signature; it should be stated plainly. |
| This is the ICWMC observation again. | The underlying fact (CSI differs across angles) is shared. The objective, attacker model, adaptive-attacker evaluation and cost analysis are new. A reviewer who knows the ICWMC paper may still see it as a companion. |
| Sensing privacy (hiding human motion) is not shown. | No. |

## 6. Assessment

- **Novelty:** moderate. The mechanism is known in key generation and the goal is known in CSI
  obfuscation; the combination and the scale are new.
- **Strength of evidence for the scoped claim:** high. The effect is large, the control is clean,
  and adaptive attackers fail.
- **Fit:** a short measurement paper or letter (for example a WiSec short paper, an IEEE
  letter, or a security workshop). It is unlikely to carry a full paper at a top venue without
  finer angle steps and a multi-antenna attacker, neither of which this data has.
- **Remaining work with this data:** single-packet attackers, re-identification versus gallery
  size, an information-leakage estimate in bits, the trade-off curve for restricted angle sets,
  and the 0/180 locations as a seven-state case. Roughly a day of work, plus full reading of the
  six closest papers.
