# RS: simulated CSI predictability while an antenna turns (TGn models B, C, D)

Run in MATLAB: `matlab/check_against_toolbox.m`, `matlab/run_rotation_sim.m`, `matlab/run_sensitivity.m`,
then `python matlab/real_reference.py <est.npz>` and `python matlab/plot_rotation_sim.py`.

`wlanTGnChannel` has no antenna pattern or orientation. The same clusters (delays, powers, departure
angles, angular spreads) are therefore drawn as rays, and the antenna is turned through them. Without a
turning antenna the rays reproduce the toolbox: rms delay spread within 0.15 ns, frequency correlation
within 0.012, spatial correlation within 0.02 on average (`RS_toolbox_check.json`).

Average over the six channels (B, C, D, each with and without line of sight), 40 MHz, 25 dB SNR:

| Antenna | Coherence angle 5.19 GHz | 2.44 GHz | Shape predicted, 30 degree spacing, 5.19 GHz | 2.44 GHz |
|---|---|---|---|---|
| Panel, centred | 41 | 44 | 94 % | 95 % |
| Panel, 5 cm off centre | 18 | 30 | 73 % | 90 % |
| Panel, 10 cm off centre | 10 | 19 | 37 % | 75 % |
| Stick, wiper swing | 12 | 23 | 48 % | 83 % |
| Stick, tilt without movement | 94 | 94 | 99 % | 99 % |

Assumed, not measured: panel pattern (66 degree beam, -20 dB back lobe), phase centre 0.9 cm in front of
the axis, stick centre 9 cm from the hinge, cross-polarization ratio 6 dB. The prediction figures use a
linear predictor that knows the channel statistics, which is an upper limit for linear methods.
Captures (stick, 5.19 GHz, 408 locations): shape correlation 0.05 at 30 degrees, simulation 0.05 to 0.22.
