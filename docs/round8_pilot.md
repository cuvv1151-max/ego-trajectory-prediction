# Round 8 pilot: which direction to pre-register

**Exploratory, on development data only.** This pilot chose a direction for the next plan; it confirms nothing. It used:
- all 30 Boston development drives;
- 30 of the 100 Singapore development drives, picked by hash order with the key `round8-pilot:`.

The 70 untouched Singapore drives were not read. Run it with `python -m experiments.round8_pilot run MAP CITY SEED`, then `report`.

## Systems

| Name | Description |
|---|---|
| R0 | Calibrated fixed switch with the pursuit tracker, the round 7 reference |
| M | MPC with the registered round 7 configuration mpc2: w_c = 100, w_m = 10, m = 0 |
| MA | M, with the contact cost counting only vehicles ahead of the ego rectangle's centre |
| MH | M, with positive acceleration offsets removed while the plan moves less than 1 m in 3 s |
| MAH | Both changes |
| S | Distilled student |

On Boston development, M reproduces the round 7 grid row for mpc2 exactly.

## Results

The R0 column gives R0's value: metres for mean error and progress, percent for the rates, m/s³ for jerk. Every other column is that system minus R0, with a 95% drive-bootstrap interval, averaged over seeds 17, 37 and 73.

**Boston, 1,683 clips:**

| Outcome | R0 | M | MA | MH | MAH | S |
|---|---:|---:|---:|---:|---:|---:|
| Mean error | 1.770 | +0.02 | +0.03 | +0.02 | +0.02 | −0.05 [−0.12, +0.02] |
| Box overlap | 7.84 | −5.03 | −3.62 | −4.36 [−5.30, −3.46] | −3.60 | −2.52 |
| Map departure | 4.02 | −0.63 | −0.59 | −0.65 | −0.59 | +1.33 |
| False departure, holds | 1.68 | +2.61 [+0.44, +4.96] | −0.28 | −0.75 [−1.50, −0.12] | −0.84 | +8.59 |
| 2 m crossing, near-rest starts | 44.4 | +5.16 | −2.78 | −4.37 [−8.67, −0.43] | −2.78 | +17.86 |
| Progress | 26.13 | −0.11 | −0.22 | −0.17 | −0.22 | +0.74 |
| Jerk RMS | 0.848 | +0.07 | −0.04 | −0.01 | −0.05 | +0.32 |

**Singapore, 2,457 clips:**

| Outcome | R0 | M | MA | MH | MAH | S |
|---|---:|---:|---:|---:|---:|---:|
| Mean error | 1.621 | +0.03 | +0.02 | +0.02 | +0.02 | +0.15 [+0.10, +0.19] |
| Box overlap | 3.13 | −1.67 | −1.42 | −1.61 [−2.07, −1.15] | −1.41 | +0.35 |
| Map departure | 8.10 | −3.23 | −3.23 | −3.23 | −3.23 | +4.29 |
| False departure, holds | 1.65 | +2.78 [+1.14, +4.48] | −0.35 | −0.52 [−1.39, 0] | −0.52 | +11.98 |
| 2 m crossing, near-rest starts | 12.1 | +1.47 | −2.93 | −2.93 [−5.76, 0] | −2.93 | +19.78 |
| Progress | 23.73 | −0.10 | −0.13 | −0.12 | −0.14 | +0.50 |
| Jerk RMS | 0.829 | −0.03 | −0.09 | −0.07 | −0.10 | +0.44 |

Share of clips whose first overlap involves a vehicle ahead, or a vehicle not ahead:

| System | Boston, ahead | Boston, not ahead | Singapore, ahead | Singapore, not ahead |
|---|---:|---:|---:|---:|
| R0 | 4.61% | 3.23% | 2.16% | 0.98% |
| M | 0.59% | 2.22% | 0.56% | 0.91% |
| MA | 0.57% | 3.64% | 0.57% | 1.14% |
| MH | 0.59% | 2.89% | 0.56% | 0.96% |

## Reading

- **The hold rule fixes what stopped 7a.** MH keeps 87% of M's overlap reduction in Boston and 96% in Singapore. Its false departures fall below R0 instead of rising. Its mean error stays within +0.02 m, and map departure and jerk improve.
- **Restricting contacts to vehicles ahead also stops the false departures, but costs more.** Contacts that start beside or behind the ego vehicle return to R0's level, so overlap falls less.
- **Every repaired variant loses some near-rest starts.** The loss is 3 to 4 pp, and Boston's interval for MH excludes zero. That would fail the round 7 guardrail of −2 pp. The likely cause is braking for a lead vehicle that has only just started to move, whose constant-velocity prediction still overlaps the plan. This has not been tested.
- **The student comparison splits by city.** In Boston, S has 5 cm less error (interval −12 to +2) and fewer overlaps, but leaves 8.6 pp more holds and starts far more often. In Singapore, R0 leads by 15 cm on this subset, as it did by 17.7 cm on the round 7 test drives. Only Singapore drives remain unused, so a confirmation could settle the question for Singapore only.
