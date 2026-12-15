# Round 8 development

This page records development for the [round 8 plan](round8_plan.md). The 70 round 8 test drives have not been read.

## Implementation

The candidates live in `src/models/mpc_hold.py`. The round 7 MPC module is untouched, so the round 7 lock stays valid.
- **H0** reproduces the pilot's hold variant exactly on 300 real development clips.
- **H1** estimates each vehicle's acceleration from three observations. A test confirms it: behind a vehicle that started 1 s earlier, constant velocity predicts a contact for an ego vehicle accelerating at 2 m/s², while constant acceleration sees the vehicle pulling away.
- **H2** leaves faster vehicles ahead out of the contact cost. On 300 Singapore clips, H1 changed 15% of trajectories relative to H0, and H2 changed under 1%.

Development replays compare each candidate with the round 7 R0 replays, which reproduced the round 6.5 calibrated replays exactly. Each replay covered every development clip with all three seeds. The full tables are in `results/round8_mpc_boston.csv` and `results/round8_mpc_singapore.csv`.

## Results

Differences against R0, averaged over seeds. Intervals are 95% drive-bootstrap intervals. R0 values:
- **Boston:** 7.84% overlap, 4.02% map departure, 1.770 m mean error, 1.68% false departure, 44.4% near-rest crossing.
- **Singapore:** 3.32% overlap, 7.53% map departure, 1.615 m mean error, 1.81% false departure, 12.0% near-rest crossing.

| Outcome | Boston H0 | Boston H1 | Boston H2 | Singapore H0 | Singapore H1 | Singapore H2 |
|---|---:|---:|---:|---:|---:|---:|
| Box overlap | −4.36 pp | −4.16 pp | −4.26 pp (−5.20 to −3.36) | −1.73 pp | −1.71 pp | −1.68 pp (−1.98 to −1.41) |
| Map departure | −0.65 pp | −0.61 pp | −0.65 pp | −2.97 pp | −2.93 pp | −2.98 pp |
| Mean error | +0.018 m | +0.012 m | +0.019 m (−0.002 to +0.040) | +0.009 m | +0.008 m | +0.009 m (0.000 to +0.018) |
| False departure, holds, upper bound | −0.12 pp | −0.12 pp | −0.12 pp | −0.06 pp | −0.03 pp | −0.06 pp |
| 2 m crossing, near-rest starts | **−4.37 pp** | **−2.78 pp** | −1.59 pp (−4.53 to +0.48) | −0.93 pp | −0.72 pp | −0.93 pp (−1.94 to −0.11) |
| 2 m crossing, rolling starts | −12.7 pp | −17.5 pp | −12.7 pp | −1.1 pp | −1.7 pp | −0.9 pp |
| Progress | −0.17 m | −0.17 m | −0.17 m | −0.10 m | −0.11 m | −0.10 m |
| Jerk RMS | −0.005 | +0.013 | −0.003 | −0.069 | −0.065 | −0.069 |

## Selection

`python -m experiments.round8_mpc select` writes `results/round8_selection.json`.
- **H0 and H1 fail G4 in Boston.** Their near-rest crossing falls by more than 2 pp.
- **H2 is the only candidate passing every check in both cities,** so it goes forward as R1.
- **The test runs C1 and C3.** C1 compares R1 with R0; C3 compares R0 with the student S.

**Risks for the test.**
- Boston's interval for H2's near-rest change reaches −4.5 pp. The test drives are in Singapore, where development gave −0.9 pp.
- Rolling starts are not a guardrail. In Boston they fall by 12.7 pp, which is 21 clips. Singapore development showed −0.9 pp.

## Confirmation run

1. Lock with `python -m experiments.round8_confirm lock SINGAPORE_MAP`, then push `results/round8_lock.json`. The public lock unseals the test drives.
2. Ingest with `python -m experiments.round8_prepare ARCHIVE SINGAPORE_MAP`, then push `results/round8_test_ingest.json`.
3. Replay with `python -m experiments.round8_confirm eval-all SINGAPORE_MAP`.
4. Report with `python -m experiments.round8_confirm report`. It writes the scores, decisions, first-contact sides and run times.

The full path was checked on 120 clips of the round 6b test cache, without using any outcome.
