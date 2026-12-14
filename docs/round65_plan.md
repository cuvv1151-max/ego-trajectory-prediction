# Round 6.5 plan: seed 17's bias and starts without a lead vehicle

**Status: pre-registered.** This plan was written after the [round 6 analysis](round6_analysis.md) and before any of the 290 reserved Singapore drives was read. It fixes the data roles, the two candidate fixes, a stop rule and the confirmation criteria. A separate lock will freeze the chosen variants before the single confirmation run.

## Data roles

| Data | Drives | Role |
|---|---:|---|
| Boston training | 120 | All fitting: calibration, gate inputs and gate weights |
| Boston development | 30 | Development comparisons. Used in six earlier rounds, so estimates are optimistic |
| Singapore development | 100 | Development only: reserve ranks 1 to 100 |
| Singapore holdout | 50 | Sealed until the confirmation lock: reserve ranks 101 to 150 |
| Singapore remainder | 140 | Untouched: reserve ranks 151 to 290 |
| Round 6 test drives | 100 | Not used for development. Any reuse is labelled exploratory |

The reserve ranks follow the `singapore-v1` hash order already used for the [Singapore selection](singapore.md). The split reads drive names only. `python -m experiments.round65_split` writes the local lists and publishes their hashes in `results/round65_split.json`.

## Fix A: calibrate each seed's base model

**Finding.** Seed 17's quadratic fusion model shows the same bias on the Boston training drives as on the test drives. On moving training clips it plans 0.966 of the driven distance at 3 s, with a lateral bias of −0.21 m. The seed 17 linear model and the other seeds do not show it.

**Fix.** For every seed, fit a correction to the quadratic base model on Boston training clips with initial speed of at least 0.5 m/s, by least squares at each of the six horizons k:
- Longitudinal: x′ = a_k · x.
- Lateral: y′ = y + c_k · v₀, where v₀ is the constant-velocity speed from history.

Both terms vanish for a stationary vehicle. The linear model is left unchanged: it runs only while the start gate is open, below 0.5 m/s, and the experts replace its longitudinal plan there. The form is fixed here and is not tuned on development data.

## Fix B: a start cue that needs no lead vehicle

**B1, feasibility, Boston training drives only.** Take stopped situations with no lead vehicle at t = 0: initial speed below 0.1 m/s and no vehicle within 40 m ahead and 2 m to either side. Starts reach at least 2 m within 6 s; holds stay within 0.5 m. Using drive-grouped 4-fold cross-validation, fit a logistic model on the current 14 gate inputs plus these candidates:
- the signal state of the ego approach: red, green, unknown, and a recent change;
- the distance to the mapped stop region;
- whether the ego vehicle is inside an intersection.

**Stop rule.** If the cross-validated area under the ROC curve is below 0.70, fix B stops. It is then reported as not feasible with the available inputs.

**B2, only if B1 passes.** Fit a second gate on the Boston training drives, with the same logistic form and its threshold at the 98th percentile of training holds. Open the start experts when either gate opens. Compare it on Boston development and Singapore development.

## Choosing what to confirm

After development, the confirmation lock names A, B or both. A variant goes forward only if, on Boston development and Singapore development separately, it meets two conditions:
- it moves its primary outcome in the intended direction;
- it stays inside the guardrails below.

If neither variant qualifies, there is no confirmation run, and round 7 proceeds with the current system.

## Confirmation criteria

The confirmation runs once on the 50 Singapore holdout drives. It uses the round 6 machinery:
- frozen systems, seeds 17, 37 and 73;
- full replay of every clip;
- per-clip seed means and 5,000 paired drive resamples.

Each variant is compared with the current fixed switch.

| Variant | Primary outcome | Passes if |
|---|---|---|
| A | Replay mean error, all clips | Upper 95% bound < 0 |
| B | 2 m crossing on near-rest starts without a lead vehicle | Lower 95% bound > 0 |

Guardrails apply to both:
- hold false departure: upper bound ≤ +1.5 percentage points;
- overlap rate and off-map rate: point estimates ≤ +0.5 percentage points.

The verdicts are:
- **Inconclusive** if a primary group has fewer than two contributing drives.
- **Confirmed** if the primary outcome and all guardrails pass.
- **Not confirmed** if only the primary outcome fails.
- **Rejected** if any guardrail fails.

Results are reported in full, including per-seed values and results with and without seed 17.

## Commitments

- **What stays fixed:** the split, the fix forms, the stop rule and the confirmation criteria do not change after this plan is pushed.
- **Development data:** development runs may compare variants. They may not touch the holdout or the round 6 test drives.
- **Reporting:** any deviation is reported as such.
