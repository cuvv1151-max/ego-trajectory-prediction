# V3.4b | First departure audit

Development only. The case list is conditioned on a paired off-map change
in at least two seeds. Do not extrapolate these proportions to the full set.
The trace collector retains the original city clip index for diffusion noise,
remaps traffic lights and routes, and records local draws [clip,12,16,6,2],
the selected plan and 61 rear-axle states. Inactive draws are NaN and the
fallback has index -1. Raw traces stay under artifacts/v3/v34_traces.

## Reproduction

Boston reproduced off-map and overlap flags for all 54 clip-model-seed
records. The largest absolute mean error change was below 0.000019 m.
Singapore matched both flags on all 462 records. The event table below includes only the original changed seeds.
Times are first outside samples in seconds on the aligned log clock, rounded
to 0.01 s. A dash indicates no paired change in that direction.

| Boston clip | Exiting model | 17 | 37 | 73 |
|---|---|---:|---:|---:|
| 462 | Attention | - | 3.60 | 4.40 |
| 516 | Attention | - | 2.70 | 2.80 |
| 634 | Attention | - | 4.65 | 4.35 |
| 657 | Attention | 5.55 | 5.75 | - |
| 691 | Attention | 5.30 | - | 6.00 |
| 1206 | Attention | 5.85 | 5.85 | - |
| 1304 | Attention | - | 3.55 | 4.55 |
| 1488 | Attention | 4.05 | - | 4.25 |
| 1065 | Flat | 3.90 | 3.90 | 5.00 |

All 16 Attention additions used diffusion in the interval producing the
first exit. Fourteen occurred after 3 s. The active branch does not establish
causation. Earlier plans or accumulated tracking errors may contribute.

## First-exit counterfactual

[Paired events](../results/v34_first_exit.csv) include only seeds changing
status on the 86 repeat clips (9 Boston, 77 Singapore). Attention exits
are regressions against Flat. Flat exits are improvements under Attention.
The 175 events are correlated. One Singapore Flat case used the fallback.

For each of 174 diffusion events we replayed 16 choices (2,784 trials)
from the same state with H2 for five 0.1 s ticks. The original selection
reproduced the state sequence within absolute tolerance 1e-8 and the exit.
Evaluate logged timestamps in the active interval with the original alignment
and final-frame convention. The map test covers rear-axle positions only.
A local alternative avoided both departure and recorded vehicle overlap.
Inside plans have all six 0.5 s waypoints within the evaluated polygons.
Counts below refer to events with at least one such candidate.

| City | Exiting model | Diffusion events | Inside plan | Local alternative | Same candidate meets both |
|---|---|---:|---:|---:|---:|
| Boston | Attention | 16 | 1 | 0 | 0 |
| Boston | Flat | 3 | 1 | 1 | 1 |
| Singapore | Attention | 38 | 5 | 2 | 0 |
| Singapore | Flat | 117 | 18 | 10 | 3 |

Boston clip 462 seed 73 had three inside plans but every H2 rollout
left the map. Singapore had two locally successful Attention substitutions,
both failing the full waypoint test. No guarantee extends beyond the
tested timestamps. These results cannot assign fault to H2 or diffusion.

## Earlier replans

[History](../results/v34_history.csv) uses the original replay state at
each replan. Lag is measured from the last planning tick before departure.
Each cell gives events with any inside draw / those with one available
but the medoid outside. All 54 Attention events used diffusion throughout
these six replans. Only lag zero received counterfactual execution.

| Lag in seconds | Boston (16) | Singapore (38) |
|---|---:|---:|
| 0 | 1 / 1 | 5 / 1 |
| 0.5 | 4 / 4 | 8 / 3 |
| 1 | 4 / 3 | 10 / 5 |
| 1.5 | 9 / 7 | 18 / 10 |
| 2 | 14 / 6 | 27 / 14 |
| 2.5 | 15 / 1 | 33 / 8 |

Earlier three-second horizons cover different stretches of road. The
increase in available inside plans does not prove preventability. Test
earlier substitutions with downstream replanning, then evaluate a causal
rule at every tick on both full development cities. Never use time to
future exit as a model input. Monitor overlap, progress, departure,
hold starts and error. Keep G and the Las Vegas protocol frozen.

## Reproduce after V3.4

Use the two map paths in Boston, Singapore order. Run from the repo root.

~~~sh
python -m v3_reports.v34_trace BOSTON_MAP SINGAPORE_MAP
python -m v3_reports.v34_probe BOSTON_MAP SINGAPORE_MAP
python -m v3_reports.v34_history BOSTON_MAP SINGAPORE_MAP
python -m unittest discover -s tests -p "test_v3*.py"
~~~
