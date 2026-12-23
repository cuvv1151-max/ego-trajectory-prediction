# V3.5 | Which clips benefit from reranking?

Run `python -m v3_reports.v35_analysis` from the repository root after V3.4d.
The script reads Boston and Singapore development artifacts only. It checks
model and input fingerprints, source, clip order and drive labels, and
reconciles the all, pilot and remainder differences with v34d_paired.csv
within 1e-7. No parameter updates or Las Vegas evaluation.

## Scope

Six seconds of non-reactive replay with H2. M2 changes the Attention medoid
by adding map and constant-velocity overlap costs. M3 adds acceleration and
endpoint shortfall penalties together. The comparison cannot separate
individual cost terms. Negative deltas mean the candidate reduced the metric.
For each clip, average paired differences over seeds 17, 37 and 73 before
resampling drives 5,000 times with replacement (seed 20261212). Intervals
are pointwise 95% percentiles without multiplicity adjustment. These are
exploratory estimates, including the remainder after excluding 9 Boston and
77 Singapore clips selected for the pilot by prior outcomes.

## M2 minus Attention on the remainder

| City | Clips / drives | Mean error mm [95%] | Final error mm | Overlap pp [95%] | Off-map pp [95%] |
|---|---:|---:|---:|---:|---:|
| Boston | 1674 / 30 | -4.34 [-8.54, +0.36] | -38.04 | -0.239 [-0.438, -0.020] | +0.040 [-0.076, +0.145] |
| Singapore | 7998 / 100 | -5.46 [-7.12, -3.81] | -23.98 | -0.138 [-0.214, -0.067] | -0.329 [-0.434, -0.224] |

The Boston full-set off-map decline includes 7 removed flags and zero
added flags on just 9 pilot clips. Outside the pilot, 3 were removed and
5 added. Boston mean error also has an interval spanning zero after exclusion.
Overlap decreased at each seed in both cities. The moving group accounts for
11 of 12 net removed overlap flags in Boston and 32 of 33 in Singapore.
It is also the largest group (1184 and 6267 clips). No logged hold changed
its 2 m departure flag under M2. These flags measure replay events only.

| City | Overlap removed / added | Off-map removed / added |
|---|---:|---:|
| Boston | 24 / 12 | 3 / 5 |
| Singapore | 49 / 16 | 108 / 29 |

Each count is a clip-seed pair. None of the 28 added overlap flags
recurred on the same clip across seeds. Singapore clip 6522 added off-map
flags at seeds 17 and 37, with no flag change at 73. Review these three
traces together. Boston 1108 worsened on all seeds (mean +1.392 m).
Singapore 60 worsened on average (+2.492 m) but improved at seed 17.
Trace the first differing choice, costs and executed path before attributing
these changes to a particular mechanism.

## M3 minus M2 on the remainder

Boston and Singapore progress increased by 20.30 and 38.40 mm, while
executed jerk RMS increased by 0.0274 and 0.0387 m/s^3. Singapore mean
error increased by 13.27 mm [9.15, 17.52]. A penalty on candidate
acceleration does not guarantee lower executed jerk after replanning.
Keep M2 for investigation. Leave the frozen planner unchanged. Next,
compare map-only, overlap-only and combined costs on matched development
clips to distinguish their contributions.

## Reading the exports

- v35_groups.csv includes full, pilot, remainder and five disjoint remainder
  groups. Moving starts at 0.5 m/s. At lower speeds, logged peak displacement
  at most 0.5 m defines hold, below 2 m otherwise defines creep, and at least
  2 m defines a start (near below 0.1 m/s, rolling otherwise). These labels
  are for evaluation only. Distances are metres and flags are fractions.
  Repeated changes count clips with the same direction in at least two seeds.
- v35_flips.csv lists each changed remainder clip and flag for M2, with
  +1 added, -1 removed, 0 unchanged and mean error delta in metres.
- v35_cases.csv ranks M2 mean error changes by direction, selecting up to
  five distinct drives per city per direction. Net flags sum across seeds.
  Both case files use zero-based city-local indices into the V3.4d arrays.
