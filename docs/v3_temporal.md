# V3.1 | Temporal vehicle histories

Development prototype only. No fitted weights, closed-loop metrics or planner selection.
The registered v2 implementation stays unchanged. The audit accepts Boston and Singapore only.

## Question

V2 already mixes ego, vehicle and map tokens with a three-layer Transformer.
Does encoding time explicitly before vehicle interactions improve the planner?
Keep the map, scene mixer and diffusion head architecture fixed.

| Variant | Vehicle history | Parameters |
| --- | --- | ---: |
| flat | Original flattened five-frame MLP | 1,176,514 |
| mean | Frame MLP with relative time and masked average | 1,173,186 |
| attention | Same frame MLP, temporal Transformer, current token | 1,305,666 |

Absent vehicles are skipped. Missing frames cannot supply keys or values.
Attention has extra capacity. If it wins, compare a parameter-matched feedforward control
before attributing the effect to attention.

## Input audit

Run from the repository root in the project Python environment with the existing
artifacts/v2 development samples and matching segment caches.

```sh
python -m unittest discover -s tests -p "test_v3*.py"
python -m v3.audit
python -m experiments.round9_prelock check
```

Detailed counts are in [v3_history_audit.json](../results/v3_history_audit.json).
Each clip contributes seven correlated observations. Counts describe input slots
after preprocessing, capped at 48. They do not measure traffic density or relevance.

| City | Drives | Clips | Rows | No vehicles | Mean vehicles | Incomplete histories among present vehicles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Boston | 30 | 1,683 | 11,781 | 86 | 18.41 | 8.35% |
| Singapore | 100 | 8,075 | 56,525 | 9,186 | 4.31 | 7.78% |

G selects diffusion at speeds of at least 2/3 m/s. Applying that threshold to cached
observations gives the following proxy. Closed-loop speeds may differ.

| City | Eligible rows | Empty | Two or more | Mean vehicles |
| --- | ---: | ---: | ---: | ---: |
| Boston | 8,283 | 86 | 8,074 | 18.74 |
| Singapore | 44,078 | 8,382 | 26,793 | 3.92 |

The city gap warrants checking upstream track availability and filtering before
interpreting it as a difference in driving conditions. Empty rows supply no direct
vehicle signal. Learned changes to shared layers can still affect those rows.

Smoke checks use eight rows per city spread over vehicle counts and random weights.
The diffusion output head starts at zero. Finite outputs alone cannot establish
history use. A separate synthetic test checks temporal gradients after a head update.

## Proposed development comparison

1. Use the same A3 data split, mirroring, training budget and seeds 17, 37, 73 for each arm.
   Keep the development caches out of fitting. Check feature availability by drive first.
2. Hold the low-speed v1 fallback, 16-sample medoid, noise and H2 execution fixed.
   Report city-level paired changes in closed-loop error, overlap, false starts and latency.
3. Stratify by initial cached vehicle counts (0, 1, 2+) and history completeness.
   Resample paired drives for uncertainty. Keep the v2 safety criteria.
4. Keep Las Vegas out of V3 selection. Reserve a fresh holdout for future confirmation.
