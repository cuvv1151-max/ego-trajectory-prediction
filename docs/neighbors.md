# Map-aware traffic pooling on Boston development drives

Keep the distilled student as the main model. Freeze the single-token branch for independent confirmation. All outcomes here are development estimates. The 50 previous Boston test drives stayed closed. The [previous partition](multicity.md) supplies 120 training drives (7,416 scenes) and 30 development drives (1,683 scenes), one initial history per scene.

## What the gate counts

The old corridor fill required an empty 40 m forward strip, lateral distance below 2 m for strip membership, and ego forward speed at least 1 m/s for filling. Its 54 activations on development are incremental. The original student also consumes histories of up to five nearby actors.

| Initial condition | All | Slowing |
|---|---:|---:|
| Scenes | 1683 | 324 |
| Original strip lead | 521 | 94 |
| Directed path lead | 421 | 71 |
| Both agree | 324 | 54 |
| Both select different IDs | 36 | 5 |
| Path only, including low speed | 61 | 12 |
| Strip only | 161 | 35 |
| Strip heading differs by over 120 degrees | 36 | 8 |
| Any new token | 702 | 128 |
| Two or more tokens | 369 | 63 |

Heading flags overlap the other groups. Map matching is a proxy. A missing path can reflect track gaps, diverging lanes, map alignment or direction checks. Neither precision nor recall can be established without independent labels.

- In slowing case 5f35aaba96c8 the ego moved at 10.05 m/s. The path candidate was 23.28 m forward and 2.80 m to the right, outside the strip. A possible missed lead needs lane-boundary and track review.
- In f9cd782307a3 the strip vehicle was 21.22 m ahead and 1.40 m left, heading 162 degrees away from ego with only 0.055 m/s projected forward velocity. This does not establish oncoming motion. The path candidate was 17.95 m left and 11.54 m forward. Check the connector geometry and route before trusting this substitution.

The single branch lowered replay error by 3.61 cm on path-only scenes and raised it by 0.27 cm when IDs differed. These exploratory differences cover full trajectories and cannot isolate the effect of one selection. [Coverage](../results/neighbors_coverage.csv) and [flagged examples](../results/neighbors_cases.csv) use the initial history. Coordinates are ego forward and left in metres. Missing values are blank.

## Controlled comparison

Keep student logits and candidate trajectories frozen at each observation. Build tokens from three consecutive vehicle observations in front within 40 m. Match ego lane history, follow unique successors up to 40 m, and sort path vehicles by arc distance ahead of other mapped traffic. Other vehicles need heading cosine at least 0.5 and absolute lateral offset at most 8 m. These vehicles can provide context without being confirmed adjacent-lane leads. Keep at most five tokens. The single branch takes the first available token, including a fallback when the path is empty.

Each token carries lane membership, original selection, relative geometry, ego speed, relative motion, curvature and junction context. Compare a single token, uniform averaging and learned scalar softmax attention over valid tokens. A linear value projected from each token adjusts the preference for shorter trajectories. The correction is clipped to one logit unit. Empty sets yield zero correction. The attention score is linear and additive, so shared ego terms cancel in the softmax. This limits its ability to condition vehicle importance on ego state.

Train from zero for 100 full-batch Adam updates at 0.03 on 3 s ADE with a 0.001 squared-weight penalty. Repeat on student seeds 17, 37 and 73. Recompute observations at 12 decisions over six seconds with nonreactive recorded traffic. Slowing uses the logged speed drop above 1 m/s by 3 s for grouping only. Reuse cached student metrics after checking the split and tokens.

| Branch | 3 s ADE (m) | 6 s mean (m) | 6 s slowing (m) | Overlap | Off map |
|---|---:|---:|---:|---:|---:|
| Student | 0.50398 | 1.72005 | 2.69631 | 5.328% | 5.348% |
| Single | 0.50282 | 1.71412 | 2.66113 | 5.268% | 5.328% |
| Uniform | 0.50286 | 1.71521 | 2.66232 | 5.328% | 5.308% |
| Attention | 0.50286 | 1.71524 | 2.66228 | 5.328% | 5.308% |

![Paired development changes](../figures/neighbors.png)

Average seeds before 5,000 paired drive bootstrap draws. Single minus student was -0.59 cm overall (95% interval -1.10 to -0.05) and -3.52 cm when slowing (-4.75 to -2.22). Attention minus single was +0.12 cm when slowing (-0.26 to +0.53). The [attention weights](../results/neighbors_weights.csv) had mean total variation distances of 0.0025 to 0.0121 from uniform on multi-token scenes. The evidence does not show a reliable advantage for learned pooling. Intervals are descriptive and unadjusted for selection. Replay overlap and off-map measures are proxies.

[Open scores](../results/neighbors_open_scores.csv) | [Open contrasts](../results/neighbors_open_pairs.csv) | [Replay scores](../results/neighbors_loop_scores.csv) | [Replay contrasts](../results/neighbors_loop_pairs.csv)

## Confirmation and reproduction

The local Boston and Pittsburgh Train archives contain 234 and 204 parent drives, respectively. All are assigned or excluded. The [local weight fingerprints](../results/neighbors_confirmation.json) record the selected branch. Keep a fresh log set separate from all development work. Verify parent, scene and anchor disjointness before scoring. Compare the fixed single branch to the student. Require a negative upper 95% paired bound for slowing error and no increase in overall error, overlap or off-map point estimates. Report start and hold crossing as secondary metrics. A new city also introduces a domain shift.

Start from the [multi-city](multicity.md) train and dev caches including student replay scores. Set BOS to the Boston GeoPackage and ROOT to the nuPlan folder containing the archives and data/cache/mini. Run in Bash from the repository root.

~~~bash
set -e
python -m experiments.neighbor_cache "$BOS"
python -m experiments.neighbor_attention
python -m experiments.neighbor_audit
for seed in 17 37 73
do
    python -m experiments.neighbor_loop "$BOS" "$seed"
done
python -m experiments.neighbor_loop
python -m experiments.neighbor_lock "$ROOT"
cp artifacts/joint/neighbors_*.csv results/
cp artifacts/joint/multicity/neighbors/confirmation.json results/neighbors_confirmation.json
python -m experiments.plot_neighbors
python -m unittest discover -s tests
~~~
