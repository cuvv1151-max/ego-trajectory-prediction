# Ego-conditioned cross-attention at T=1

Keep the frozen student and retain Single for independent confirmation. Boston development error increased by 1.09 cm versus the student (95% paired drive interval +0.22 to +2.06 cm) and 1.69 cm versus Single (+0.85 to +2.60 cm). The prior Boston test remains sealed.

![Development error contrasts](../figures/cross.png)

## Design

Use the [map-token study](neighbors.md) caches. There are 7,416 initial training scenes from 120 drives, including 3,233 with a valid token, and 1,683 development scenes from 30 drives. The student and generator remain frozen. Each decision uses up to five vehicles with 14 observed features. The query is a compact summary of ego speed, curvature, junction status and the mean predicted XY at the first and last waypoints of the four student candidates. It has no access to recorded future positions. This variant uses no separate history encoder.

Four scaled dot-product heads of width four attend over projected vehicle keys. A tanh value encoder and zero-initialized output projection produce a scalar correction favoring shorter or longer candidates, clipped to one logit unit. Invalid tokens receive zero weight. Empty sets recover the student. The matched uniform control uses identical value and output layers with equal weights. Both new variants start from the same initialization per seed and use 100 full-batch AdamW steps at 0.01, weight decay 0.01, minimizing three-second blended ADE on active scenes. The previous linear branches used different optimizers and regularization. Use the matched comparison to isolate learned pooling.

## Results

Means across seeds 17, 37 and 73. ADE spans 3 s. Other errors are mean position errors in metres over 12 decisions in 6 s of nonreactive log replay. The first four rows reuse previously saved replay metrics and recompute open-loop scores. Both new branches rerun all development scenes.

| Branch | ADE | Replay | Slowing (324) | Multi (369) | Multi slowing (63) | Hold crossing | Start crossing |
|---|---:|---:|---:|---:|---:|---:|---:|
| Student | 0.50398 | 1.72005 | 2.69631 | 1.04650 | 1.90703 | 10.27% | 65.40% |
| Single | 0.50282 | 1.71412 | 2.66113 | 1.03102 | 1.83664 | 9.99% | 65.40% |
| Linear mean | 0.50286 | 1.71521 | 2.66232 | 1.03654 | 1.83402 | 10.08% | 65.08% |
| Linear attention | 0.50286 | 1.71524 | 2.66228 | 1.03640 | 1.83391 | 10.08% | 65.08% |
| Matched uniform | 0.50417 | 1.73287 | 2.69536 | 1.06211 | 1.96221 | 10.46% | 65.71% |
| Cross | 0.50384 | 1.73099 | 2.68473 | 1.05281 | 1.93876 | 10.36% | 65.71% |

Cross minus matched uniform was -0.19 cm overall (-0.60 to +0.27 cm). Versus the student, slowing changed by -1.16 cm (-3.79 to +1.44 cm). These intervals include zero. Hold crossing changed by +0.09 percentage points (-0.20 to +0.43). Overlap rose from 5.33% to 5.45% and off-map fell from 5.35% to 5.23%. These are replay proxies. Intervals use 5,000 paired resamples of complete drives after averaging the fixed seeds, without multiplicity correction.

Mean per-head total variation from uniform at the initial multi-token step ranged from 0.279 to 0.433 across seeds. Unequal weights alone cannot establish correct vehicle selection. The correction only changes preferences by longitudinal endpoint. Next test a start/hold classifier with historical features and a false-departure constraint. Evaluate route coverage separately.

[Scores](../results/cross_scores.csv) | [Cross minus reference](../results/cross_pairs.csv) | [Attention concentration](../results/cross_weights.csv)

## Reproduce

After the neighbor study, set BOS to the Boston GeoPackage and run in Bash.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.cross_attention "$BOS" "$seed"
done
python -m experiments.cross_report
cp artifacts/joint/cross_*.csv results/
python -m experiments.plot_cross
python -m unittest discover -s tests
~~~
