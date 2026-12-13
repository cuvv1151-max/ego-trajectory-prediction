# Scoring four frozen trajectories

Keep the student. Adaptive temperature reduces three-second ADE by 3.03% but increases six-second mean replay error by 2.97 cm. Every alternative increases false departures during recorded holds.

![Paired effects in centimetres](../figures/score_calibration.png)

## Development results

Use 7,416 training scenes across 120 Boston drives and 1,683 development scenes from 30 other drives. Keep the previous test drives sealed. Numbers average seeds 17, 37 and 73. Report mean position errors in metres. Start and hold columns show the fraction crossing 2 m during replay. Higher is desirable for the 105 starts and lower for the 357 holds.

| Scoring | ADE | Replay | Start | Hold | Overlap | Off map |
|---|---:|---:|---:|---:|---:|---:|
| Student | 0.50398 | 1.72005 | 65.40% | 10.27% | 5.33% | 5.35% |
| Fixed T=2 | 0.49191 | 1.73813 | 73.97% | 16.53% | 5.43% | 5.43% |
| Adaptive | 0.48872 | 1.74973 | 75.87% | 17.74% | 5.45% | 5.63% |
| ADE residual | 0.49216 | 1.71746 | 71.11% | 13.35% | 5.35% | 5.37% |
| ADE + ranking | 0.49164 | 1.72368 | 71.75% | 13.82% | 5.49% | 5.31% |
| Joint | 0.48895 | 1.78739 | 78.73% | 24.46% | 5.45% | 5.68% |

Adaptive T averaged 2.86 on initial observations. It preserves candidate ordering. Top-1 ADE stayed at 0.53936 m. The blended trajectory changed. Hold replay error rose from 0.309 to 0.490 m and turn error from 4.711 to 4.930 m while slowing improved from 2.696 to 2.626 m. The hold group alone contributes about +3.83 cm to the overall replay change before offsets in other scenes. Repeated forward motion from mixing moving and stopped modes is a hypothesis. Check per-decision displacements before inferring the mechanism.

Adding the pairwise term to the same ADE residual head changed open ADE by -0.52 mm (95% interval -1.52 to +0.43 mm) and replay by +6.22 mm (+1.21 to +11.20 mm). The ADE-only head changed replay by -2.59 mm (-14.74 to +9.13 mm). These exploratory intervals use 5,000 paired drive resamples after averaging seeds. They are conditional on the seeds and unadjusted for multiple comparisons.

[Per-seed scores](../results/score_calibration_scores.csv) and [paired differences](../results/score_calibration_pairs.csv) use fractions for rates. Differences are mode minus reference.

## Reproduction

Start with the [neighbor training caches](neighbors.md) and [student development replay](multicity.md). Set BOS to the Boston GeoPackage in Bash.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.score_calibration "$BOS" "$seed"
done
python -m experiments.score_report
cp artifacts/joint/score_calibration_*.csv results/
python -m experiments.plot_score_calibration
python -m unittest discover -s tests
~~~

The seven candidate inputs are scaled endpoint XY, centered endpoint XY, last-step displacement XY and centered log probability. Adaptive temperature uses the across-mode means and population standard deviations with a linear layer and exponential tanh transform bounded between 2/3 and 6. The linear residual adds at most two logit units in either direction before temperature scaling. Joint learns both. All trainable layers start at zero. Fit one recorded history per scene for 100 full-batch Adam steps at 0.03 with a 0.001 squared-weight penalty. The ranking variants add 0.05 times a margin loss (0.2) weighted by positive candidate ADE differences capped at 2 m. This optimizes displacement, with no claim of probabilistic calibration. Recompute candidates and scores at each of 12 decisions with nonreactive traffic.

## Next experiments

1. Compare ego-conditioned cross-attention to single and uniform pooling at T=1. Track slowing error, false departures, overlap and off-map together.
2. Separate start and hold intent, then test lane-guided turn candidates at matched K.
3. Evaluate longer histories and multitask learning independently.
4. Freeze before scoring fresh Singapore logs after disjointness checks. Reserve additional untouched logs if planning changes follow.
5. Compare MPC and PPO with the same initial conditions and traffic assumptions.
