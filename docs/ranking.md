# Selecting one of four frozen trajectories

The learned scorer reduces ADE against the decoder's original highest score on all 17 Pittsburgh development drives. The comparison to a single-query decoder is inconclusive. Reranking helps starts but increases false starts during recorded holds.

![Ranking tradeoffs](../figures/ranking.png)

## Results

Window-weighted errors in metres, averaged over seeds 17, 37 and 73. False starts count predicted peak displacement of at least 2 m in the 10,975 hold windows. Starts comprise 1,610 windows. Both groups have initial speed below 0.5 m/s. A recorded hold stays within 0.5 m and a start reaches at least 2 m. Miss means final error above 2 m.

| Selector | ADE | Start ADE | Hold ADE | False starts |
|---|---:|---:|---:|---:|
| Original maximum logit | 0.5904 | 1.4878 | 0.0688 | 0.27% |
| Probability-weighted medoid | 0.5773 | 1.3026 | 0.0817 | 1.08% |
| Closest to single-query forecast | 0.5663 | 1.2685 | 0.0858 | 1.51% |
| Learned motion | 0.5678 | 1.2953 | 0.0779 | 1.21% |
| Motion + interactions | 0.5675 | 1.2814 | 0.0809 | 1.25% |
| Full including maps | 0.5409 | 1.2566 | 0.0832 | 1.24% |
| Full + post-hoc hold guard | 0.5421 | 1.3599 | 0.0728 | 0.70% |

Full versus original lowers FDE from 1.4096 to 1.2814 m, miss rate from 24.79% to 21.40% and the share with a sample outside map polygons from 2.16% to 0.82%. It changes 41.36% of selections. The fraction picking the smallest ADE rises from 38.96% to 44.79% overall and from 9.75% to 15.34% at starts. In the previous seed-17 example (development index 24783), both choose the near-stationary path, still missing the start. The four candidates stay fixed, so their hindsight minima cannot improve.

Paired ADE differences (5,000 whole-drive bootstrap draws with the out-of-fold predictions fixed):

- Full minus original is -0.04949 m, 95% interval [-0.05297, -0.04562].
- Adding explicit interactions to motion changes ADE by -0.00031 m [-0.00091, +0.00036]. Adding the map block next changes it by -0.02659 m [-0.02942, -0.02363]. This is a conditional ablation. The frozen generator already uses vehicles and maps.
- Full minus the independent single-query output (0.5435 m) is -0.00259 m [-0.00713, +0.00164]. Only seven drives improve. This comparison uses extra labels for the scorer. Keep the single-query baseline.

## Design and limits

Use the previous Pittsburgh development data (48,023 windows) for scorer training and cross-validation. Sort parent IDs by SHA-256 of the UTF-8 string `rank-v1:` followed by the parent ID, then assign round-robin to five folds. No parent appears on both sides of a fold. Only the four training folds provide normalization and ranking targets. Each window is scored once per seed by a model trained on other drives. The generator remains frozen. This development set influenced previous design decisions. No new independent test was run. The intervals do not include retraining uncertainty.

Motion features include softmax score, candidate distances, speed and acceleration, and nominal 0.5 s finite differences for comfort proxies. The medoid minimizes probability-weighted mean distance to all four forecasts. The interaction block includes lead offset, relative speed, recent fitted forward speed, a movement flag above 0.5 m/s and minimum center distance to valid Top-5 tracks under constant-velocity extrapolation, capped at 40 m. This proximity proxy omits vehicle footprints and reactions. The map block includes current geometry, sampled polygon coverage, endpoint lane match, center offset, heading mismatch, distance to matched polygon boundary and intersection membership. An unmatched endpoint has a zero match flag. Center samples do not measure full-path collision or legality.

A shared 48/24-unit SiLU network predicts centered candidate costs. Minimize squared error to per-window centered ADE using AdamW at 0.002, eight epochs and batch 512. Select the lowest cost. Disabled feature blocks are zeroed. The score is not a calibrated probability. The exploratory guard keeps the original prediction if initial speed is below 0.5 m/s, that prediction stays within 0.5 m and the retained lead lacks evidence of forward motion above 0.5 m/s. It was designed after inspecting results. Missing observations can suppress real starts. Freeze a decision rule and evaluate on untouched drives before adoption.

## Reproduce

Complete the [multimodal experiment](multimodal.md) first. Keep its cached predictions, current poses and map features in artifacts/joint. Use the same Python environment and Pittsburgh GeoPackage.

~~~bash
python -m experiments.prepare_ranking /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
python -m experiments.rank_candidates
python -m experiments.replay_ranking
python -m unittest discover -s tests -p test_ranking.py
~~~

Copy the four rank CSVs from artifacts/joint to results, then run python -m experiments.plot_ranking. The replay reloads the 15 full scorers and verifies their selections. Keep individual forecasts and checkpoints local.

[Scores](../results/rank_scores.csv) / [Paired comparisons](../results/rank_paired.csv) / [Guard and single-query replay](../results/rank_replay.csv) / [Replay comparisons](../results/rank_replay_paired.csv)
