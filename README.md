# Ego trajectory prediction

Predict six future ego positions (3 s) from five observed poses (2 s) and a nearby vehicle track. A small NumPy network learns a correction to constant-velocity extrapolation. The original model trains on nuScenes only. The later adaptation study also trains on Pittsburgh logs.

**Key result.** On 9,258 held-out nuPlan Mini windows, the frozen model reduced average displacement error by **26.8%** relative to constant velocity. A low-speed gate improved the overall average but increased error during starts. The ungated model remains the default.

![Mean displacement error for the two datasets](figures/model_comparison.png)

## Results

| Evaluation split | Windows | Model | ADE (m) ↓ | FDE (m) ↓ |
|---|---:|---|---:|---:|
| nuScenes validation | 5,088 | Constant velocity | 1.218 | 2.656 |
| nuScenes validation | 5,088 | Residual MLP | **0.808** | **1.850** |
| nuPlan Mini external | 9,258 | Constant velocity | 0.753 | 1.660 |
| nuPlan Mini external | 9,258 | Frozen residual MLP | **0.552** | **1.283** |

ADE averages Euclidean distance across all six horizons. FDE measures the final horizon. Model entries average metrics across seeds 17, 37 and 73. Compare models within each split because vehicle categories and driving conditions differ.

[Experiment report](docs/experiment_report.md) · [Per-seed metrics](results/metrics.csv) · [Direction ablation](results/direction.csv) · [Low-speed results](results/test_scores.csv)

## Method

![Synthetic example of the observed and forecast positions](figures/trajectory_prediction.png)

1. Express positions in the current ego frame with forward x and left y. Reject adjacent intervals outside 0.35–0.65 seconds.
2. Pick the closest forward vehicle inside a 40 m by 4 m corridor. This geometric proxy can select oncoming traffic.
3. Feed 21 features into a 48-unit tanh network. Add its 12 outputs to the six constant-velocity positions. Fit all scaling parameters on training rows only.

This is an offline forecasting study using annotated tracks. It does not evaluate perception noise, driving safety or closed-loop planning.

## Reproduce

Run from the repository root with Python 3.13 in a virtual environment. The tests and plots run without either dataset. The requirements include PyTorch. On a CPU-only Linux machine, install the CPU build first with the command noted in requirements.txt.

~~~bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m experiments.figures
~~~

Obtain [nuScenes v1.0-trainval metadata](https://www.nuscenes.org/nuscenes) and [nuPlan v1.1 Mini logs](https://www.nuscenes.org/nuplan) under their respective terms. Replace the example paths below. The first directory contains sample.json and the second contains 64 SQLite databases. Raw images, point clouds and maps are unnecessary.

~~~bash
python -m experiments.train /path/to/v1.0-trainval
python -m src.datasets.nuplan /path/to/data/cache/mini
python -m experiments.evaluate
python -m experiments.direction_filter /path/to/v1.0-trainval
python -m experiments.lock
python -m experiments.low_speed_gate dev
python -m experiments.low_speed_gate test
python -m experiments.extract_lead /path/to/data/cache/mini artifacts
python -m experiments.lead_start_analysis
~~~

The scripts write local checkpoints, arrays, splits and detailed CSVs to **artifacts/**. Reference tables in **results/** remain unchanged. The default configuration targets the exact releases above. Evaluation checks the original source metrics with an absolute tolerance of 1e-8 m. Changing seeds or data requires separate reference tables. Use a fresh output directory for modified protocols.

## Failure analysis

![Start error rises when the low-speed gate suppresses residuals](figures/failure_cases.png)

- **Direction filtering.** Removing apparent oncoming vehicles changed 59 validation windows. Only 29 improved after refitting.
- **Low-speed gating.** The selected gate cut hold ADE by 0.052 m but increased start FDE by 0.106 m. This exceeded the 0.10 m development tolerance.
- **Lead motion.** Among 86 consecutive start segments, 21 showed a candidate moving off before the ego vehicle. The median observed lead was 1.5 s. The [exploratory replay](results/replay.csv) reuses these cases and needs fresh logs for confirmation.

## Follow-up experiment

[Learning when to retain the motion residual](docs/learned_gate.md) compares ego-only and interaction gates on previously analyzed nuPlan Mini drives. The base model stays frozen.

## Top-K PyTorch experiments

[Protocol, validation metrics and masked controls](docs/topk.md). The cross-attention and pooling models are experimental. Most experiments from here on use PyTorch.

## Temporal Transformer

[Frozen Pittsburgh evaluation and reproduction steps](docs/temporal.md). Across 40 held-out drives the temporal model reduced ADE by 8.25% versus Motion. Its matched control performed better during starts.

## Supervised domain adaptation

[Matched training schedules on 32 new Pittsburgh test drives](docs/joint.md). Sequential fine-tuning reduced Pittsburgh ADE by 20.19% but increased nuScenes ADE by 31.44%. Mixed batches reduced Pittsburgh ADE by 16.77% with a 2.13% increase on nuScenes.

![Cross-domain changes in trajectory error](figures/joint_transfer.png)

## HD map fusion

[Map matching, matched controls and candidate audit](docs/hdmap.md). On 17 Pittsburgh development drives, lane geometry and topology filtering reduced start ADE by 3.50 cm while increasing hold ADE by 1.48 cm. These exploratory results use a previously examined development set.

![HD map ablation](figures/hdmap.png)

## Multimodal forecasts

[Four-query decoder and matched single-query experiment](docs/multimodal.md). Pittsburgh development minADE@4 reached 0.3016 m. The highest-ranked trajectory scored 0.5904 m ADE versus 0.5435 m for the matched single query. Start cases expose a ranking problem.

![A start missed by the top prediction](figures/multimodal.png)

## Trajectory ranking

[Drive-level cross-validation on Pittsburgh development data](docs/ranking.md). Reranking four frozen candidates reduced ADE from 0.5904 to 0.5409 m. False starts during holds increased. The difference from the single-query decoder remained inconclusive.

![Selecting one trajectory](figures/ranking.png)

## Closed-loop ego replay

[Six-second simulation on 1,652 development scenes](docs/closed_loop.md). Replanning with reranked trajectories reduced outside-map episodes from 14.99% to 8.07% versus the highest score. Traffic follows recorded tracks and does not react to the simulated ego.

![Pittsburgh closed-loop results](figures/closed_loop.png)

## PPO trajectory selection

[Training-only PPO pilot and development replay](docs/ppo.md). PPO reduced map departures from 14.99% to 9.62% versus the original highest score. The supervised reranker achieved 8.07% and more progress. PPO had the lowest longitudinal jerk among the learned selectors.

![PPO and baselines](figures/ppo.png)

### PPO progress reward ablation

[Quadrupling the progress weight](docs/ppo_v2.md) gained 0.49 m in six seconds. Moving episodes accounted for 96.8% of the gain. The share reaching 2 m rose in both recorded starts and holds, and map departures increased by 1.05 percentage points. The supervised reranker remains the reference.

![PPO progress and low-speed trade-offs](figures/ppo_v2.png)

### PPO low-speed lead interactions

[Seven additional actor weights](docs/ppo_v3.md) reduced six-second mean error from 1.948 to 1.926 m on 32 held-out Pittsburgh drives. The share reaching 2 m during recorded starts fell from 44.64% to 43.61%. Only 27 of 227 starts had a retained lead moving forward above 0.5 m/s at the initial decision.

![PPO V3 effects on held-out drives](figures/ppo_v3.png)

### Candidate ranking at low speed

[Offline oracle analysis](docs/oracle.md) found a crossing option in every initial start and hold candidate set. Across 161 missed start runs, PPO V3 never selected a crossing plan in 160. A future-informed selector reduced start tracking error but increased map departures. These results use development replay only.

![Candidate ranking and oracle replay](figures/oracle.png)

### Behavior cloning and PPO fine-tuning

[Training on minimum-ADE candidate labels](docs/bc.md) yielded 1.804 m mean error for BC across 1,652 development episodes. PPO fine-tuning reduced hold crossings from 10.74% to 6.02% while reducing start crossings from 50.71% to 42.20%.

![Cloning and PPO replay results](figures/bc.png)

### Retaining behavior cloning during PPO

[BC regularization sweep](docs/regularized.md). At weight 0.5, start crossings rose from 42.20% to 50.35% relative to unregularized fine-tuning. Hold crossings rose from 6.02% to 9.24%, below the 10.74% observed with BC alone. This comparison uses development replay.

![BC weight sweep](figures/regularized.png)

## Online trajectory consensus

[Three frozen policies replan from a shared state](docs/consensus.md). Choosing the medoid reduced mean error from 1.794 to 1.707 m and hold crossings from 9.24% to 5.12% relative to the average single-policy result on 17 development drives. Serial CPU planning took about three times as long.

![Consensus replay](figures/consensus.png)

## Single-model trajectory distillation

[Distilling the medoid ensemble](docs/distill.md) reduced CPU batch latency from 274 to 92 ms. The student averaged 1.744 m position error on development replay. Hold crossings rose from 5.12% for the teacher to 11.65% for the student, above the 6% goal.

![Distillation results](figures/distill.png)

## Low-speed DAgger

[Two rounds of student-state labeling](docs/dagger.md) produced 11.24% hold crossings versus 11.45% for equal-budget training on logged states. Start crossings fell from 53.90% to 52.13%. The original distilled student remains the single-policy baseline.

![Low-speed DAgger study](figures/dagger.png)

## Auxiliary motion classification

[Four-class motion prediction](docs/intent.md) reached 95.32% accuracy but missed every creep case. Inverse-count weighting raised creep recall to 12.82%. Using class scores to reweight trajectories did not reduce false movement in development replay.

![Per-class results](figures/intent.png)

## Traffic lights and stop regions

[Signal association and replay](docs/signals.md) linked an agreed initial color to 315 of 1,652 development episodes. Only 22 eligible training anchors showed green. Adding signal features changed start crossings from 53.90% to 54.96% and hold crossings from 11.65% to 11.55%. The distilled student remains the reference.

![Signal coverage](figures/signals.png)

## Low-speed event mining

[Mining 88 additional Pittsburgh training drives](docs/mining.md) yielded 7,610 low-speed examples. Weighting difficult holds raised start crossings from 53.90% to 59.22% but also raised false departures from 11.65% to 13.15% in six-second development replay. We kept the distilled student.

![Low-speed replay comparison](figures/mining.png)

## Six-second false departure mining

[Replay mining and calibration](docs/departures.md) found 80 unique training holds with false departures. On development, a penalty of 0.75 raised start crossings from 53.90% to 56.38% at the same three-seed mean hold crossing rate of 11.65%. The penalty was selected on development and frozen for the historical holdout comparison below.

![False departure timing and calibration](figures/departures.png)

## Frozen historical holdout comparison

[Replaying 3,341 scenes from 32 Pittsburgh drives](docs/holdout.md) raised start crossing from 52.42% to 53.01% with the calibrated model. Hold crossing also rose from 8.35% to 8.45%, so we retained the student. Earlier supervised and PPO studies used these drives for evaluation.

![Paired holdout results](figures/holdout.png)

## Boston transfer with frozen checkpoints

[The Boston evaluation](docs/boston.md) used 2,101 replay episodes from 32 parent drives. Calibration raised start crossing from 63.99% to 64.72% and false departures from 8.26% to 8.55%. The student remains the reference. The upstream nuScenes training data includes Boston.

![Pittsburgh and Boston calibration effects](figures/boston.png)

## Moving-lead features and braking

[Braking experiments](docs/braking.md) compared motion features with inverse time to collision, inverse headway and lead speed trends. The small Pittsburgh slowing improvement did not transfer to Boston. In 246 of 369 Boston slowing episodes the initial forward strip contained no candidate. We kept the student and the original lane filter.

![Braking feature coverage and effects](figures/braking.png)

## Directed lane search

[The lane topology experiment](docs/corridor.md) filled 56 of 224 empty initial lead slots on Pittsburgh development slowing episodes and 16 of 246 in Boston. Both direct insertion and moving-only insertion increased overall replay error. The original selector remains active by default.

![Directed lane search results](figures/corridor.png)

## Lane-relative residual scoring

[Matched Cartesian and Frenet branches](docs/frenet.md) preserve the original lead inputs. On slowing episodes with an initial proposal, the Frenet branch lowered six-second error by 14.27 cm in Pittsburgh development and raised it by 9.70 cm in the smaller Boston subset. We kept the student.

![Initial proposal comparison](figures/frenet.png)

## Multi-city training

[Held-out Boston comparison](docs/multicity.md) covers 50 drives and 3,146 replay episodes. The development-selected Pittsburgh-only Frenet branch reduced six-second mean error by 1.53 mm relative to the distilled student. Joint training and fine-tuning did not outperform it. The slowing interval includes zero, so the student remains the project reference.

![Boston replay changes and drive bootstrap intervals](figures/multicity.png)

## Map-aware traffic pooling

[Single-token, uniform and attention comparison](docs/neighbors.md) on Boston development drives. A single map-prioritized vehicle reduced six-second slowing error by 3.52 cm relative to the frozen student. Attention showed no clear gain over that simpler branch. Independent confirmation remains open.

![Boston development replay](figures/neighbors.png)

## Frozen student diagnostics

[Candidate coverage, traffic masking and temperature experiments](docs/bottleneck.md) separate errors in scoring from missing candidate trajectories on Boston development drives. Run diagnose.cmd for the cached temperature sweep.

## Scoring and closed-loop behavior

[Temperature and ranking ablation](docs/score_calibration.md) reduced open-loop ADE but increased false departures on Boston development drives. The frozen student remains the reference.

![Scoring ablations](figures/score_calibration.png)

## Ego-conditioned cross-attention

[Four-head attention and matched uniform pooling](docs/cross_attention.md) produced similar development replay errors. The Single branch remains the candidate for independent confirmation.

![Cross-attention comparisons](figures/cross.png)

## Longitudinal behavior

[Six-class ablation](docs/longitudinal.md) compares historical ego, lead and nearby vehicle inputs. The classifiers missed all 49 three-second starts despite measurable ranking signal.

![Boston behavior confusion matrices](figures/longitudinal.png)

## Low-speed class imbalance

[Six matched intent experiments](docs/intent_balance.md) recovered some previously missed starts. Balanced sampling improved slowing error but increased classification false positives. The frozen student remains the reference.

![Low-speed tradeoffs](figures/intent_balance.png)

## Directed lane proposals

[Matched four- and eight-candidate experiments](docs/route_bank.md) reduced turn misses to 21.21% with Map-8 versus 30.68% for Arc-8. Closed-loop turn error fell relative to the student, but false departures increased.

![Selected Boston turn examples](figures/route_bank.png)

## Low-speed fallback and route ranking

[Map-8 with a 0.5 m/s hard gate](docs/route_gate.md) preserved the student crossing decisions on Boston development while reducing mean turn replay error by 22.30 cm. Independent confirmation remains open.

![Gated replay comparisons](figures/route_gate.png)

## Five-pose temporal prediction

[MLP, GRU and Transformer comparison](docs/history5.md) on Boston development with intent supervision and context ablations. Adding nearby vehicles to the lane-aware Transformer reduced six-second replay error across all three seeds (mean 2.1736 to 2.0417 m). Only 7.30% of starts reached 2 m in replay, so the student remains the main model.

![Temporal model comparison](figures/history5.png)

### Residual timing envelopes

[Residual timing ablation](docs/history54.md) compares four envelopes across three seeds. Linear scaling reduced mean replay error from 2.0417 to 1.9835 m but increased false departures from 0.19% to 2.24%. Adaptive scaling reached 18.41% start crossing with 3.36% false departures. The student remains the primary model.

### Start intent gate

The [start intent gate](docs/history55.md) switched between frozen fusion models. Start crossing rose from 7.30% to 10.79% versus quadratic scaling, while false departures rose from 0.19% to 0.47%.

### Prediction and control diagnostics

[Prediction and control diagnostics](docs/history56.md) found 2/252 crossings from near rest versus 32/63 from slow rolling across three seeds. Neither longer gate activation nor a longer velocity preview increased near-rest crossing counts.

### Start-specific trajectory generation

[Start-specific trajectory generation](docs/history57.md) raised near-rest crossing from 0.79% to 48.41% on three Boston development seeds. False departures rose from 0.47% to 3.92%. Probability weighting reduced them to 2.24% while retaining 45.24% near-rest crossing. The distilled student remains the main model.

### Start confidence and false departures

[Start confidence and false departures](docs/history58.md) compares five variants with the weighted baseline. Hard-negative training halved false departures from 2.24% to 1.12%, while start crossing fell from 52.06% to 48.25% on Boston development drives.

### Speed-aware expert routing

[Speed-aware expert routing](docs/history59.md) uses the hard-negative expert below 0.1 m/s and the weighted expert at or above it. Slow-roll crossing recovered from 61.90% to 79.37%, while false departures rose from 1.12% to 1.68%. A learned router and a smooth blend did not improve on this fixed switch. Full replay matched all crossing, gate, overlap and off-map decisions for both rules. The [seed 37 audit](docs/history59.md#verification) lists 16 drive counts affected by numerical differences.

## License

The code is released under the [MIT License](LICENSE). nuScenes and nuPlan data are not included. Files in results/ and figures/ are derived from them and may be subject to the dataset terms.
