# Distilling the medoid ensemble

The single student reached the mean-error and runtime goals. Movement during recorded holds remains above the 6% target. Keep the three-member teacher as the low-speed reference. All measurements use previously explored Pittsburgh development drives.

![Trajectory distillation results](../figures/distill.png)

## Method

Use the [three frozen policies](consensus.md) to produce one medoid trajectory at each of seven recorded anchors per training episode. The 2,115 episodes from 24 drives yield 14,805 overlapping examples. Each policy sees the same five observed frames in the current ego frame. The teacher uses no logged future positions. The separate logged target uses six interpolated half-second positions with at most 90 ms of endpoint padding.

Each student starts from one regularized checkpoint (weight 0.5, seed 17, 37 or 73). The generator stays frozen. The actor softmax weights four local trajectories and sums them pointwise. This avoids matching mode IDs across networks. Train for 10 epochs with Adam at 0.001, batch size 256 and gradient clipping at 0.5. Minimize 0.75 times mean Euclidean distance to the teacher plus 0.25 times distance to logged motion. Those weights were chosen for this run. The matched control starts from the same weights and uses only logged distance. Both operate on recorded training states. The teacher includes each student's initialization as one of its members.

The exploratory hybrid uses the same student weights. When the last observed interval speed is below 0.5 m/s it takes the top candidate. Otherwise it blends. We added this check after observing false movement on development replay.

## Six-second development results

| Model | Mean error (m) | Final error (m) | Starts reaching 2 m | Holds reaching 2 m | Off map |
|---|---:|---:|---:|---:|---:|
| Original single policy average | 1.794 | 5.127 | 50.35% | 9.24% | 7.18% |
| Medoid teacher | 1.707 | 4.814 | 51.06% | 5.12% | 6.72% |
| Logged-only blend | 1.821 | 5.213 | 72.70% | 26.91% | 7.85% |
| Distilled blend | 1.744 | 4.963 | 53.90% | 11.65% | 7.83% |
| Hybrid | 1.737 | 4.935 | 48.94% | 9.74% | 7.85% |

Replay covers 1,652 episodes across 17 drives, including 94 starts and 332 holds. For initial speeds below 0.5 m/s, recorded peak displacement of at least 2 m defines a start and at most 0.5 m defines a hold. Simulated crossings use peak displacement in any direction. See [replay limitations](closed_loop.md). No test logs were used. The teacher is a single fixed ensemble, repeated in the CSV for pairing only.

The student reduced mean error by 0.077 m versus the logged-only blend (paired 95% interval for the difference [-0.111, -0.043] m). Relative to the original single policy, its mean error fell 0.050 m but hold crossings increased 2.41 percentage points. Switching to the hybrid reduced hold crossings by 1.91 points while reducing start crossings by 4.96 points. Its map departure rate increased 0.67 points versus the original single policy. These intervals resample whole drives 5,000 times with fixed trained models.

| Seed | Student mean error (m) | Student hold crossing | Hybrid mean error (m) | Hybrid hold crossing |
|---|---:|---:|---:|---:|
| 17 | 1.787 | 17.47% | 1.772 | 14.16% |
| 37 | 1.710 | 4.22% | 1.705 | 3.31% |
| 73 | 1.736 | 13.25% | 1.735 | 11.75% |

Only seed 37 met the hold target. Selecting it based on these results would bias the comparison. A useful next experiment is to train on teacher actions from student-visited states and check sustained motion onset and false movement on fresh drives.

## Cost

The [same CPU protocol](consensus.md#cost-and-next-step) used three PyTorch threads, the first 32 training states, three warm-ups and 30 timed calls per method in rotating order. Median batch latency was 92.06 ms for the original seed 17, 274.25 ms for the teacher, 91.78 ms for student 17 and 92.09 ms for hybrid 17. The student requires only its own generator and scoring network at inference. Timing excludes observation construction and controller execution. It cannot establish single-vehicle latency.

## Reproduce

Complete [consensus replay](consensus.md#reproduce) first. Set MAP to the Pittsburgh GeoPackage in Bash. Keep the per-episode caches and checkpoints local.

~~~bash
python -m experiments.prepare_distill "$MAP"
for seed in 17 37 73
do
    python -m experiments.train_distill "$seed"
    python -m experiments.evaluate_distill "$MAP" "$seed"
    python -m experiments.evaluate_distill "$MAP" "$seed" --hybrid
done
python -m experiments.evaluate_distill summary
python -m experiments.benchmark_consensus "$MAP" --distill
python -c "from pathlib import Path; import shutil; [shutil.copy(Path('artifacts/joint')/f, 'results') for f in ('hybrid_scores.csv', 'hybrid_paired.csv', 'distill_training.csv', 'distill_timing.csv')]"
python -m experiments.plot_distill
python -m unittest discover -s tests
~~~

[Training](../results/distill_training.csv) / [Scores](../results/hybrid_scores.csv) / [Paired intervals](../results/hybrid_paired.csv) / [Timing](../results/distill_timing.csv)
