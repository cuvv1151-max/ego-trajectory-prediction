# Separate lane-relative scoring for missing lead vehicles

**Keep the student as the reference.** The residual reduced Pittsburgh development error without the large regression from direct substitution. The effect did not carry over to the repeated Boston evaluation. A matched Cartesian head captured much of the Pittsburgh improvement.

## Six-second closed-loop replay

| Mean position error (m) | Student | Cartesian | Frenet |
|---|---:|---:|---:|
| Pittsburgh development, 1,652 | 1.7443 | 1.7395 | 1.7391 |
| Pittsburgh slowing, 342 | 2.2752 | 2.2525 | 2.2503 |
| Pittsburgh slowing with initial proposal, 56 | 2.6231 | 2.4958 | 2.4804 |
| Boston, 2,101 | 1.6808 | 1.6812 | 1.6811 |
| Boston slowing, 369 | 2.6312 | 2.6347 | 2.6338 |
| Boston slowing with initial proposal, 16 | 2.6488 | 2.7485 | 2.7458 |

On the initial-proposal slowing subgroup, Frenet minus student was -14.27 cm in Pittsburgh (95% interval -18.82 to -9.25 cm) and +9.70 cm in Boston (-5.40 to +26.87 cm). Frenet minus Cartesian was -1.54 cm in Pittsburgh (-3.12 to -0.15 cm) and -0.27 cm in Boston (-8.16 to +7.00 cm). These are exploratory slice comparisons. The overall Boston change was +0.31 mm (-1.80 to +2.33 mm).

The 2 m crossing rates for starts and holds remained unchanged in both cities. Student to Frenet box overlap moved from 4.42% to 4.38% in Pittsburgh and 6.73% to 6.70% in Boston. Off-map rates moved from 7.83% to 7.81% and 5.17% to 5.19% respectively. Traffic follows recorded trajectories. Neither proxy establishes real-world safety.

The report verifies checkpoint hashes, episode alignment, the initial fill mask, unchanged trajectories without activation, and errors recomputed from saved traces. Only the corrected tangent convention (vehicle yaw plus stored tangent-minus-yaw) enters the final runs.

## Protocol

Keep the distilled student's original inputs, generator and weights unchanged. Run [directed lane search](corridor.md) on a copy. The original selector still controls the student's lead fields. The auxiliary branch can act only when the forward strip is empty and a proposal is available. It applies a bounded correction to the four trajectory logits. Missing proposals yield exactly zero correction.

Both heads use ten features comprising a constant, longitudinal distance, signed and absolute lateral displacement, ego speed, closing speed, lead speed, lead speed drop, absolute ego-lane curvature and a successor flag. Cartesian projects positions and velocities onto the current ego axes. Frenet uses directed arc gap, the difference in signed lane offsets and velocities projected onto the respective local tangents. Both recent lead velocity estimates use the current candidate tangent. This is a local projection approximation. The trajectories and endpoint scoring stay in ego coordinates.

Start the ten coefficients at zero. Multiply their linear response by each candidate's forward endpoint shortfall relative to the four-candidate mean, scaled by 3 m. Clip the correction to [-1, 1]. Fit on the 1,730 eligible Pittsburgh training anchors from 391 episodes out of 14,805 overlapping anchors in 2,115 episodes. Use 100 full-batch Adam steps at 0.03, squared-weight penalty 0.001 and logged three-second ADE. Seeds 17, 37 and 73 identify the frozen student checkpoints.

Use the same 1,652 development and 2,101 Boston episodes as the corridor study. Boston is a repeated external evaluation. No new drives were opened. Slowing uses a recorded speed drop above 1 m/s by 3 s. The filled subgroup is defined at the initial decision only. Intervals resample complete drives 5,000 times after averaging fixed seeds.

## Three-second single plans

![Single-plan error differences](../figures/frenet.png)

On slowing episodes with a proposal, Pittsburgh ADE moved from 0.6952 m to 0.6752 m with Cartesian and 0.6751 m with Frenet. Boston ADE moved from 0.8705 m to 0.8594 m and 0.8656 m respectively. The Frenet minus Cartesian intervals include zero in both cities. Only 16 Boston episodes qualify.

## Reproduction

Complete the [corridor study](corridor.md) including the frozen student caches. Set PIT and BOS to the map GeoPackages and run from the repository root in Bash.

~~~bash
set -e
python -m experiments.train_frenet "$PIT"
python -m experiments.report_frenet "$PIT" "$BOS"
for seed in 17 37 73
do
    python -m experiments.replay_frenet "$PIT" dev "$seed"
    python -m experiments.replay_frenet "$BOS" boston "$seed"
done
python -m experiments.report_frenet_loop
for table in training open_scores open_pairs loop_activity loop_scores loop_pairs
do
    cp "artifacts/joint/frenet_$table.csv" results/
done
python -m experiments.plot_frenet
python -m unittest discover -s tests
~~~

[Training](../results/frenet_training.csv) / [Open scores](../results/frenet_open_scores.csv) / [Open intervals](../results/frenet_open_pairs.csv) / [Replay scores](../results/frenet_loop_scores.csv) / [Replay intervals](../results/frenet_loop_pairs.csv) / [Activations](../results/frenet_loop_activity.csv)
