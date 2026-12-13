# Frozen low-speed comparison on the Pittsburgh historical holdout

**Keep the distilled student.** The calibrated model improved start crossing by 0.59 percentage points but increased false departures by 0.10 points. The locked rule required higher start crossing and no increase in hold crossing on the three-seed mean. No weights or thresholds were adjusted on these results.

![Paired effects on the historical holdout](../figures/holdout.png)

## Scope and checks

This is a custom partition of nuPlan Pittsburgh Train. The 32 drives were excluded from the current training and calibration sets. They were previously evaluated in [supervised transfer](joint.md) and [PPO](ppo_v3.md). The other 40 external drives were also used earlier. This audit found no untouched reserve in the existing Pittsburgh split. Route independence and cross-city generalization remain untested.

We reconstructed the assignment from the prior drive manifest and checked parent IDs, scene IDs and anchor tokens across the previous external sample and all three joint partitions. There was no intersection. The 112 train drives include 24 used in training replay and 88 used for [event mining](mining.md). Development used 17 drives. The historical holdout yielded 3,341 distinct scenes from 3,407 after history and timing checks, one six-second replay per retained scene.

Before scoring we locked the split digest, checkpoint hashes, seeds 17, 37 and 73, operating rule and [development penalty](departures.md) of 0.75. Each saved head matched the uncalibrated weights exactly after subtracting 0.75 from the first coefficient. The two policies use the same logged traffic and warm start. Each makes 12 decisions. Other agents do not react.

## Outcomes

| Six-second metric | Student | Calibrated | Change [95% interval] |
|---|---:|---:|---:|
| Start crossing, 227 episodes | 52.42% | 53.01% | +0.59 pp [0.00, 1.27] |
| Hold crossing, 663 episodes | 8.35% | 8.45% | +0.10 pp [-0.10, 0.36] |
| Vehicle box overlap | 5.36% | 5.35% | -0.01 pp [-0.06, 0.04] |
| Off map | 8.73% | 8.76% | +0.03 pp [0.00, 0.06] |
| Mean position error | 1.7570 m | 1.7549 m | -0.00207 m [-0.00361, -0.00055] |
| Final position error | 5.0623 m | 5.0557 m | -0.00659 m [-0.01275, 0.00005] |

For an initial speed below 0.5 m/s, recorded peak displacement of at least 2 m defines start and at most 0.5 m defines hold. A crossing means reaching 2 m from the initial location in any direction. Neither direction nor departure timing is scored. Overlap and off-map measure any vehicle box intersection and any ego reference point outside the mapped lane and junction polygons after initialization. Both are replay proxies. Intervals use 5,000 paired whole-drive draws after averaging fixed seeds. The rate intervals include zero, so the decision follows the preset rule and does not establish a population-level regression.

| Seed | Start crossings | Hold crossings | Added / removed overlaps | Added / removed off-map |
|---|---:|---:|---:|---:|
| 17 | 135 to 138 | 93 to 94 | 2 / 2 | 1 / 0 |
| 37 | 105 to 106 | 18 to 20 | 2 / 3 | 2 / 0 |
| 73 | 117 to 117 | 55 to 54 | 0 / 0 | 0 / 0 |

Across seed-episode pairs, all three new off-map events occurred during recorded holds. None changed the 2 m crossing label. Check boundary geometry and small motion on training examples before proposing a new rule. Keep any future untouched validation drives separate from this comparison.

## Reproduce

Complete [departure calibration](departures.md) and the [test replay preparation](ppo_v3.md). Keep all three checkpoints per method. Set LOGS to a directory of unmodified extracted Pittsburgh databases or the Pittsburgh archive and MAP to the matching GeoPackage. Run from the repository root in Bash.

~~~bash
set -e
python -m experiments.holdout freeze
python -m experiments.prepare_signals "$LOGS" test
for seed in 17 37 73
do
    python -m experiments.holdout "$MAP" "$seed"
done
python -m experiments.holdout summary
python -m experiments.report_holdout
python -m experiments.plot_holdout
python -m unittest discover -s tests
~~~

The local lock rejects changed weights. The report checks the crossing labels and position errors against the saved traces. Drive numbers use sorted parent IDs. Only aggregates are exported.

[Audit](../results/holdout_audit.csv) / [Scores](../results/holdout_scores.csv) / [Paired intervals](../results/holdout_paired.csv) / [Event changes](../results/holdout_changes.csv) / [Joint changes](../results/holdout_joint.csv) / [Drive results](../results/holdout_drives.csv)
