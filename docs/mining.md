# Mining low-speed events in Pittsburgh

**Decision.** Keep the distilled student. Both new scorers cross 2 m more often during recorded starts and during recorded holds in every seed. Extra weight on difficult holds reduces the latter regression but leaves a measurable trade-off.

![Six-second replay](../figures/mining.png)

## Training set

We scanned 247,659 eligible anchors from 698 database files in the 88 Pittsburgh train drives outside the previous 24-drive replay training set. These drives had already contributed to the generator. We matched lidar tokens to timestamps and traffic light records. We used the [signal association rules](signals.md) with up to four preceding contiguous observations in the same scene. Missing or conflicting colors are unknown.

At initial speed below 0.5 m/s, peak recorded displacement over the next 3 seconds defines a start (at least 2 m), hold (at most 0.5 m) or creep (between these bounds). Future positions are used for sampling, labels and loss only.

| Training slice | Selected | Drives |
|---|---:|---:|
| Start | 2,132 | 87 |
| Hold | 4,725 | 87 |
| Creep | 753 | 86 |
| Start with recent red to green | 18 | 15 |
| Start after candidate moved | 390 | 77 |
| Creep in junction or on mapped signal approach | 654 | 86 |
| Hold with red signal | 3,189 | 86 |

The first three rows partition 7,610 training examples. The other rows overlap. We retained a further 699 red-signal braking examples for diagnostics only. These start above 1 m/s and end below 0.5 m/s based on the last nominal half-second. The low-speed head is inactive at their anchors. Signal association alone cannot establish why the vehicle stopped.

The candidate must pass map filtering and match a complete five-frame track among the closest cached candidates within 1 cm at the anchor. It must move below 0.5 m/s in the first two intervals and above 0.5 m/s longitudinally in the latest interval. This is a proxy for departure before ego movement. It does not establish lane identity or driver intent.

Within each parent drive, keep anchors at least 6 seconds apart. Resolve conflicts by prioritizing signal starts, lead departures, red stops, junction creep, low-speed green, other starts, other creep and holds, then by time. The counts CSV also reports independent spacing per category. The resulting sample mix is biased toward rare events and does not estimate their prevalence.

## Scorer

Freeze the student and add a zero-initialized 13-parameter correction below 0.5 m/s. Multiply candidate peak displacement (capped at 4 m and divided by 2) by a linear function of ego motion, lead availability and relative motion, signal colors, proximity and color changes. Clip the correction to [-3, 3] before softmax. Fit for 100 full-batch Adam steps at 0.03 on 3-second trajectory ADE with a 0.001 squared-weight penalty.

The mined variant uses equal weights. Hard hold triples the weight of recorded holds where the original student's single 3-second plan reaches 2 m. Only 6, 13 and 5 examples qualify for seeds 17, 37 and 73. This criterion misses errors that emerge through repeated replanning. Both new variants use the same data and features. Comparisons with the earlier signal model change both.

## Development replay

Six seconds of nonreactive log replay, 12 replans, 1,652 episodes in 17 disjoint development drives. The start and hold labels use the full 6-second recorded trajectory. Crossing means reaching 2 m from the initial position at least once. It does not measure correct timing. Results average seeds 17, 37 and 73.

| Model | Start crossing (94) | Hold crossing (332) | Mean error (m) | Final error (m) |
|---|---:|---:|---:|---:|
| Student | 53.90% | 11.65% | 1.7443 | 4.9633 |
| Previous signal | 54.96% | 11.55% | 1.7447 | 4.9636 |
| Mined | 59.93% | 14.66% | 1.7598 | 5.0137 |
| Hard hold | 59.22% | 13.15% | 1.7523 | 4.9852 |

Paired 95% intervals use 5,000 drive bootstrap draws after averaging fixed seeds. Hard hold versus student changes start crossings by +5.32 percentage points [2.71, 8.13], hold crossings by +1.51 [0.80, 2.27] and mean error by +0.0079 m [-0.0021, 0.0180]. These intervals describe drive variation conditional on these seeds. The development set has been reused. No test drives were evaluated.

Next, mine false departures from 6-second training rollouts, compare against equal weighting at a matched hold crossing rate on development, freeze the recipe and evaluate once on untouched drives.

## Reproduce

Complete [joint training](joint.md), [distillation](distill.md) and [signals](signals.md). Keep the train, poses_train and map_train caches, student checkpoints, development replay inputs, signal observations and signal metrics. Set ZIP to the Pittsburgh training archive and MAP to its GeoPackage. Run from the repository root in Bash with SQLite deserialization support.

~~~bash
for shard in 0 1
do
    python -m experiments.mine_lights "$ZIP" "$shard"
done
python -m experiments.mine_events "$MAP"
for seed in 17 37 73
do
    python -m experiments.train_mined "$MAP" "$seed"
    python -m experiments.evaluate_mined "$MAP" "$seed"
done
python -m experiments.evaluate_mined summary
python -c "from pathlib import Path; import shutil; [shutil.copy(Path('artifacts/joint')/('mining_'+k+'.csv'),'results') for k in ('counts','training','scores','paired')]"
python -m experiments.plot_mining
python -m unittest discover -s tests
~~~

[Counts](../results/mining_counts.csv) / [Training](../results/mining_training.csv) / [Replay](../results/mining_scores.csv) / [Paired changes](../results/mining_paired.csv)

