# Multi-city training of the Frenet interaction branch

## Held-out Boston results

Pittsburgh-only was the only schedule to improve both development measures. We froze that choice before extracting the 50 test drives. It is the selected experimental branch. We keep the distilled student as the project reference given the small absolute change and uncertainty on slowing episodes.

These are episode-averaged position errors in metres over six seconds of replay, averaged across three seeds. Development includes 1,683 episodes (324 slowing). Test includes 3,146 episodes (595 slowing). This is a custom drive holdout within nuPlan Train. Boston was already represented upstream, so these results do not establish transfer to a new city.

| Branch training | Dev all | Dev slowing | Test all | Test slowing |
|---|---:|---:|---:|---:|
| Frozen student | 1.72005 | 2.69631 | 1.69429 | 2.51591 |
| Pittsburgh only | 1.71857 | 2.69231 | 1.69275 | 2.51098 |
| Joint | 1.71922 | 2.69666 | 1.69368 | 2.51377 |
| Fine-tuning | 1.72007 | 2.69894 | 1.69465 | 2.51697 |

The selected branch changed test error by -1.53 mm overall (paired 95% drive bootstrap interval -2.81 to -0.27 mm) and -4.93 mm when slowing (-10.37 to +0.09 mm). The latter interval includes zero. Joint training was 0.92 mm worse overall than Pittsburgh alone and fine-tuning was 1.90 mm worse. The lower Boston training loss after fine-tuning did not translate into a lower replay error. Intervals are per comparison and conditional on the three seeds.

![Changes relative to the frozen student in centimetres](../figures/multicity.png)

The selected branch reduced final error from 4.85190 to 4.84631 m. Overlap stayed at 6.177% and off-map fell from 5.298% to 5.245%. All schedules reached 2 m at the same aggregate rates in start (62.03%, 194 episodes) and hold (10.73%, 649 episodes). These are log-replay proxies with nonreactive traffic.

Only 119 episodes had an initial proposal. Across seeds, 301 to 310 episodes had any proposal during replay. The 26 initially active slowing episodes across 22 drives showed an exploratory -8.02 cm change (-20.31 to +3.02 cm). Sparse activation limits the reach of this correction. Audit missed leads and false proposals on development drives before changing the gate. Reserve fresh drives for confirmation and keep this test closed to tuning.

[Split counts](../results/multicity_partition.csv) | [Development scores](../results/multicity_dev_scores.csv) | [Locked choice and test means](../results/multicity_choice.csv) | [Test scores](../results/multicity_test_scores.csv) | [Paired differences](../results/multicity_test_pairs.csv) | [Activation counts](../results/multicity_test_activity.csv)

## Training check

These values describe recorded training anchors, averaged across three seeds.

| Schedule | Pittsburgh ADE (m) | Boston ADE (m) |
|---|---:|---:|
| Pittsburgh | 0.56476 | 0.72864 |
| Joint | 0.56638 | 0.72415 |
| Fine-tuning | 0.56961 | 0.72267 |

[Per-seed training results](../results/multicity_training.csv)

## Protocol

Start with the [Frenet study](frenet.md). Exclude Mini, Pittsburgh and the earlier 32 Boston evaluation drives. Order the 200 remaining Boston parent drives by SHA-256 of the UTF-8 string `multicity-v1:` followed by parent ID. Assign 120 to training, 30 to development and 50 to a final test. The four training shards and two test shards are storage partitions. No drive crosses a split. The original Boston evaluation is excluded from all three.

The 7,416 Boston training episodes have seven overlapping anchors each. The corridor gate activated at 1,618 of 51,912 anchors across 493 episodes. Pittsburgh contributes 1,730 eligible anchors from 391 episodes. Each method freezes the original student and generator and fits ten Frenet coefficients. The baseline has all coefficients set to zero. Each seed uses 100 full-batch Adam updates at 0.03 and a 0.001 squared coefficient penalty.

- Pittsburgh uses the source loss throughout and must reproduce the previous head.
- Joint averages the two city losses with equal weights at every update.
- Fine-tuning uses Pittsburgh for 50 steps and Boston for 50 more with Adam moments retained.

Each city loss is the mean three-second ADE over eligible anchors. The update count is matched. Joint uses both cities every step and therefore sees more examples per update. The schedules change only the auxiliary branch. The original model has already seen nuScenes data including Boston.

Evaluate six seconds of nonreactive traffic with 12 decisions. Candidate corrections cannot affect the path before their first activation. Reuse student traces only for episodes with no activation throughout the baseline run. Check first activation tick on all other episodes. Slowing means recorded speed falls by more than 1 m/s between the initial and nominal 3 s intervals.

Only a method that reduces Boston development slowing error without increasing overall error can replace the student. Among eligible methods select the lowest mean slowing error over seeds 17, 37 and 73. Otherwise retain the student. Lock the split and all nine weight hashes before test extraction. Report all fixed comparisons without revising the choice. Quantify uncertainty with 5,000 paired resamples of complete drives after averaging over fixed seeds.

## Reproduction

Keep the frozen [Frenet](frenet.md) artifacts, the original [Boston](boston.md) split and Pittsburgh caches. In Bash set ZIP to the Boston Train archive, MINI to the extracted Mini folder and PIT and BOS to the corresponding GeoPackages.

~~~bash
set -e
python -m experiments.multicity_split lock "$ZIP" "$MINI"
for part in train0 train1 train2 train3 dev
do
    python -m experiments.multicity_split "$part" "$ZIP" "$MINI"
done
for part in train0 train1 train2 train3
do
    python -m experiments.multicity_train "$part" "$BOS"
done
python -m experiments.multicity_train fit "$PIT"
for seed in 17 37 73
do
    python -m experiments.multicity_eval "$BOS" dev "$seed"
done
python -m experiments.multicity_report dev
for part in test0 test1
do
    python -m experiments.multicity_split "$part" "$ZIP" "$MINI"
    for seed in 17 37 73
    do
        python -m experiments.multicity_eval "$BOS" "$part" "$seed"
    done
done
python -m experiments.multicity_report test
cp artifacts/joint/multicity_*.csv results/
python -m experiments.plot_multicity
python -m unittest discover -s tests
~~~
