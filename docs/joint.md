# Training on nuScenes and nuPlan Pittsburgh

## Results

Sequential fine-tuning won on Pittsburgh development ADE and kept its lead on the new test drives. Mixed batches retained substantially more of the original nuScenes performance. These are supervised adaptation results on a custom partition of nuPlan Train, separate from the previous frozen transfer evaluation.

![Change in ADE relative to source training](../figures/joint_transfer.png)

All errors are in metres. Deceleration, start and hold columns refer to Pittsburgh test ADE.

| Schedule | Dev ADE | Test ADE | Test FDE | Deceleration | Start | Hold | nuScenes val ADE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Source | 0.7766 | 0.7471 | 1.7652 | 0.8779 | 1.5923 | 0.2613 | 0.7709 |
| Mixed | 0.6436 | 0.6218 | 1.4818 | 0.6190 | 1.3890 | 0.2687 | 0.7873 |
| Sequential | 0.6213 | 0.5963 | 1.4177 | 0.5756 | 1.4284 | 0.2735 | 1.0133 |

- Both adapted models beat the source model on all 32 test drives after averaging across seeds. Sequential reduces test ADE by 20.19% (paired difference -0.1508 m, 95% interval [-0.1655, -0.1359]). Mixed reduces it by 16.77% (-0.1253 m, [-0.1384, -0.1123]).
- Sequential improves Pittsburgh deceleration ADE by 34.43% across 5,661 windows. Its mean longitudinal overshoot at the final step falls from 1.597 m to 0.734 m. Mixed gives the lowest start error across 3,383 windows. Both have slightly higher hold error across 22,303 windows.
- On nuScenes, sequential increases overall ADE by 31.44% and mixed by 2.13%. Mixed improves deceleration ADE from 0.8895 to 0.7593 m and start ADE from 1.4591 to 1.3251 m. For cross-domain use, retain mixed as a candidate alongside the original source model. Treat the source regression as a cost of adaptation. These measurements alone cannot isolate its mechanism.

## Experimental design

Use the full temporal Transformer from the [frozen transfer experiment](temporal.md). The source model trained on nuScenes only. The two adaptation runs also see Pittsburgh training labels. All three are scored on the same new drives. The earlier 40-drive Pittsburgh evaluation is excluded.

| Partition | Parent drives | Databases | Scenes | Windows |
|---|---:|---:|---:|---:|
| Pittsburgh train | 112 | 843 | 10,870 | 309,491 |
| Pittsburgh development | 17 | 127 | 1,688 | 48,023 |
| Pittsburgh test | 32 | 251 | 3,407 | 97,388 |

Order the 161 reserved parent drives by SHA-256 of the UTF-8 string `joint-v1:` followed by the parent ID. Take 112, 17 and 32 in order. The split is written before extraction. Parent drives, scene IDs and current-frame tokens are disjoint across the new partitions, Mini and the previous Pittsburgh evaluation. Overlapping windows within a drive stay together.

All runs use seeds 17, 37 and 73, Adam at 0.001, batch size 256 with partial batches, and 2,400 updates per seed. Input and residual scales are fixed to the nuScenes training statistics. No future labels are used to select inputs. Forecast horizons use the same timestamp convention as the base experiment.

- **Source** reuses the 30-epoch nuScenes checkpoint trained on 20,468 windows.
- **Mixed** uses equal numbers of source and target samples in each batch.
- **Sequential** trains on nuScenes for 1,200 steps then fine-tunes on Pittsburgh for 1,200 steps. Adam state and learning rate carry over at the switch.

Both adaptation schedules start from the same initialization for each seed. Each consumes 15 shuffled passes over nuScenes and 307,020 distinct target windows sampled without replacement. Within-domain order is identical. This compares ordering at a fixed budget. The sequential model starts target training after 15 source passes, earlier than the original 30-epoch checkpoint.

## Reproduce

Complete the base data preparation, temporal training and prior Pittsburgh split in [the temporal protocol](temporal.md). Run from the repository root with Python 3.11 or newer, SQLite deserialize support, NumPy, PyYAML and PyTorch. The reference runs used CPU. Outputs remain in artifacts/joint.

~~~bash
python -m experiments.prepare_joint /path/to/nuplan-v1.1_train_pittsburgh.zip artifacts/target.npz artifacts
python -m experiments.train_joint
python -m experiments.evaluate_joint
python -m unittest discover -s tests
~~~

Select the smallest three-seed mean development ADE and write the choice before scoring test drives. Report all three schedules. Each metric averages per-seed errors. Signed final x measures predicted minus recorded longitudinal displacement at the last horizon. Positive values mean overshoot. Start, hold and deceleration follow the previous temporal protocol.

Paired differences use window-weighted ADE and 5,000 whole-drive bootstrap resamples on Pittsburgh or whole scenes on nuScenes. Intervals condition on the three trained seeds. The original nuScenes validation set is reused for checking source performance.

[Per-seed metrics](../results/joint_scores.csv) and [paired comparisons](../results/joint_paired.csv).

To redraw the figure, copy the two generated CSVs to results and run `python -m experiments.plot_joint` with Matplotlib installed.
