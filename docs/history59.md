# Speed-aware expert routing

Keep the distilled student as the primary system. Carry the fixed 0.1 m/s switch forward as the low-speed candidate for independent validation. The switch recovered the slow-roll crossings that [hard-negative training](history58.md) lost, at a cost of six more false departures across 1,071 hold runs. Neither the learned router nor the smooth blend improved on it. The seed 37 audit found 16 drive sign counts sensitive to batch composition. All discrete events matched. See [Verification](#verification).

## Boston development replay

The protocol matches round 5.8: three seeds (17, 37, 73), 1,683 clips from 30 development drives, six-second nonreactive replay and a 2 m crossing criterion. The 105 starts comprise 84 near-rest starts below 0.1 m/s and 21 slow rolls from 0.1 to below 0.5 m/s. There are 357 holds. Errors are in metres. Revision is defined [below](#plan-revision).

| Policy | Replay mean | Start | Near rest | Slow roll | False departure | Overlap | Off-map | Revision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hard negatives (round 5.8) | 1.9881 | 48.25% | 44.84% | 61.90% | 1.12% | 8.89% | 4.48% | 0.1825 |
| Weighted (round 5.7) | 1.9900 | 52.06% | 45.24% | 79.37% | 2.24% | 8.81% | 4.48% | 0.1871 |
| Fixed switch | 1.9902 | 51.43% | 44.44% | 79.37% | 1.68% | 8.85% | 4.48% | 0.1812 |
| Smooth blend | 1.9908 | 50.79% | 44.44% | 76.19% | 1.68% | 8.85% | 4.48% | 0.1807 |
| Learned router | 1.9919 | 49.52% | 44.44% | 69.84% | 1.68% | 8.93% | 4.48% | 0.1846 |

All five policies share the start gate and the frozen experts. They differ only in the weight w that mixes the two forecasts, `lerp(hard, weighted, w)`, recomputed at every 0.5 s replan from the current observed speed. Hard negatives use w = 0 and weighted uses w = 1. The fixed switch uses w = 0 below 0.1 m/s and w = 1 at or above it. The smooth blend applies a smoothstep from 0.05 to 0.15 m/s, giving w = 0.5 at 0.1 m/s. The learned router is a 14-input network described under [Training](#training). When the gate is inactive, every policy keeps the original quadratic prediction.

**Fixed switch versus hard negatives.** Slow-roll crossing rose by 17.46 percentage points (95% interval +4.17 to +31.88). Twelve runs gained a crossing and one lost it, from 39 to 50 of 63. False departures rose by 0.56 points (0.00 to +1.30): six new among 1,071 hold runs, from 12 to 18, with none removed. Near-rest crossing fell by 0.40 points (−1.32 to 0.00), one run of 252. Hold mean error rose by 15.01 mm (+2.03 to +32.12). The overall change was +2.10 mm (−2.43 to +6.51).

**Fixed switch versus weighted.** Every slow roll had the same crossing outcome, because the switch chose the weighted expert at every active step of every slow roll (mean weight 1.00). The switch removed 6 of the weighted expert's 24 false departures (−0.56 points, −1.18 to −0.09). Near-rest crossing changed by −0.79 points (−3.42 to +1.57), with two runs gained and four lost. The switch therefore keeps the weighted expert's slow-roll behaviour and half of the false-departure reduction from hard negatives.

**Learned router.** Relative to the switch, slow-roll crossing fell by 9.52 points (−16.67 to −3.33), losing six runs and gaining none. Start crossing fell by 1.90 points (−3.45 to −0.56). The hold total was unchanged, with four runs gained and four lost. The router favoured the hard-negative expert: its mean weight on active steps was 0.38, against 0.75 for the switch, and 0.66 against 1.00 on slow rolls.

**Smooth blend.** Crossings on holds and near-rest starts matched the switch exactly. Two slow-roll crossings were lost (−3.17 points, −8.33 to 0.00), and slow-roll mean error rose by 4.49 cm (+0.06 to +10.30). The ramp is centred on 0.1 m/s, so slow rolls between 0.10 and 0.15 m/s receive part of the hard-negative forecast. Their mean first weight was 0.975, against 1.000 for the switch. A one-sided ramp below 0.1 m/s would be the matched comparison. It was not tested.

Intervals use 5,000 paired drive resamples after averaging seeds per clip. They omit seed and model-selection uncertainty. Gains and losses count clip–seed runs. Overlap and map departure are proxies.

## Plan revision

For each pair of consecutive replans 0.5 s apart, revision is the distance between the two predicted positions for the same time, 1.5 s after the earlier replan. The tracking controller steers toward that point. It is averaged over the 11 pairs and over every clip with at least one gate activation: 274, 169 and 223 clips for seeds 17, 37 and 73. Pairs before the first activation are identical across policies, which dilutes the differences.

The fixed switch scored 0.1812 m, the smooth blend 0.1807 m (−0.43 mm) and the learned router 0.1846 m (+3.41 mm). The smooth blend was lower than the switch in all three seeds, by 0.02, 0.41 and 0.86 mm. No interval was computed. A sub-millimetre change does not justify the extra parameters of the blend. Both mixtures revised less than either expert alone (0.1825 and 0.1871 m).

## Why the learned router fell short

None of the following explanations has been tested directly.

1. **Few low-speed training rows.** The router is fitted on the 2,095 low-speed training examples of round 5.8.
2. **Similar expert forecasts.** In closed loop the experts are not close on the cohorts that matter: they differ by 11 slow-roll crossings and 12 false departures. Their open-loop disagreement on the training rows was not measured.
3. **Open-loop objective.** The router minimises mean absolute displacement over all low-speed training rows. About three quarters of those rows are holds (1,562 of 2,095, per the round 5.8 report), where the hard-negative expert fits better. This is consistent with the router's low weights and its slow-roll losses.
4. **Training and use differ.** The router is fitted on initial observations, all below 0.5 m/s. In replay it is queried at every active replanning step.

## Training

Each seed reuses the four drive-disjoint folds of the 120 Boston training drives from round 5.8. For every pair of folds, an expert trained on the remaining two scores both held-out folds. For outer fold i, the hardest 10% of training holds are selected from scores produced without fold i or the scored fold. The weighted and hard-negative experts are then retrained on the three training folds and forecast fold i. The router sees only these out-of-fold forecasts: a 14–8–1 network with SiLU and a sigmoid output, trained with AdamW (learning rate 0.01, 200 full-batch steps) on L1 error against the logged longitudinal path.

Replay uses the frozen round 5.8 hard-negative expert and round 5.7 weighted expert, both trained on all 120 drives. No development data enter fitting. The independent test remains closed.

## Verification

All policies are identical before the first gate activation. The optimized replay therefore simulates only clips with an activation and copies the remaining clips from round 5.7. A full replay of all 1,683 clips checks this shortcut. Events and activation steps must match exactly. Per-clip trajectory errors must agree within 0.01 mm, and the six-second endpoint within 0.05 mm.

| Seed | Fixed switch | Smooth blend |
|---|---|---|
| 17 | Matched | Matched |
| 37 | Matched | Matched events, maximum endpoint difference 0.015064 mm |
| 73 | Matched | Matched |

The three full runs for both the fixed switch and smooth blend reproduced gate activations, 2 m crossing, overlap and off-map flags exactly. The original seed 37 smooth check exceeded the initial tolerance at the six-second final error for clip 1393. The endpoint limit was revised to half a 0.0001 m reporting step after inspecting that failure. The separate audit below uses the predeclared table rule.

**Verdict: update.** The [field audit](../results/history59_audit_smooth_37_fields.csv) shows differences in four clips (669, 797, 1393 and 1660). The maximum mean error difference was 0.002251 mm. The largest endpoint difference was 0.015064 mm. Stored distances are metres and weights are dimensionless. Repeating with the same 169 clips reproduced the saved arrays exactly. Changing to 1,683 clips changed the first plan by up to 0.000954 mm, with identical initial weights. This supports a batch-dependent numerical effect. It does not identify a specific kernel or prove that the ramp caused the discrepancy.

Rebuilding the three tables with only seed 37 smooth replaced by the full run changed 16 integer cells. Each negative_drives count rose by one. This statistic counts drives with a strictly negative sum of paired errors, so even a tiny change around zero can move a count. For example, the overall ADE count for smooth versus switch changed from 2 to 3. The [published correction table](../results/history59_audit_smooth_37_changes.csv) gives both values for every affected row. Use its full column for this comparison. The original three tables remain available as the optimized-run reference for reproducibility. No continuous cell moved by 5e-6 or more. The recommendation is unchanged.

This local audit used Python 3.13.5, NumPy 2.5.4, SciPy 1.18.1 and PyTorch 2.15.0+cpu with MKL and two Torch threads. The pinned requirements differ. This audit establishes same-environment repeatability only.

The audit and its decision rule were fixed before it was run:

| Verdict | Condition | Action |
|---|---|---|
| accept | No event or activation differs, and no published value moves by 5e-6 or more | Keep the tables and record the deviation here. The tolerance stays unchanged |
| update | No event differs, but some published values move | Publish the changed values with a note |
| events | Overlap, map departure, crossing or activation differs for a clip | Rerun the smooth blend for all seeds without reuse |
| nondet | Rerunning on the saved clip set does not reproduce the saved run | Fix thread or library settings before anything else |

The audit compares integer counts exactly and applies the stated numerical threshold only to floating-point values.

## Next

Freeze the fixed switch, with both experts and the existing gate, before touching new data. Six consecutive rounds have been selected on these 30 development drives, so do no further tuning here. Confirm on drives that were not used for selection: first the closed Boston test, then the Singapore round. Pre-specify the primary outcomes as hold false departure and slow-roll crossing against hard negatives, with the distilled student as the system reference.

[Replay scores](../results/history59_scores.csv) | [Paired contrasts](../results/history59_pairs.csv) | [Routing and revision](../results/history59_routing.csv)

## Reproduce

After round 5.8, with BOS set to the same map in Bash, run the following.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.history59_fit "$seed"
    python -m experiments.history59 "$BOS" "$seed"
done
python -m experiments.history59_report
cp artifacts/joint/history59_{scores,pairs,routing}.csv results/
python -m unittest discover -s tests
for seed in 17 37 73
do
    python -m experiments.history59 "$BOS" "$seed" --verify
done
~~~

Verification saves the full replay before comparison. To reproduce the seed 37 audit, run the following.

~~~bash
python -m experiments.history59 "$BOS" 37 --verify --only=smooth
python -m experiments.history59 "$BOS" 37 --only=smooth --tag=repeat
python -m experiments.history59_audit "$BOS" 37 smooth
cp artifacts/joint/history59_audit_smooth_37_{changes,fields}.csv results/
~~~

The audit lists every field that differs, describes each affected clip and reruns the first replanning step on both batch compositions. It then rebuilds the three tables with the full replay substituted and prints the verdict. The second command is optional: it checks that the saved run is reproducible on the same clips and writes only to tagged files.
