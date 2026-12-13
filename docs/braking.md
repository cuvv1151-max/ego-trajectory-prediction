# Moving-lead features and braking errors

**Decision.** Keep the distilled student. Both corrections lowered mean error on Pittsburgh development slowing episodes, but the change did not transfer to Boston. Neither correction improved overall error in either city. The incremental benefit of adding timing features to motion features is uncertain.

![Initial lead coverage and paired slowing errors](../figures/braking.png)

## Experiment

Freeze the generator and student. Fit two zero-initialized linear corrections separately per seed using the seven logged anchors per training episode from [distillation](distill.md). Of 14,805 Pittsburgh anchors from 24 drives, 1,939 had forward ego speed at least 1 m/s and a map-filtered forward candidate with positive gap and observed relative speed. The gate uses only current and past information. The other anchors retain student logits at that decision.

Motion uses a constant, ego forward speed and acceleration estimate, longitudinal gap and closing speed. Timing adds capped inverse time to collision (positive closing speed divided by gap), capped inverse headway (ego forward speed divided by gap), a lead speed drop proxy and its product with inverse headway. The proxy uses the positive difference between historical fitted lead speed and current lead speed. It is zero when the fitted slope is unavailable. Reference-point distances and a longitudinal projection make these time features approximate. No vehicle length or lateral collision geometry enters them.

Multiply each context by the candidate's shortfall from the mean forward endpoint of four trajectories, scaled and clipped. Clip the resulting score change to [-2, 2] before softmax blending. Optimize three-second logged ADE for 100 full-batch Adam steps at 0.03 with a 0.001 squared coefficient penalty. See [implementation](../src/models/braking.py) for scaling. Both versions start directly from the student without the previous low-speed calibration.

## Six-second replay

Use seeds 17, 37 and 73 and the existing Pittsburgh development and [Boston](boston.md) episodes. We used no Boston labels for fitting. Boston was inspected in the prior experiment and is a repeated external evaluation. At each of 12 replans the correction can turn on or off. Slowing means the recorded speed in the final observed interval exceeds the nominal 2.5 to 3 s future interval speed by more than 1 m/s. This label is used only in evaluation.

| Mean position error (m) | Student | Motion | Timing |
|---|---:|---:|---:|
| Pittsburgh, all 1,652 | 1.7443 | 1.7478 | 1.7477 |
| Pittsburgh, slowing 342 | 2.2752 | 2.2666 | 2.2664 |
| Boston, all 2,101 | 1.6808 | 1.6841 | 1.6837 |
| Boston, slowing 369 | 2.6312 | 2.6324 | 2.6329 |

Timing minus motion on slowing episodes was -0.15 mm in Pittsburgh (95% interval -1.95 to +1.61 mm) and +0.51 mm in Boston (-1.05 to +2.16 mm). Intervals resample whole drives 5,000 times after averaging the paired differences over fixed seeds. The timing model raised observed box overlap from 4.42% to 4.54% in Pittsburgh and 6.73% to 6.84% in Boston. Both overlap difference intervals include zero. Start and hold crossing rates were unchanged. Logged traffic does not react to ego motion.

## What limited coverage

| Slowing episodes at the first decision | Pittsburgh | Boston |
|---|---:|---:|
| Eligible for correction | 115 | 119 |
| No candidate in the forward strip | 224 | 246 |
| Removed by map filtering | 3 | 4 |

The initial strip requires a vehicle centre ahead within 40 m and less than 2 m lateral offset. Absence from that strip cannot establish that no relevant vehicle exists. On Boston slowing episodes the baseline mean error was 3.1541 m with no initial candidate and 1.5603 m when eligible. This comparison is observational. Speed, road geometry and traffic controls may differ.

## Lane audit

Of 35 unmatched initial Boston poses, 29 lay inside lane or connector polygons but every covering tangent differed from ego yaw by at least 60 degrees. The median smallest disagreement was 171.0 degrees. The other six lacked lane or connector polygon coverage and all six lay in intersections. Pittsburgh development had ten heading rejections and one uncovered pose. The lane filter and angle threshold remain unchanged.

A diagnostic search within 3 m found a direction-compatible centreline for 11 of the 35 Boston cases and 9 of 11 Pittsburgh cases. A nearby line alone cannot confirm lane membership. Next, inspect the no-candidate training group by speed, signal approach and curvature, then compare the existing strip with a history-consistent lane corridor. Keep the 200 reserved Boston drives separate from rule design.

## Reproduce

Complete [Boston replay](boston.md) and retain the training tensors, frozen weights, Pittsburgh development traces, Boston traces and original score CSVs. Set PIT and BOS to the respective map GeoPackages. Run from the repository root in Bash.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.braking "$PIT" "$seed" dev
    python -m experiments.braking "$BOS" "$seed" boston
done
python -m experiments.report_braking "$PIT" "$BOS"
for table in audit training scores paired
do
    cp "artifacts/joint/brake_$table.csv" results/
done
python -m experiments.plot_braking
python -m unittest discover -s tests
~~~

[Training](../results/brake_training.csv) / [Scores](../results/brake_scores.csv) / [Paired changes](../results/brake_paired.csv) / [Coverage](../results/brake_audit.csv)
