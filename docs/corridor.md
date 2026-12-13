# Directed lane search for missing lead vehicles

**Keep the original selector and student.** Filling an empty strip increased six-second mean error in both cities. A moving-only screen reduced the damage but did not improve on the original policy. This is an inference-time change with frozen weights.

![Lateral offset and paired replay error](../figures/corridor.png)

## Selection protocol

After [the braking audit](braking.md), use the same 24 training drives for candidate inspection, 17 Pittsburgh development drives and 32 previously evaluated Boston drives. No new Boston drives were opened. All seeds (17, 37, 73) use the same frozen student as the previous comparison.

At each half-second decision, preserve an existing raw lead. If the original strip is empty and ego forward speed is at least 1 m/s, search for vehicles ahead within 40 m using three to five consecutive tracked positions. Require the current ego lane to match the preceding lane or its direct successor. This history check abstains on inconsistent matches. It does not repair missing map geometry.

Compute true remaining arc length on the ego centreline and traverse unique outgoing edges up to 40 m. Stop at forks without route information. Keep the closest positive directed gap among matched tracks with a heading within 45 degrees of the local lane tangent and forward velocity at least -1 m/s. Reconstruct the original Cartesian lead fields, relative speed and fitted slope. Leave the existing downstream map filter in place. The moving-only variant drops the chosen fill if its fitted forward speed is below 0.5 m/s, without selecting a second vehicle. Counts below refer to proposals before the downstream filter.

## Initial decision on recorded slowing episodes

| Split | Empty | Filled | Same lane | Successor | Low longitudinal speed | Red-stop proxy in empty group | Junction in empty group |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pittsburgh training | 272 | 68 | 65 | 3 | 64 | 22 | 19 |
| Pittsburgh development | 224 | 56 | 52 | 4 | 55 | 15 | 24 |
| Boston evaluation | 246 | 16 | 7 | 9 | 11 | 22 | 42 |

Slowing uses the prior 3 s speed-drop definition. Low longitudinal speed means an absolute fitted forward speed below 0.5 m/s. It cannot distinguish parked vehicles, waiting vehicles or lateral travel. The red-stop proxy requires an agreed initial red signal, forward speed above 1 m/s, final speed below 0.5 m/s and peak displacement within the signal gap plus 3 m. Junction membership is measured at the anchor. These descriptive tags can overlap and do not establish why ego slowed. Future speeds enter the audit only.

Only one training fill in the slowing group showed a candidate speed drop above 0.5 m/s between the two latest intervals. None did on development or Boston. Four Pittsburgh development fills and nine Boston fills in the slowing group were on successor lanes. Two and six respectively had initial absolute curvature at least 0.01 per metre. These proxies do not verify lane relevance.

For possible cut-ins, screen empty strips for a forward-facing vehicle 2 to 5 m laterally away, approaching the ego axis over two consecutive intervals with projected lateral distance below 1.5 m within two seconds. This produced five training, zero development and six Boston flags overall, including one, zero and zero recorded slowing cases. No selected vehicle satisfied the separate recent inward lane transition check. These sparse observations cannot validate merge detection. Neither flag controls selection.

## Paired replay

| Split and metric | Original | All fills | Moving only |
|---|---:|---:|---:|
| Pittsburgh mean error (m) | 1.7443 | 1.9603 | 1.7603 |
| Pittsburgh slowing error (m) | 2.2752 | 2.5136 | 2.2760 |
| Pittsburgh overlap | 4.42% | 5.49% | 4.48% |
| Pittsburgh off map | 7.83% | 8.37% | 7.81% |
| Boston mean error (m) | 1.6808 | 1.7615 | 1.7224 |
| Boston slowing error (m) | 2.6312 | 2.6932 | 2.6471 |
| Boston overlap | 6.73% | 7.23% | 6.77% |
| Boston off map | 5.17% | 5.47% | 5.30% |

Start and hold crossing rates stayed unchanged. Vehicle box overlap and map departure are proxies under fixed logged traffic. Relative to the original model, all fills increased mean error by 0.216 m in Pittsburgh (95% interval 0.166 to 0.265) and 0.081 m in Boston (0.054 to 0.110). The moving-only changes were +0.016 m (0.001 to 0.041) and +0.042 m (0.021 to 0.066). Intervals use 5,000 paired whole-drive bootstrap draws after averaging fixed seeds. The report verifies unchanged traces for episodes without any fill.

All fills were outside the original lateral range by construction. Across all initial training candidates, median absolute lateral offset shifted from 0.36 m to 3.35 m. This input change and the prevalence of near-stationary candidates could explain part of the regression. The experiment cannot separate these effects. A next controlled comparison should preserve the original input and train a separate zero-initialized residual using directed gap, lane-relative offset and motion history before testing on fresh drives.

## Reproduce

Complete [braking](braking.md), retaining the original replay caches, traces, brake metrics and signal observations. Set PIT and BOS to the two map GeoPackages. Run from the repository root in Bash.

~~~bash
set -e
python -m experiments.corridor "$PIT" train
for city in dev boston
do
    MAP="$PIT"
    if [ "$city" = boston ]; then MAP="$BOS"; fi
    python -m experiments.corridor "$MAP" "$city"
    for seed in 17 37 73
    do
        python -m experiments.corridor "$MAP" "$city" "$seed"
        python -m experiments.corridor "$MAP" "$city" "$seed" moving
    done
done
python -m experiments.report_corridor
for table in audit activity scores paired offsets
do
    cp "artifacts/joint/corridor_$table.csv" results/
done
python -m experiments.plot_corridor
python -m unittest discover -s tests
~~~

[Initial audit](../results/corridor_audit.csv) / [Activity](../results/corridor_activity.csv) / [Offsets](../results/corridor_offsets.csv) / [Scores](../results/corridor_scores.csv) / [Paired intervals](../results/corridor_paired.csv)
