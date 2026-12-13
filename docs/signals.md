# Signal-aware low-speed trajectory scoring

Keep the [distilled student](distill.md) as the reference. Current logs support a conservative signal association, but the low-speed training subset provides only 22 green examples and 11 recent changes. A small learned correction had limited impact on development replay.

![Initial association and subsequent observations](../figures/signals.png)

## Data audit

Use only the existing Pittsburgh training and development replay caches. For each anchor token locate its scene and exact cached timestamps in the corresponding SQLite database. Join traffic_light_status through lidar_pc_token and lane_connector_id. Use four history frames and twelve half-second decision frames per episode. Only red and green occurred in these matched records. Absence carries no color.

In Pittsburgh map 9.17.1937 the approach is the exit_lane_fid of an outgoing connector. Check the directed baseline geometry and the lane_fids membership of the signal stop polygon. The map has 135 signal-linked connectors from 72 approach lanes. At each decision match the simulated rear position and yaw to a unique regular lane outside an intersection. Require a common stop polygon across outgoing connectors. Project the mean of its exterior vertices onto the lane centerline. Keep a forward arc gap of 0 to 40 m. This is a distance proxy to the mapped stop region, not the exact front-bumper gap to paint.

Use a color only when every outgoing connector has the same known color at that tick. Missing, ambiguous or conflicting observations leave the student unchanged. The recent-change flag searches the same connectors over five observed frames, ending at the current tick. Missing or conflicting samples interrupt history. No logged future route or color enters this decision.

| Initial frame | Train | Development |
|---|---:|---:|
| Replay episodes | 2,115 | 1,652 |
| Any status in frame | 955 | 779 |
| Valid mapped approach | 528 | 412 |
| Missing on at least one exit | 95 | 89 |
| Conflicting complete observations | 13 | 8 |
| Agreed red / green | 406 / 14 | 309 / 6 |
| Agreed color below 0.5 m/s | 339 | 260 |

Any-status and mapped-approach counts are separate conditions. Of the 94 development starts, 30 initially had agreed red and one green. Rechecking those 30 initial approaches at 0.5 s intervals through 5.5 s found six with a later green, five red at every sampled time and 19 with gaps or conflicts and no observed green. Among 216 initially red holds, two later showed green. This retrospective check freezes the approach solely for analysis. Moving 2 m does not imply crossing a stop line. No signal violation or compliance metric was inferred.

## Matched experiment

Freeze each student and train two residual scorers on the same 2,353 eligible low-speed anchors out of 14,805 overlapping examples from 24 training drives. Of these, 2,331 are red, 22 green and 11 show a recent change. These are anchor counts, not independent transitions. The distance arm uses an intercept and normalized proximity. It uses signal availability for the same eligibility mask, without color as a scoring input. The light arm adds signed color, its product with proximity, and separate recent changes to green or red. Each context term multiplies the candidate peak displacement capped at 4 m and divided by two. Bound the additive logit correction to [-3, 3]. Optimize logged three-second ADE plus 0.001 times squared weight norm for 100 full-batch Adam steps at 0.03, starting at zero.

During closed-loop replay update lane association and observation history every half-second. Ineligible steps retain the student's original probabilities. Verify that episodes with no active steps reproduce their saved baseline trace to 0.00001 absolute tolerance. All methods use the same 17 development drives, six-second horizon and three fixed seeds. No test drives were used.

| Metric | Student | Distance | Light |
|---|---:|---:|---:|
| Mean error (m) | 1.7443 | 1.7451 | 1.7447 |
| Final error (m) | 4.9633 | 4.9659 | 4.9636 |
| Start reaching 2 m (94) | 53.90% | 54.26% | 54.96% |
| Hold reaching 2 m (332) | 11.65% | 11.65% | 11.55% |
| Box overlap | 4.42% | 4.42% | 4.40% |
| Map departure | 7.83% | 7.83% | 7.83% |

Compared with the student, the light arm gained three net start crossings across 282 episode-seed pairs and removed one net hold crossing across 996 pairs. The 95% paired intervals are [0.00, 2.04] and [-0.29, 0.00] percentage points respectively. Mean error changed by +0.00033 m [-0.00029, 0.00100]. These intervals resample whole drives 5,000 times and omit retraining uncertainty. Relative to distance only, the light arm reduced mean error by less than half a millimeter. The evidence does not justify adopting the correction.

Next, screen the 88 other Pittsburgh training drives from the existing split for observed red-to-green events, deduplicate by approach and time, and count continuous histories before fitting. Keep development and test drives out of training. Reserve fresh drives for final confirmation.

## Reproduction

Complete [distillation](distill.md#reproduce). Retain the train and development replay caches, distillation tensors and metrics, and student weights. Set ZIP to the Pittsburgh log archive and MAP to the matching GeoPackage in Bash.

~~~bash
python -m experiments.prepare_signals "$ZIP" train
python -m experiments.prepare_signals "$ZIP" dev
python -m experiments.audit_signals "$MAP"
for seed in 17 37 73
do
    python -m experiments.run_signals "$MAP" "$seed"
done
python -m experiments.evaluate_signals
python -c "from pathlib import Path; import shutil; [shutil.copy(Path('artifacts/joint')/('signal_'+k+'.csv'), 'results') for k in ('coverage','followup','training','scores','slices','paired')]"
python -m experiments.plot_signals
python -m unittest discover -s tests
~~~

[Coverage](../results/signal_coverage.csv) / [Follow-up](../results/signal_followup.csv) / [Training](../results/signal_training.csv) / [Scores](../results/signal_scores.csv) / [Subsets](../results/signal_slices.csv) / [Paired differences](../results/signal_paired.csv)
