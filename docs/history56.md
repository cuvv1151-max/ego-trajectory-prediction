# From predicted motion to executed starts

Keep the student as the primary model. Neither probe resolves departures from near rest in the [dynamic lead gate](history55.md). The main observed shortfall is already visible in the predicted forward motion. The results do not establish why the network predicts so little motion.

## Where the gate succeeds

The 105 development starts begin below 0.5 m/s and reach 2 m within 6 s in the log. The exploratory 0.1 m/s boundary was chosen after seeing initial speed differences. Counts pool seeds 17, 37 and 73 on the same clips.

| Initial speed | Clips | Base crossings | Logged 3 s forward mean | Initial forecast 3 s forward mean |
|---|---:|---:|---:|---:|
| Below 0.1 m/s | 84 | 2/252 (0.79%) | 2.363 m | 0.025 m |
| 0.1 to below 0.5 m/s | 21 | 32/63 (50.79%) | 4.975 m | 1.394 m |

Forward means are signed projections on the initial heading. The logged values use nominal 1 s and 3 s log samples. The 6 s label permits delayed starts. These conditional averages cannot measure the predictability of a start from history alone. Only 13/84 near-rest clips triggered at the initial decision. Of 252 near-rest runs, 108 triggered before 3 s and 106 of those missed. The two successes both occurred with seed 17.

## At the first gate activation before 3 s

166 of 315 start runs activated at least once at 0 through 2.5 s. All 34 crossings were in that set. Medians below use the decision instant for each run, which can differ from the initial forecast above.

| Quantity | Crossed (34) | Missed (132) |
|---|---:|---:|
| Simulated speed (m/s) | 0.418 | 0.011 |
| Forecast forward at 1 s (m) | 0.468 | 0.023 |
| Forecast forward at 3 s (m) | 1.396 | 0.098 |
| Effective speed goal (m/s) | 0.469 | 0.024 |
| Requested acceleration (m/s^2) | 0.074 | 0.010 |
| Executed acceleration (m/s^2) | 0.074 | 0.004 |

The controller targets the distance to point two divided by remaining time, with zero speed goal for a nonforward target. It steers toward point three. In 41/132 misses the first 1 s point was nonforward. In only 1/132 did requested acceleration exceed executed acceleration by more than 1e-6 at any of the first five control ticks after activation. This suggests little evidence of acceleration clipping as the primary constraint in that half-second. The gate switched off at the next decision in 41/132 misses and 15/34 successes. Exit can reflect rising speed. These comparisons are descriptive and confounded by starting speed.

## Controlled probes

| Policy | All replay mean (m) | Start mean (m) | Start crossing | False departure | Overlap | Off-map |
|---|---:|---:|---:|---:|---:|---:|
| Base | 2.0389 | 3.9101 | 10.79% | 0.47% | 9.74% | 4.46% |
| Persist | 2.0399 | 3.9117 | 11.43% | 0.84% | 9.72% | 4.46% |
| Preview | 2.0382 | 3.8889 | 10.79% | 0.47% | 9.74% | 4.46% |

- Persist holds the linear branch for three decisions including the trigger, resetting on renewed triggers and clearing at observed speed >=0.5 m/s. It added three start crossings and lost one, with four extra false departures across 357 holds times three seeds. The start rate difference was +0.63 percentage points (95% paired interval -0.57 to +1.87).
- Preview replaces the speed waypoint only while active with the local 1.5 s point divided by 1.5. Steering still uses the original third point. One start was gained and one lost. Start mean error changed by -2.13 cm (interval -4.80 to +0.52 cm).
- Each probe still produced only 2/252 near-rest crossings. Next compare a dedicated start trajectory with the frozen linear trajectory at identical gate decisions, monitoring false departures. Separate delayed starts from starts within 3 s using future data for evaluation only.

## Checks and reproduction

All nine nonreactive simulations use 1,683 Boston development clips from 30 drives. No training or independent test access. Each base replay verifies the complete activation mask and every per-clip metric against round 5.5. Reconstructed commands reproduce all 60 bicycle updates per clip. Effective speed goal is recovered from the controller equation. Peak in diagnostics uses simulation ticks. Crossing labels use the existing log-time alignment. Overlap and off-map are proxies. Average seeds per clip before 5,000 paired drive resamples. Intervals exclude seed uncertainty. New and lost crossings count clip-seed pairs.

After round 5.5, set BOS to the Boston map and run in Bash.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.history56 "$BOS" "$seed"
done
python -m experiments.history56_report
cp artifacts/joint/history56_{diagnostics,speed,scores,pairs}.csv results/
python -m unittest discover -s tests
~~~

[Trigger diagnostics](../results/history56_diagnostics.csv) | [Speed strata](../results/history56_speed.csv) | [Replay metrics](../results/history56_scores.csv) | [Paired effects](../results/history56_pairs.csv)
