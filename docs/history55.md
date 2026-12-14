# Start intent gating on Boston development drives

Keep the student (1.7201 m replay mean and 65.40% start crossing) as the system reference. This experiment switches between the two frozen [round 5.4](history54.md) fusion networks. It does not modify the student.

## Results

Three seeds (17, 37, 73), 1,683 clips from 30 development drives. Rates count clips reaching 2 m during six-second nonreactive replay among 105 starts and 357 holds. Errors are in metres.

| Policy | 3 s ADE | Replay mean | Start | False departure | Off-map | Overlap |
|---|---:|---:|---:|---:|---:|---:|
| Quadratic | 0.5864 | 2.0417 | 7.30% | 0.19% | 4.48% | 9.74% |
| Linear | 0.5841 | 1.9835 | 13.65% | 2.24% | 5.45% | 9.84% |
| Dynamic ego | 0.5868 | 2.0410 | 10.16% | 0.65% | 4.46% | 9.80% |
| Dynamic ego + lead | 0.5865 | 2.0389 | 10.79% | 0.47% | 4.46% | 9.74% |
| Fixed ego + lead | 0.5865 | 2.0428 | 11.43% | 0.37% | 4.48% | 9.78% |
| Strict fixed ego | 0.5866 | 2.0429 | 8.89% | 0.28% | 4.48% | 9.78% |
| Strict fixed ego + lead | 0.5866 | 2.0436 | 9.52% | 0.28% | 4.48% | 9.76% |

Relative to quadratic, dynamic lead reduced overall error by 2.79 mm (95% paired interval 1.22 to 4.45 mm). Only seed 17 improved overall. Start crossing gained 3.49 percentage points and false departures rose 0.28 points. At the same observed 0.28% false departure rate the strict fixed lead gate gained 0.63 points against strict fixed ego (interval -1.20 to +2.33). Evidence for incremental lead benefit is inconclusive.

## Intent versus execution

- At the initial decision, forward-moving candidates (>0.5 m/s) appeared in 9/44 starts and 8/184 holds with valid paired candidates. Only 44/105 starts had such a measurable candidate. The nearest vehicle in a 40 m forward strip with absolute lateral offset below 2 m is a proxy. Lane membership is unverified.
- The ego gate identified 25/105 starts with 8/357 false positives. Adding lead features identified 30/105 with 6/357 false positives. Initial AUC changed from 0.6925 to 0.6983. These are classifier metrics, distinct from replay motion.
- Across 315 start clip-seed pairs the dynamic lead gate selected linear at least once in 203. Of these, 166 first triggered before 3 s and 37 first triggered later or at 3 s. Only 34 reached 2 m, all in the early group. These are repeated runs of 105 clips. Timing alone cannot explain the 132 early failures. Inspect the 1 s longitudinal target used by pursuit, command acceleration and branch switching before adding a persistence rule.
- Mean start replay error fell from 3.9487 to 3.9101 m. Start overlap stayed at 37.46%. Overlap and map departure are replay proxies, not real-world safety estimates.

## Design

Use 120 training drives disjoint from development. For initial speed below 0.5 m/s, label peak displacement over 6 s of at least 2 m as start and at most 0.5 m as hold. Exclude creep from binary training and report separately. Fit two shared logistic regressions on 437 starts and 1,562 holds. Standardize using train statistics, clip to five standard deviations and use L2 coefficient 5 excluding the intercept. No independent test data or future observations enter the gate inputs.

Ego features include two speeds, trailing time below 0.5 m/s capped by the five-pose history (about 2 s), fitted acceleration and recent acceleration. Lead inputs add presence, longitudinal gap, absolute lateral distance, validity flags, relative and absolute longitudinal speed, forward motion and fitted speed. Missing motion uses zeros with validity flags. Scores are uncalibrated.

Use strict greater-than thresholds at the training hold 98th percentile (99.5th for strict). Dynamic policies recompute every 0.5 s for 12 decisions on simulated histories. Select the linear model only below 0.5 m/s and above threshold, otherwise quadratic. Fixed policies choose once for the entire episode, allowing exact per-clip reuse of prior trajectories. The initial ADE is shared by fixed and dynamic gates at equal thresholds. All gate comparisons use the same underlying fusion inputs. The ego ablation removes lead features from the gate alone.

Average seeds per clip before 5,000 paired drive bootstrap draws. Intervals condition on seeds and omit model selection uncertainty. Trigger and crossing indicators are fractions of the entire subset. Switch is the average number of branch changes. Negative drives count lower values for the first policy.

[Feature audit](../results/history55_features.csv) | [Gate diagnostics](../results/history55_gate.csv) | [Scores](../results/history55_scores.csv) | [Paired differences](../results/history55_pairs.csv)

## Reproduction

Complete round 5.4 first. Use Bash with BOS pointing to the same Boston GeoPackage.

~~~bash
set -e
python -m experiments.history55 prepare
for seed in 17 37 73
do
    python -m experiments.history55 "$BOS" "$seed"
done
python -m experiments.history55_report
cp artifacts/joint/history55_{features,gate,scores,pairs}.csv results/
python -m unittest discover -s tests
~~~
