# Diagnosing the frozen student

Use only the [Boston development caches](neighbors.md) and the previous student replay. The study covers 1,683 initial windows in 30 parent drives. Average per-window metrics across seeds 17, 37 and 73. Intervals use 5,000 paired drive bootstrap draws. No weights changed. No test windows were scored.

## Reproduce

From the repo root with dependencies installed and the existing local caches, run the following in CMD. EGO_PY optionally selects a Python executable. Replace the map path with your own.

~~~cmd
diagnose.cmd tests
diagnose.cmd full "C:\path\to\maps\us-ma-boston\9.12.1817\map.gpkg"
diagnose.cmd
diagnose.cmd --temps 1 1.25 1.5 2
~~~

On Linux or macOS, diagnose.sh takes the same arguments.

~~~bash
./diagnose.sh tests
./diagnose.sh full /path/to/maps/us-ma-boston/9.12.1817/map.gpkg
./diagnose.sh
./diagnose.sh --temps 1 1.25 1.5 2
~~~

Both scripts call python -m experiments.bottleneck MAP_PATH and python -m experiments.bottleneck_temperature. Each run replaces its corresponding CSVs under artifacts/joint. Archive a run before changing settings. The committed results below preserve the original six temperatures.

## Read the diagnostics

[Scores](../results/bottleneck_scores.csv) report distances in metres. Filter seed to mean. Each student generates four candidates with six predicted points over three seconds. Top is the maximum-probability candidate. Best is minimum ADE using future ground truth. Regret equals top minus best. Gap equals probability-weighted blend ADE minus best. The blend can outperform every discrete candidate. Future labels cannot be used to pick a trajectory at inference. Minimum FDE selects independently. Miss means all four endpoints exceed 2 m error.

| Group | Count | Blend | Best | Gap | Miss | 6 s loop |
|---|---:|---:|---:|---:|---:|---:|
| All | 1683 | 0.5040 | 0.2848 | 0.2192 | 5.96% | 1.7201 |
| Start | 105 | 0.7976 | 0.2433 | 0.5543 | 0.63% | 2.2868 |
| Hold | 357 | 0.0508 | 0.0513 | -0.0005 | 0% | 0.3091 |
| Stop | 64 | 0.6372 | 0.4110 | 0.2263 | 4.69% | 2.1153 |
| Slowing | 324 | 0.7592 | 0.3788 | 0.3803 | 7.92% | 2.6963 |
| Turn | 88 | 1.1847 | 0.8710 | 0.3137 | 43.18% | 4.7111 |
| Multi | 369 | 0.3687 | 0.1903 | 0.1785 | 1.63% | 1.0465 |

Start and hold require initial speed below 0.5 m/s and peak displacement over 6 s of at least 2 m or at most 0.5 m respectively. Stop goes from at least 1 to below 0.5 m/s by 3 s. Slowing is a drop above 1 m/s. Turn means net heading change of at least 30 degrees by 3 s. Multi means two or more initial map tokens, a density proxy. Tags overlap. Exclusive rows assign the first matching tag in order turn, stop, slowing, start, hold, multi, other. Their shares of summed blend ADE are 12.29%, 4.81%, 22.20%, 9.29%, 2.14%, 8.61%, 40.67%. The residual group deserves further inspection.

## Choose one change at a time

1. Read the [30 highest-error windows](../results/bottleneck_cases.csv). Compare best and gap. A high best suggests missing trajectories. A high positive gap suggests scoring or blending. Review logged tracks before assigning a cause.
2. Read the [paired contrasts](../results/bottleneck_pairs.csv). No_lead clears the explicit lead fields. No_tracks clears the actor tensor, which may also contain the lead. No_traffic clears both before generation. Positive deltas mean worse performance. Removing both raises ADE by 0.02285 m and mean replay error by 0.24744 m when repeated at every decision. These measure sensitivity under masking, not the effect of retraining. Loop uses 60 noninitial points over 6 seconds with nonreactive traffic.
3. Try the [temperature sweep](../results/bottleneck_temperature.csv). Softmax(logits/T) changes blending while keeping candidates and ranking fixed. T=2 lowers ADE from 0.50398 to 0.49191 m but raises hold ADE by 0.00078 m. This is an exploratory open-loop result. Future comparisons should include this cheap control.
4. Before training, write down one hypothesis, fixed seeds, primary metric and acceptable regressions. Compare ego-conditioned attention to single and uniform under identical settings on slowing and start windows. Test route-conditioned generation separately on turns using minimum FDE and miss rate. Repeat 6 s replay including hold departures, overlap and off-map. Keep previous test drives closed. Validate a frozen choice once on fresh disjoint drives.

