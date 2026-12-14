# Route ranking and low-speed fallback

Advance Map-8 with the hard gate to independent confirmation. Keep the frozen student as the main reference. On Boston development, the gate removed the extra false departures while preserving the map branch's turn and off-map gains. Relative to Map-8 alone the change in overall replay error was small and uncertain (-1.12 mm, paired 95% interval -2.58 to +0.30 mm).

![Paired Boston replay effects](../figures/route_gate.png)

## Results

Distances are metres. ADE spans three seconds. Replay, turn and slowing errors span six seconds. Start and false departure denote the fraction reaching two metres in recorded start and strict hold groups respectively.

| Variant | ADE | Turn ADE | Replay | Turn | Slowing | Start | False departure | Overlap | Off map |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Student | .50398 | 1.18467 | 1.72005 | 4.71106 | 2.69631 | 65.40% | 10.27% | 5.33% | 5.35% |
| Map-8 | .50414 | 1.18871 | 1.70172 | 4.48854 | 2.64477 | 65.71% | 11.02% | 5.11% | 3.47% |
| Hard | .50746 | 1.18944 | 1.70060 | 4.48808 | 2.64471 | 65.40% | 10.27% | 5.15% | 3.47% |
| Soft | .50767 | 1.18913 | 1.70218 | 4.48708 | 2.64482 | 65.40% | 10.27% | 5.15% | 3.47% |
| Rank | .49215 | 1.16030 | 1.76435 | 4.68598 | 2.56729 | 78.41% | 23.16% | 5.07% | 3.96% |
| Rank + hard | .49583 | 1.17149 | 1.70655 | 4.68754 | 2.55601 | 65.40% | 10.27% | 5.41% | 3.96% |

Hard versus student reduced overall error by 1.94 cm (0.22 to 3.61), turn error by 22.30 cm (4.88 to 38.01) and off-map rate by 1.88 percentage points (1.36 to 2.43). Each seed preserved every student start and hold crossing decision. Relative to Map-8, false departures fell 0.75 points (0.17 to 1.51). The hard gate loses the small Map-8 start-rate gain. Its open-loop ADE worsened and it narrowly missed the 1.70 m replay target.

Ranking alone reduced turn blend ADE but top-1 ADE changed from 1.25037 to 1.25109. Mean initial expansion mass on turns increased from 15.92% to 18.90%. The ranker added 50, 62 and 26 false departures relative to the student across the three seeds. Adding the gate restored the aggregate rate, with one added and one removed crossing across seeds. Check per-decision motion before attributing this to a specific feature. A next comparison should separate route selection from longitudinal speed selection. The unchanged raw Map-8 turn miss rate of 21.21% does not measure the final gated output.

## Protocol

Use the [Map-8 bank](route_bank.md) unchanged and keep the previous independent test drives sealed. Fit on 7,416 scenes from 120 Boston training drives. Evaluate 1,683 initial scenes from 30 disjoint development drives, including 88 turns, 105 starts and 357 strict holds. The student and candidate generator are frozen. Map-8 slots include the arc fallback when map geometry is unavailable. The original student uses four slots. Gates operate after proposal generation.

- Hard switches to the exact student below 0.5 m/s and uses Map-8 at and above this speed.
- Soft uses the clipped linear weight (speed - 0.5) / 1.5 for Map-8, with remaining mass on the student. Speed comes from the last observed half-second displacement and actual time interval.
- Rank adds a shared 42-to-32-to-1 SiLU network to the Map-8 logits. Inputs are 11 historical ego features, 12 candidate coordinates, 12 offsets from the parent and seven score, source and geometry features. The correction is clipped to three logit units. A zero-initialized output layer recovers Map-8.
- Rank + hard gate uses the learned logits and the same 0.5 m/s fallback. Each decision recomputes speed, candidates and weights. No gate observes the future or the evaluation group.

Train one ranker per seed for 100 full-batch AdamW updates (learning rate 0.01, weight decay 0.01). Loss is blended ADE plus 0.1 times cross-entropy against a soft target proportional to exp(-candidate ADE / 0.5 m). Ground truth enters only training targets and evaluation. Report means over 17, 37 and 73. After averaging per scene, resample whole drives 5,000 times for paired 95% intervals. These exploratory intervals do not adjust for multiple comparisons.

Replay uses the same 12 decisions and nonreactive recorded traffic as round 4. The reference traces are summarized using cached metrics checked against split and token order. New variants run all development scenes. Overlap and off-map are replay proxies. The mass column measures the initial probability on the four expansion slots. MinADE and miss rate measure proposal coverage before gating, including slots assigned zero weight.

[Scores](../results/gate_scores.csv) | [Paired contrasts](../results/gate_pairs.csv) | [Per-seed crossing changes](../results/gate_crossings.csv)

## Reproduction

Use the prior Map-8, neighbor and longitudinal caches and set BOS to the Boston GeoPackage in Bash. For an interrupted run with unchanged code and inputs append --resume to the training command.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.route_gate "$BOS" "$seed"
done
python -m experiments.route_gate_report
cp artifacts/joint/gate_*.csv results/
python -m experiments.plot_route_gate
python -m unittest discover -s tests
~~~
