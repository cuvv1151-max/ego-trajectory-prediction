# Low-speed DAgger with a frozen medoid teacher

Keep the [distilled student](distill.md) as the single-model baseline. Two rounds of student-state labeling did not clearly beat continued training on recorded states. Neither variant met the 6% false-movement target.

![Development replay results](../figures/dagger.png)

## Training protocol

Select the 578 of 2,115 training episodes whose last observed speed is below 0.5 m/s. This selection uses only the last two historical positions and their timestamps. For each seed (17, 37, 73), begin with the corresponding distilled blend. Run the student for six seconds with the same nonreactive traffic and controller. Only the student drives. The frozen [medoid ensemble](consensus.md) observes the same simulated state and supplies a local six-waypoint trajectory label. It includes the corresponding original frozen policy, so it is a learned teacher with correlated errors.

- Early DAgger collects six states per episode at 0.5 through 3.0 s. Aggregate 3,468 labels from the first round and 3,468 from a second rollout of the updated student. The 6,936 entries per seed include repeated episodes.
- Repeat uses the same episode indices and six timestamps from the cached recorded histories. Their teacher targets are reused. Round two duplicates the recorded entries to match the sampling layout.
- Late DAgger is a follow-up motivated by development errors. Restart the original student, collect at 3.5 through 5.5 s and aggregate 2,890 labels per round. There are five anchors instead of six. The teacher predicts from the observed state even when its plan extends past the evaluation horizon. No recorded future is needed for these labels.

Each variant uses 120 Adam updates per round at 0.0003 with optimizer state retained. Every step draws 128 examples with replacement from all 14,805 original demonstrations and 128 from the accumulated low-speed pool. Give equal weight to the original distillation objective (75% teacher ADE and 25% logged ADE) and teacher-only ADE on the low-speed batch. Gradients are clipped at 0.5. The generator remains frozen. The scoring network and weighted action decoder are unchanged. Training diagnostics compare both early policies on the current DAgger training states. They are in-sample diagnostics.

## Development results

The 17 Pittsburgh development drives contain 1,652 episodes. Recorded starts and holds begin below 0.5 m/s and reach at least 2 m or remain within 0.5 m respectively. A simulated crossing is the first observation at least 2 m from the start in any direction. The timing column counts crossings within one second of the recorded crossing, divided by all 94 starts including misses. Values average three student seeds. The teacher is a fixed ensemble repeated for pairing only.

| Method | Mean error (m) | Final error (m) | Starts crossing | Within 1 s | Holds crossing (332) |
|---|---:|---:|---:|---:|---:|
| Original student | 1.744 | 4.963 | 53.90% | 39.01% | 11.65% |
| Repeat, round 2 | 1.750 | 4.981 | 53.90% | 39.01% | 11.45% |
| Early, round 1 | 1.753 | 4.988 | 52.84% | 38.30% | 11.45% |
| Early, round 2 | 1.747 | 4.966 | 52.13% | 38.30% | 11.24% |
| Late, round 2 | 1.752 | 4.986 | 53.55% | 38.30% | 11.35% |
| Medoid teacher | 1.707 | 4.814 | 51.06% | 40.43% | 5.12% |

Early round 2 minus Repeat yielded -0.0034 m mean error (95% interval [-0.0094, 0.0031]), -0.20 percentage points in hold crossings [-0.47, 0.00] and -1.77 points in start crossings [-4.25, 0.37]. The interval for start crossings relative to the original student is [-3.16, -0.58] points. Intervals use 5,000 paired bootstrap resamples of drives after averaging episode differences across fixed seeds. No fresh test drives were used.

## Why collect later states?

Across 996 hold episode-seed pairs, early round 2 crossed in 112. Of these, 98 crossed after 3 s and 72 of those had stayed within 0.5 m through the first 30 replay ticks. These counts describe repeated runs, not independent episodes. Late collection raised start crossings by 1.42 points relative to early collection, with 0.10 points more hold crossings and 0.0057 m more mean error. A late threshold crossing alone does not identify the cause. The low-speed teacher target, candidate reachability and student decoding still need separate diagnostics.

## Reproduce

Complete [distillation](distill.md#reproduce) first. Retain its training tensors, three student checkpoints, per-seed development metrics and the three frozen reg05 policies. Set MAP to the Pittsburgh GeoPackage in Bash.

~~~bash
for seed in 17 37 73
do
    python -m experiments.train_dagger "$MAP" "$seed"
    python -m experiments.train_dagger "$MAP" "$seed" --late
    python -m experiments.evaluate_dagger "$MAP" "$seed"
done
python -m experiments.evaluate_dagger summary
python -m experiments.audit_dagger
python -c "from pathlib import Path; import shutil; [shutil.copy(Path('artifacts/joint')/('dagger_'+k+'.csv'), 'results') for k in ('training','scores','paired','timing','drift')]"
python -m experiments.plot_dagger
python -m unittest discover -s tests
~~~

[Training](../results/dagger_training.csv) / [Scores](../results/dagger_scores.csv) / [Differences](../results/dagger_paired.csv) / [Timing](../results/dagger_timing.csv) / [Late crossings](../results/dagger_drift.csv)
