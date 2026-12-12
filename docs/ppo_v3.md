# PPO V3 | Can recent lead motion help the ego start?

Keep V1 as the PPO comparison baseline. V3 reduced mean and final position errors on both splits, yet reached 2 m less often on recorded starts. The supervised reference remains unchanged. We did not evaluate the supervised reranker on these test drives.

![Held-out effects](../figures/ppo_v3.png)

## Matched comparison

We kept the [V1 reward](ppo.md), including its 0.05 progress weight, after the [V2 study](ppo_v2.md). The same frozen four-candidate generator and controller run for 12 decisions at 0.5 s intervals. Each seed (17, 37, 73) trains on 2,115 episodes from 24 training drives with six PPO updates.

V3 adds seven zero-initialized actor weights. A candidate's three-second forward displacement, clipped to [0, 6] m and divided by two, multiplies seven quantities from observed history. These are estimated longitudinal lead speed, gap rate, speed minus recent fitted slope, contiguous low-speed duration over the last four intervals, scaled gap, an indicator for forward speed above 0.5 m/s, and slope availability. Context values are clipped to [-3, 3]. The slope difference is a trend proxy. No logged future motion enters these inputs.

The extra logits apply only below 0.5 m/s with a retained lead and valid two-frame velocity. V1 already saw lead features. V3 explicitly couples them to each candidate's forward motion. Training jointly updates the actor and critic, so the two learned policies can differ even when the extra branch is inactive.

## Six-second paired replay

The [joint split](joint.md) holds out 32 Pittsburgh parent drives from training and development. They were previously evaluated for supervised adaptation. This is a custom holdout within nuPlan Train, with no guarantee of route independence. We retained 3,341 of 3,407 scenes using the existing history and timestamp checks. Training and development parent IDs and anchor tokens were checked for disjointness from test. We used the final checkpoint for every seed without choosing a seed by outcome.

| Test metric | V1 | V3 | V3 minus V1 [95% interval] |
|---|---:|---:|---:|
| Start reaching 2 m (227) | 44.64% | 43.61% | -1.03 pp [-1.73, -0.42] |
| Hold reaching 2 m (663) | 5.48% | 5.18% | -0.30 pp [-0.58, 0.00] |
| Mean error (m) | 1.9481 | 1.9255 | -0.0226 [-0.0304, -0.0154] |
| Final error (m) | 5.5793 | 5.5193 | -0.0600 [-0.0889, -0.0327] |
| Progress (m) | 26.2482 | 26.3189 | +0.0707 [0.0485, 0.0936] |
| Map departure | 10.18% | 10.11% | -0.07 pp [-0.29, 0.15] |
| Box overlap | 6.37% | 6.40% | +0.03 pp [-0.14, 0.21] |

On 1,652 development episodes, mean error fell from 1.936 to 1.911 m and start crossing fell from 43.97% to 42.91%. Both splits use [the same group definitions](ppo_v2.md). Starting below 0.5 m/s, a recorded peak displacement of at least 2 m defines start and at most 0.5 m defines hold. The test remainder includes 33 creeping and 2,418 initially moving episodes. A simulated crossing in any direction does not measure correct onset time.

The intervals resample whole drives 5,000 times after averaging paired episode differences across fixed seeds. They exclude retraining uncertainty. Test start differences vary by seed (-1.32, +0.44, -2.20 percentage points). Mean error fell for all three. Overlap and off-map intervals include zero. Other vehicles follow recorded tracks, and these proxy metrics cannot establish real-world safety.

## Initial lead coverage

This exploratory breakdown uses the filtered candidate at the first decision. Counts are episodes. Rates average the three seeds.

| Recorded start subgroup | Test episodes | V1 crossing | V3 crossing |
|---|---:|---:|---:|
| No retained lead with valid velocity | 122 | 35.52% | 34.70% |
| Estimated longitudinal speed above 0.5 m/s | 27 | 71.60% | 70.37% |
| Other valid velocity | 78 | 49.57% | 48.29% |

Only 27/227 starts had a clear forward-speed signal at the first decision. Missing velocity can reflect filtering or short history. The group does not prove that the road ahead was empty. This coverage finding cannot establish why the aggregate error improved. Next, use development traces to measure when the signal first appears and whether any generated candidate could actually initiate motion. Reserve new logs for a future confirmatory comparison.

## Reproduce

Complete [V1](ppo.md#reproduce) first. Retain its checkpoints, development traces and original split caches. Set MAP to the Pittsburgh GeoPackage and ZIP to the Pittsburgh training archive. Run from the repository root in a Bash shell.

~~~bash
python -m experiments.prepare_replay "$ZIP" test
python -m experiments.train_ppo "$MAP" --variant ppo_v3
python -m experiments.evaluate_lead "$MAP" dev
python -m experiments.evaluate_lead "$MAP" test
python -m experiments.audit_lead "$MAP"
python -c "from pathlib import Path; import shutil; [shutil.copy(p, 'results') for p in Path('artifacts/joint').glob('ppo_v3_*.csv')]"
python -m experiments.plot_lead
python -m unittest discover -s tests
~~~

[Dev scores](../results/ppo_v3_dev_scores.csv) / [Dev intervals](../results/ppo_v3_dev_paired.csv) / [Test scores](../results/ppo_v3_test_scores.csv) / [Test intervals](../results/ppo_v3_test_paired.csv) / [Lead coverage](../results/ppo_v3_lead.csv) / [Training](../results/ppo_v3_training.csv)
