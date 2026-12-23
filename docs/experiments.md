# Experiment guide

[Project overview](../README.md) · [中文主页](README.zh-CN.md) · [Reproduce](reproduce.md) · [Reference tables](../results/) · [Figures](../figures/)

Each report names its data split and training inputs. Some later studies revisit an earlier holdout. Check the report before treating a number as independent evidence. The links below follow the research questions and the main dependencies.

[Singapore audit and frozen evaluation protocol](singapore.md) (P3; decision rule amended before any Singapore log was read; [result](round6b.md) confirmed)

## 1. Transfer across datasets

| Report | Question |
|---|---|
| [Residual forecasting](experiment_report.md) | How much does motion history add to constant velocity on nuScenes and nuPlan Mini? |
| [Learned low-speed gate](learned_gate.md) | Can Mini labels teach a frozen model when to suppress a correction? |
| [Top-K agents](topk.md) | Do nearby tracks help after controlling for model capacity? |
| [Temporal encoder](temporal.md) | What transfers to 40 held-out Pittsburgh drives with frozen weights? |
| [Domain adaptation](joint.md) | How much nuScenes accuracy is lost after fine-tuning on Pittsburgh? |

## 2. Candidate generation and selection

| Report | Question |
|---|---|
| [HD maps](hdmap.md) | Which gains come from lane geometry and which from lead filtering? |
| [Four trajectory hypotheses](multimodal.md) | Can the decoder cover the future even when the top choice misses it? |
| [Reranking](ranking.md) | How much of that coverage can a scorer recover without future labels? |
| [Six-second ego replay](closed_loop.md) | What changes when each plan affects the next observation? |
| [PPO pilot](ppo.md) | How does learned selection compare with supervised ranking? |
| [Progress reward](ppo_v2.md) | Who gains when the progress weight is quadrupled? |
| [Lead interactions](ppo_v3.md) | Does the gain survive on held-out Pittsburgh logs? |
| [Oracle selection](oracle.md) | Did a missed start have a usable candidate? |

## 3. Learning a single replay policy

| Report | Question |
|---|---|
| [Behavior cloning](bc.md) | What changes after PPO fine-tuning? |
| [BC regularization](regularized.md) | Can retaining the cloning objective recover missed starts? |
| [Consensus](consensus.md) | Is selecting the medoid of three plans worth the inference cost? |
| [Distillation](distill.md) | How much of that behavior can one student recover? |
| [DAgger](dagger.md) | Do student-state labels beat equal-budget logged-state training? |
| [Motion classes](intent.md) | Does classification accuracy hide missed creep cases? |
| [Traffic lights](signals.md) | How many training anchors have usable signal associations? |
| [Low-speed mining](mining.md) | Does additional low-speed training help starts and holds together? |
| [False departures](departures.md) | What happens when the training replay supplies hard holds? |
| [Historical holdout](holdout.md) | Did the development-selected penalty transfer to previously evaluated drives? |

## 4. Cities, maps and interaction

| Report | Question |
|---|---|
| [Frozen Boston transfer](boston.md) | Does the Pittsburgh calibration transfer to Boston logs? |
| [Braking](braking.md) | How often does a slowing ego have a measurable lead? |
| [Directed lane search](corridor.md) | Does filling an empty lead slot improve replay? |
| [Frenet scoring](frenet.md) | Does lane-relative scoring outperform Cartesian scoring? |
| [Multi-city training](multicity.md) | How do joint training and fine-tuning compare on 50 held-out Boston drives? |
| [Traffic pooling](neighbors.md) | Does attention beat a single map-prioritized vehicle? |
| [Bottleneck diagnostics](bottleneck.md) | Which errors arise from missing candidates, scoring or traffic inputs? |
| [Score calibration](score_calibration.md) | Can lower open-loop error coexist with more false departures? |
| [Cross-attention](cross_attention.md) | Does conditioning on ego state improve on uniform pooling? |
| [Longitudinal intent](longitudinal.md) | Can the classifier identify three-second starts? |
| [Class imbalance](intent_balance.md) | How do sampling and weighting change recall and false positives? |
| [Directed lane proposals](route_bank.md) | Do map routes improve turn coverage at a fixed candidate count? |
| [Map-8 fallback](route_gate.md) | Can a low-speed fallback preserve the student's start decisions? |

## 5. Why a stopped car stays stopped

These seven reports use the same Boston development cohort. Run their preparation steps in order when rebuilding cached models.

| Report | Question |
|---|---|
| [5 · Temporal baselines](history5.md) | What do intent supervision, lane geometry and nearby vehicles add? |
| [5.4 · Residual timing](history54.md) | Does the time envelope suppress motion early in the plan? |
| [5.5 · Start intent](history55.md) | When the gate opens, does the simulated ego actually move? |
| [5.6 · Prediction vs control](history56.md) | Did the plan request enough acceleration? |
| [5.7 · Start expert](history57.md) | Can onset and acceleration prediction rescue near-rest starts? |
| [5.8 · Hard negatives](history58.md) | Which starts are lost when the model learns to stay still? |
| [5.9 · Expert routing](history59.md) | Can a speed switch recover slow rolls, and does full replay reproduce the results? |
| [6a · Boston test](round6a.md) | Does the switch keep its advantage on drives that played no part in selecting it? Confirmed, with a smaller effect. |
| [6b · Singapore](round6b.md) | Does it transfer to another city without retraining? Confirmed, with a gain similar to development. |
| [6 · Exploratory analysis](round6_analysis.md) | Why is seed 17 an outlier, and why do near-rest starts fail in Singapore? |
| [6.5 · Plan](round65_plan.md) | Can seed 17's bias and starts without a lead vehicle be fixed, and confirmed on fresh Singapore drives? |
| [6.5 · Development](round65_dev.md) | How do the two fixes do on development data? |
| [6.5 · Confirmation](round65.md) | Does per-seed calibration hold on 50 sealed Singapore drives? Confirmed: mean error −0.248 m, every drive improved. |
| [7 · Plan](round7_plan.md) | Does an MPC executor reduce contacts, and does a PPO residual reduce replay error, with the confirmed predictor unchanged? |
| [7 · Development](round7_dev.md) | Which executor and residual go forward? The MPC cuts overlap but moves held vehicles; the PPO residual goes to the test. |
| [7 · Confirmation](round7.md) | Does the PPO residual lower replay error on 70 sealed Singapore drives? Not confirmed: −0.002 m (−0.012 to +0.007), guardrails held. |
| [8 · Pilot](round8_pilot.md) | Which direction is worth a plan? An MPC that cannot leave a planned stop keeps most of the overlap reduction; exploratory, development data only. |
| [8 · Plan](round8_plan.md) | Does an MPC that cannot leave a planned stop reduce contacts on the last untouched drives, and does the calibrated switch beat the student on replay error in Singapore? |
| [8 · Development](round8_dev.md) | Which MPC candidate goes forward? H2, which leaves faster vehicles ahead out of the contact cost. |
| [8 · Confirmation](round8.md) | C1 confirmed: the hold-rule MPC cuts overlap by 1.82 pp (−2.10 to −1.54) with every guardrail held. C3 rejected: R0 has 14.5 cm less error than the student but 0.58 pp more overlap. |

## 6. v2: generative planning

| Page | Question |
|---|---|
| [v2 plan](v2_plan.md) | Can a generative planner beat the confirmed system on new sealed drives, and at what runtime cost? Module layout, data roles and phases. |
| [v2 development](v2_dev.md) | P0: a runner that hands planners a context without the future, and vehicle tokens for a scene encoder. |
| [Round 9 draft](round9_draft.md) | Draft comparisons for Las Vegas, superseded by the plan. |
| [9 · Plan](round9_plan.md) | Does the hold-rule MPC's gain replicate in Las Vegas, does a diffusion planner beat the confirmed system on replay error, and where does PDM-Closed stand? Amendments: [archives](round9_amendment01.md), [transport](round9_amendment02.md), [scoring harness](round9_amendment03.md). [Lock](round9_lock.md). |
| [9 · Confirmation](round9.md) | C1 confirmed: overlap −3.06 pp (−3.34 to −2.78) on 100 sealed drives, every guardrail held. C2 not confirmed: the diffusion planner has 0.151 m more replay error. |

## Reproduce the early failure analysis

First complete the [frozen transfer run](../README.md#reproduce-the-frozen-transfer-result). Run these commands from the repository root with the same paths. The lock fixes the drive split before gate selection. The last two commands reuse test examples for exploratory analysis.

~~~bash
python -m experiments.direction_filter /path/to/v1.0-trainval
python -m experiments.lock
python -m experiments.low_speed_gate dev
python -m experiments.low_speed_gate test
python -m experiments.extract_lead /path/to/data/cache/mini artifacts
python -m experiments.lead_start_analysis
~~~

[Direction ablation](../results/direction.csv) · [Gate scores](../results/test_scores.csv) · [Paired intervals](../results/test_paired.csv) · [Lead-motion replay](../results/replay.csv)
