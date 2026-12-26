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

## 7. v3: encoders and selection for the diffusion planner

Development drives only. Nothing here is confirmed, and none of it replaced the planner that round 9 tested.

| Report | Question |
|---|---|
| [3.1 · Temporal histories](v3_temporal.md) · [3.2 · Training](v3_training.md) | Should time be encoded before vehicles interact? Three encoders with the same data and budget. |
| [3.3a · Open loop](v33_open.md) · [3.3b · Closed loop](v34_off_map.md) | Does temporal attention lower the error? In replay by 5.7 cm in Boston and 6.2 cm in Singapore; map departures rise in Boston. |
| [3.4b · First departures](v34_trace.md) · [3.4c · Reranking](v34c.md) · [3.4d · All clips](v34d.md) | Was a better plan among the 16 samples, and do map and overlap costs find it? |
| [3.5 · Who gains](v35_analysis.md) · [3.6 · Ablation](v36.md) · [3.7 · Adaptive weights](v37.md) | Which clips does reranking help? The mean gain is about 5 mm; weights that adapt to speed or risk add nothing. |
| [3.8a](v38a.md) · [3.8b](v38b.md) · [3.8c](v38c.md) | How much could a perfect choice gain on the first plan, and how does one changed choice spread through a replay? |
| [3.8d](v38d.md) · [3.8e](v38e.md) · [3.8f](v38f.md) · [3.8g](v38g.md) | Do better forecasts of other vehicles improve the choice? No clear gain in either city. |
| [3.8h · Pilot](v38h.md) · [3.8i · All clips](v38i.md) | Does a finer map cost pick better plans? Map departures fall by 0.34 pp in Boston and 0.62 pp in Singapore; error and overlap stay level. |
| [3.8j](v38j.md) · [3.8k](v38k.md) · [3.8l](v38l.md) | Why do CPU and GPU replays drift apart? In the worst clip, a contact cost switches on when a gap changes by 0.1 mm. |
| [3.9a](v39a.md) · [3.9b](v39b.md) · [3.9c](v39c.md) · [3.9d](v39d.md) | Vehicle-to-lane attention: inputs, geometry, model and training. |
| [3.9e · Comparison](v39e.md) | Does it help? Slightly in open loop. In replay it is 2.5 cm worse in Boston and level in Singapore. |

## 8. v4: camera and LiDAR perception

nuScenes, offline. The reports from 4.3 on are in Chinese. Code and commands: [v4/README.md](../v4/README.md).

| Report | Question |
|---|---|
| [4.1 to 4.3b · Data audit, viewer, annotation](../v4/README.md) | Do images, points and poses line up, and how is a vision-language model scored blind? |
| [4.3d, 4.4a · Image questions and detection](../v4/v43d_v44a.md) | How well does Qwen3-VL-2B answer yes-or-no questions on 36 images? 219 of 251, against 217 for the most common answer. |
| [4.4b · Masks and points](../v4/v44b.md) · [Review](../v4/v44b_review.md) | Does a mask pick a vehicle's LiDAR points better than its box? F1 83.5% against 76.5% on 12 frames, 89.0% against 88.7% once both check depth. |
| [4.4c · Distance](../v4/v44c.md) | Which points give the best distance to a vehicle? A gain found on 23 frames did not repeat in 4.4c2. |
| [4.4c2 · See-through occluders](../v4/v44c2.md) | Confirmed on 60 scenes: skipping them cuts severe errors by 4.1 pp (6.7 to 2.1) and raises coverage by 3.0 pp. |
| [4.5 · Data audit](../v4/v45_audit.md) · [Test](../v4/v45.md) | Can a perceived lead vehicle stand in for the annotated one? Confirmed on 60 scenes: plans come 0.036 m closer to those made from annotations. |

## 9. v5: tracking and LiDAR odometry

nuScenes, offline. The reports from 5.8 on are in Chinese; [5.12](../v5/v512.md) sums up 5.1 to 5.11 with every negative result. Code and commands: [v5/README.md](../v5/README.md).

| Report | Question |
|---|---|
| [5.1 · Baseline](../v5/README.md) · [5.2](../v5/v52.md) · [5.3](../v5/v53.md) | Point-to-plane ICP at 20 Hz. A sparser local map and a second motion compensation both lose accuracy. |
| [5.4](../v5/v54.md) · [5.5](../v5/v55.md) · [5.6](../v5/v56.md) | Can revisits correct drift? No scene of the 850 returns to its own path, so loop closing cannot be tested on real loops. |
| [5.7 · Boxes from a vision-language model](../v5/v57.md) | Can they select points to remove? Usable answers for 30 of 72 images; stopped. |
| [5.8 · Tracking](../v5/v58.md) | Confirmed on 75 scenes: tracking tells moving from parked vehicles 2.4 pp better than two frames do, and LiDAR odometry can stand in for the reference poses. The gain for the lead vehicle is real but only 3.7 mm. |
| [5.9 to 5.11 · Failure check, vehicle removal](../v5/v59.md) | Confirmed on 85 scenes: the check cuts gross failures from 35 to 20. No evidence that removing vehicle points helps. |
| [5.13 · 20 Hz tracking](../v5/v513.md) | No evidence on 159 scenes: 29 to 6 failures, but most of the gain came from two scenes. |
| [5.14 · Elevated points](../v5/v514.md) | Confirmed on 191 scenes: 16 to 5 failures, none added. The last odometry round. |

## 10. v6: detection at night

nuScenes and nuImages, offline. Reports in Chinese.

| Page | Question |
|---|---|
| [Plan](../v6/plan.md) · [Report](../v6/report.md) | Does fine-tuning YOLO26n-seg on nuImages find clearly more vehicles at night? Not confirmed on 81 scenes: 50.4% to 57.1%, a gain of 6.7 pp whose lower bound, 4.6, misses the 5 asked for. No guardrail failed. Doubling the input size instead lowers it to 41.6%. |

## 11. Deployment

| Page | Question |
|---|---|
| [Plan](../deploy/plan.md) · [Report](../deploy/report.md) (Chinese) | Can a C++ program replace PyTorch for the diffusion planner? Yes: plans differ by at most 0.061 mm and no closed-loop outcome changes. It takes about half the time, but one of five rounds missed the registered limit. |
| [Code and commands](../deploy/README.md) | ONNX export, C++ library and program, Docker image, and how to run every measurement. |

## 12. v7: traffic that reacts

nuPlan, Las Vegas. Plan and report in Chinese.

| Page | Question |
|---|---|
| [Plan](../v7/plan.md) · [Report](../v7/report.md) | Do the planning results hold when the other vehicles brake for the ego car? Three claims confirmed on 50 unopened drives, 10,763 clips. The hold-rule MPC keeps its lead over the pursuit tracker, 0.62% overlap against 3.50%. PDM-Closed, which had the fewest overlaps in recorded traffic, now has more than R1, 1.50%. And 84% of R1's overlaps in recorded traffic came from vehicles that could not react. |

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
