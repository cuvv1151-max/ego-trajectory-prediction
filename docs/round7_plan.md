# Round 7 plan: MPC execution and PPO refinement in closed loop

**Status.** This plan is pre-registered from the commit that first merges it into main. That merge happens before any round 7 test drive is read. Changes after the merge are allowed only as numbered amendments at the end of this page, each pushed before the data it concerns is read.

## Question

Rounds 1 to 6.5 improved what the policy predicts. Round 7 asks whether the driving improves when the policy stays the same and either of two things changes:
- **7a, the executor.** The current tracker (pure pursuit and a distance-based speed controller) is replaced by a model predictive controller (MPC). The MPC looks ahead, avoids predicted contacts and stays on the map.
- **7b, the plan.** A small residual on the plan is trained with PPO inside the closed-loop replay. The aim is to reduce compounding error.

Neither change touches the confirmed prediction stack.

## Systems

| Name | Planner | Executor |
|---|---|---|
| R0, reference | Calibrated fixed switch, confirmed in [round 6.5](round65.md) | Current pursuit tracker |
| R1 | Same as R0 | MPC (7a) |
| R2 | Same as R0, plus the PPO residual (7b) | The executor selected after 7a: R1's MPC if it goes forward, else the pursuit tracker |
| S, external reference | Distilled student | Current pursuit tracker |

All systems use seeds 17, 37 and 73 and the round 6.5 calibrations. Nothing in the prediction stack is retrained. The replay definitions stay as they are:
- 6 s, with a new plan every 0.5 s;
- the 10 Hz bicycle with its limits: acceleration −5 to +2.5 m/s², jerk ±4 m/s³, steering ±0.55 rad at 0.55 rad/s;
- nonreactive traffic;
- all metrics.

Round 7 also saves `progress` and `jerk_rms`, which the replay already computes.

## Data roles

| Data | Drives | Role |
|---|---:|---|
| Boston training, parts 0 to 2 | 90 | PPO rollouts |
| Boston training, part 3 | 30 | PPO stop rule, training-only validation |
| Boston development | 30 | 7a grid and 7b development (heavily reused, so estimates are optimistic) |
| Singapore development | 100 | 7a grid and 7b development (reused from round 6.5) |
| Singapore round 7 test | 70 | **Sealed** until the round 7 lock. These are ranks 1 to 70 of the 140 untouched reserve drives |
| Singapore remainder | 70 | Untouched. Kept for later rounds, for example the start gate from round 6.5 |
| Boston test, Singapore 6b test, Singapore 6.5 holdout | 200 | Not used |

`python -m experiments.round7_split` reads drive names only. It checks the untouched list against its round 6.5 hash and publishes `results/round7_split.json`.

## 7a: MPC executor

**Inputs.** At every 0.1 s control tick the MPC sees:
- the simulated ego state;
- the current plan of six waypoints;
- vehicles observed at the current tick and 0.5 s earlier;
- the drivable area: the union of lane, connector and intersection polygons, the same area used by the map-departure metric.

No logged future of the ego vehicle or of traffic is used.

**Prediction of other vehicles.** Each vehicle keeps its current heading and the velocity implied by its two observations. A vehicle seen only once is held still.

**Candidates.** Each candidate starts from the pursuit tracker's command at the current tick and adds two offsets:
- acceleration offsets: −4, −2, −1, 0 and +1 m/s²;
- steering offsets: −0.08, −0.04, 0, +0.04 and +0.08 rad.

That gives 25 candidates. Each holds its command for 3 s; the bicycle model rolls it forward at 0.1 s steps and applies its limits at every step. The MPC applies the cheapest candidate's command for one tick and solves again at the next. With only the zero-offset candidate it reproduces the pursuit tracker exactly; a test checks this.

**Cost of a candidate.** Over the 3 s horizon the cost J is the sum of five terms:
- **Tracking:** squared distance between the rollout and each plan waypoint still ahead, compared at that waypoint's time, with weight 1.
- **Contact:** a predicted overlap with any vehicle at a step, with weight w_c, discounted by 0.9 per 0.1 s step. The ego rectangle is inflated by a margin m.
- **Map:** the rear point outside the drivable area at a step, with weight w_m and the same discount.
- **Acceleration:** squared acceleration, with weight 0.01.
- **Jerk:** squared change in acceleration, with weight 0.01.

**Development grid.** Eight configurations, with no other tuning:
- w_c: 10 or 100;
- w_m: 1 or 10;
- m: 0 or 0.5 m.

Each configuration is replayed on Boston development and Singapore development. The configuration that goes forward has the lowest overlap rate averaged over the two cities, among those meeting the selection rule below in both cities. If none meets it, 7a stops and R2 uses the pursuit tracker.

## 7b: PPO residual

**Action.** Every 0.5 s the policy outputs two numbers, each bounded by tanh:
- a speed scale s in [0.8, 1.25], which multiplies the forward coordinate of every waypoint in the ego frame;
- a lateral shift d in [−0.5, +0.5] m, added to the lateral coordinate as a linear ramp: d·k/6 at waypoint k.

With s = 1 and d = 0 the plan is unchanged. The network starts at exactly that, so R2 starts identical to its executor.

**Observation.**
- the 14 start features;
- the six plan waypoints in the ego frame;
- ego speed, acceleration and steering;
- the lane-relative lateral offset, heading error and curvature from the map match at the current pose.

**Reward per half-second.** Logged future motion is used only to compute the reward:

~~~text
r = − 0.2·min(mean position error over the 5 ticks, 8)
    − 2·[any overlap at the 5 ticks] − 1·[rear point outside the map at any of the 5 ticks]
    + 0.05·progress along the logged half-second − 0.01·mean |jerk|
~~~

**Networks and training.**
- **Networks.** Separate actor and critic, each with two hidden layers of 64 units. The actor is Gaussian; its mean layer starts at zero and its log standard deviation at log 0.1.
- **Settings.**
  - Adam at 3·10⁻⁴;
  - clip 0.2;
  - γ = 0.97 and GAE λ = 0.95;
  - 4 epochs per batch and minibatches of 256 decisions;
  - entropy coefficient 0.001;
  - gradient norm at most 0.5;
  - advantages normalized within each batch.
- **Training budget.** For each seed, 40 batches of 512 episodes, drawn from Boston training parts 0 to 2 with a fixed random generator. The executor stays in the loop.
- **Seeds.** The PPO seed equals the planner seed.
- **Checkpoint.** The final checkpoint is used. No checkpoint is chosen by development results.
- **Evaluation.** The policy uses its mean action.

**Stop rule.** Before any development replay, compare the final policy with the identity policy on Boston training part 3, on the same episodes. If the final policy's mean return is not higher for at least two of the three seeds, 7b stops.

## Selection for confirmation

A system goes to the test drives only if, on Boston development and Singapore development separately:
- its primary outcome moves in the intended direction;
- it stays inside every guardrail below.

`python -m experiments.round7_confirm select` applies this rule mechanically and writes the record. If nothing qualifies, there is no confirmation run.

## Confirmation criteria

Each comparison runs once, on the 70 sealed drives:
- every clip, seeds 17, 37 and 73;
- per-clip seed means;
- 5,000 paired drive resamples.

| Comparison | Primary outcome | Passes if |
|---|---|---|
| C1: R1 against R0 | Box overlap rate, all clips | Upper 95% bound < 0 |
| C2: R2 against its executor | Replay mean error, all clips | Upper 95% bound < 0 |

Guardrails, applied to both comparisons:

| Guardrail | Limit |
|---|---|
| G1, false departure on holds | Upper bound ≤ +1.5 pp |
| G2, map departure | Estimate ≤ +0.5 pp |
| G3, mean error (C1) or overlap rate (C2) | Estimate ≤ +0.05 m or ≤ +0.5 pp |
| G4, 2 m crossing on near-rest starts | Estimate ≥ −2 pp |

**Verdicts.**
- **Inconclusive** if a primary group has fewer than two drives.
- **Rejected** if any guardrail fails.
- **Confirmed** if the primary outcome and all guardrails pass.
- **Not confirmed** if only the primary outcome fails.

C1 and C2 answer different questions and are decided separately, without a multiplicity correction. The table states this.

**Descriptive, without a verdict.**
- R0 against S: mean error, overlap and map departure;
- progress and jerk RMS for every system;
- overlaps split by whether the vehicle first touched is ahead of the ego rectangle's center;
- per-seed results, and results without seed 17;
- run time per replay.

## Order of work

1. Merge this plan, then run `round7_split` and push its public record.
2. Build the MPC with its tests. Run the 7a grid on development and record the executor choice.
3. Train PPO on the chosen executor and apply the stop rule. If PPO continues, run its development comparison.
4. Run `select`, then lock: plan, selection, split records, models, calibrations, PPO checkpoints, MPC configuration, map, code and runtime. Push the lock.
5. Ingest the 70 test drives; the ingestion refuses without the public lock. Push the ingestion summary.
6. Replay each system once and report every result, whatever the verdict.

## Commitments

- **What stays fixed:** the data roles, the MPC candidates and grid, the PPO action, reward, budget and stop rule, and the confirmation criteria do not change after the merge, except by a numbered amendment.
- **Development data:** development may compare systems. It may not touch the test drives or the untouched remainder.
- **Computing limits:** if the MPC or PPO cannot run within the time available, the budget may be reduced only by an amendment pushed before any development result of that component is seen.

## Amendments

**1. Contact weight grid.** Pushed before any MPC replay on real data.

**Change.** In the 7a grid, w_c takes the values 100 and 1000 instead of 10 and 100. Everything else is unchanged: the candidates, the other cost terms, the 0.9 discount, w_m, m and the selection rule.

**Reason.** On synthetic straight-road scenes with a stopped vehicle ahead, w_c = 10 never braked in time at 10 or 15 m/s. Its overlaps against the tracking cost were too small. With w_c = 100 the MPC avoided the vehicle at 5 and 10 m/s but not at 15 m/s. With w_c = 1000 it avoided all four scenes. The test and the scale table are in [round 7 development](round7_dev.md).
