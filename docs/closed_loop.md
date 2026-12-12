# Receding-horizon ego simulation

Reranking reduced mean tracking error and departures from mapped polygons in a six-second simulation. Comparing reranking with one query, the difference in vehicle-box overlap is inconclusive. These are exploratory results on reused Pittsburgh development drives. They are not official nuPlan scores.

![Feedback error and episode-level event rates](../figures/closed_loop.png)

## Results

| Controller input | Mean error (m) | Final error (m) | Box overlap | Outside map | Progress (m) | Longitudinal jerk RMS (m/s^3) |
|---|---:|---:|---:|---:|---:|---:|
| Straight coast | 3.135 | 8.413 | 13.14% | 16.40% | 24.38 | 0 |
| One query | 1.989 | 5.758 | 5.35% | 12.75% | 25.75 | 1.417 |
| Highest logit | 2.005 | 5.792 | 6.30% | 14.99% | 25.62 | 1.299 |
| Reranked | 1.831 | 5.217 | 5.10% | 8.07% | 25.85 | 1.364 |

Compared with highest logit, reranking reduces mean error by 0.174 m and outside-map episodes by 6.92 percentage points. Its longitudinal jerk rises by 0.064 m/s^3. Compared with one query, mean error drops by 0.158 m (95% interval 0.126 to 0.189 m) and outside-map episodes drop by 4.68 points (3.84 to 5.48). The paired overlap difference is -0.24 points [-0.78, +0.33]. A smaller error in reproducing recorded motion does not guarantee a better driving decision.

## Setup

- Use the first cached valid window per development scene. Keep 1,652 of 1,688 scenes across 17 drives. The history and maximum 90 ms observation-age checks exclude 36 scenes. No test drives are loaded. Initial 21 motion features and five surrounding-car histories match the original cache.
- Initialize from five recorded poses. Use measured displacement over the last interval for initial speed. Steering and acceleration start at zero. Thereafter the simulated ego state replaces incoming recorded poses. Traffic uses the last vehicle observations at or before each tick, without reaction to the simulated car. Only vehicle annotations are included.
- Rebuild motion inputs, the forward candidate, nearby tracks, current map geometry and query outputs every 0.5 s. Each forecast spans six nominal half-second intervals. The reranker uses the appropriate held-out drive fold from the [ranking experiment](ranking.md). No future timestamps, logged ego poses or future traffic observations enter planning. All modes use the same scenes. Their histories and future candidate sets can diverge after taking different actions.
- Use a 10 Hz kinematic bicycle with rear-axle reference, 3 m wheelbase, nonnegative speed, steering limit 0.55 rad and rate limit 0.55 rad/s. Track the 1.5 s point by pure pursuit and the 1 s point by a distance-based speed controller. Target longitudinal acceleration is clipped to [-5, 2.5] m/s^2 with a rate limit of 4 m/s^3 before the zero-speed clamp. Vehicle parameters are modeling assumptions. Coasting holds initial speed and zero steering.
- Interpolate simulated poses to the observed timestamps for scoring at 60 samples after initialization. Overlap means at least one oriented rectangle intersection with a replayed vehicle. The modeled ego rectangle is 5 by 2 m with its center 1.4 m forward of the rear axle. Outside map means the rear point falls outside all lane, connector and intersection polygons at least once. Logged ego replay gives zero such events under these definitions. Neither diagnostic checks continuous swept volume, traffic-light compliance, pedestrians or fault.
- Progress uses the recorded arc length at the waypoint closest to the simulated final position. The recorded reference averages 28.24 m. This is a retrospective proxy and can be ambiguous on loops. Jerk uses finite differences of applied acceleration, averaged as per-episode RMS. Average the three seeds (17, 37, 73) and bootstrap paired differences over entire drives 5,000 times with trained controllers fixed.

## Reproduce

Complete the [ranking protocol](ranking.md) first. Keep the original development caches, map model, decoders and all out-of-fold scorers. Use SQLite deserialize support and the map experiment dependencies. Replace the ZIP and map paths below.

~~~bash
python -m experiments.prepare_replay /path/to/nuplan-v1.1_train_pittsburgh.zip
python -m experiments.closed_loop /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg 17
python -m experiments.closed_loop /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg 37
python -m experiments.closed_loop /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg 73
python -m experiments.evaluate_loop /path/to/us-pa-pittsburgh-hazelwood/9.17.1937/map.gpkg
python -m experiments.plot_loop
python -m unittest discover -s tests -p test_loop.py
~~~

Keep raw replays and traces under artifacts/joint. [Aggregate scores](../results/loop_scores.csv) and [paired differences](../results/loop_paired.csv) are copies of the two generated CSVs. PPO has not been trained. Use training-only drives and independently trained scoring models before policy optimization.
