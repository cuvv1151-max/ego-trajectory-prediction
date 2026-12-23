# Replay animations

Two selected clips. Each shows what a difference looks like; neither is evidence for one.
[Las Vegas queue](#las-vegas-queue) · [Boston start](#boston-start)

## Las Vegas queue

[GIF](../figures/mpc.gif) | [Round 9 report](round9.md)

![The pursuit tracker drives into a stopped queue, the MPC slows down behind it](../figures/mpc.gif)

A test clip of round 9: drive `2021.05.20.18.55.21_veh-27`, token `3848f14bbc605be4`,
seed 17. Both cars start at 5.7 m/s behind a stopped queue and use the same planner.
Only the executor differs.

| | Pursuit tracker (R0) | Hold-rule MPC (R1) | Recorded car |
|---|---:|---:|---:|
| First overlap | 4.8 s | none | |
| Speed after six seconds | 4.2 m/s | 1.0 m/s | 1.0 m/s |
| Distance driven | 32.7 m | 26.0 m | 23.7 m |
| Mean error | 2.40 m | 0.96 m | |

**How it was picked.** After the round was decided, from the 133 clips in which R0 first
touches a vehicle ahead with every seed, while R1 touches nothing and stays on the map.
The opposite happens too. Over 19,941 clips and three seeds, the MPC removed 2,107
overlaps and added 274: 4,188 with R0, 2,355 with R1.

**Reading it.** The view turns with the first heading and stays put. Boxes are the logged
vehicles at the logged times and the 5 by 2 m ego. The line is the path of the ego's rear
axle. A red outline marks a vehicle that the ego's box overlaps, as in the score. Other
vehicles follow their recordings and do not react to the ego.

~~~bash
python -m pip install shapely pyproj
python -m round9.animate artifacts/v2/vegas_test artifacts/v2/vegas_scores /path/to/us-nv-las-vegas-strip/9.15.1915/map.gpkg
~~~

It needs the ingested drives and saved replays of round 9.

## Boston start

[GIF](../figures/boston.gif) | [MP4](../figures/boston.mp4) | [Full development results](history57.md)

This clip was selected to illustrate a recovered start. Boston development token
`dfa6f3c41e105d7c`, seed 17, starts with a candidate 10.03 m forward and 0.31 m
to the right of the rear axle. The logged ego moves about 8.36 m from its start.
The round 5.6 base gate stays within 2 m. The round 5.7 probability-weighted
expert crosses that threshold. Mean position errors are 3.078 m and 0.557 m
for this clip. Other vehicles follow recorded tracks and cannot react to the ego.
This selected example cannot establish a population effect or the cause of a start.

### Reading the display

- White marks the logged future and current rear axle. Mint shows the simulated
  weighted policy. The pink outline tracks the base vehicle. At rest the bodies
  and two seconds of observed history overlap almost completely.
- Blue dots show history and the weighted policy's most recent three-second
  plan, including its part beyond the six-second replay horizon. These points
  are forecasts. Only the executed path contributes to replay error.
- Gold indicates the geometric candidate from the last replan. The offset is
  longitudinal, measured from the rear axle to the candidate center, not bumper
  clearance. Candidate identity is held until the next replan. The candidate
  is not guaranteed to be a same-lane leader.
- The first three of twelve gate decisions are active. The gate closes at
  1.5 s. A candidate remains selected until the 3.5 s decision. Gate activation
  and candidate selection are separate signals.
- The four curves are the distilled student's initial forward displacements,
  independent of the weighted expert's updated plans. The lower plot shows
  Euclidean displacement from the initial rear axle, not cumulative path length.
- Solid map lines outline lane polygons. Dashed lines include connector
  centerlines. The fixed camera uses the initial heading, rotated for layout.
  The replay clock advances at 10 Hz. Actor frames follow the controller's
  frame indices. Real log timestamps can differ slightly. Error uses simulation
  positions interpolated at the recorded timestamps, excluding the anchor.

### Reproduce locally

Install the project requirements and the optional video encoder package.
Use the original experiment cache under `artifacts/joint/multicity/` with
`split.json`, `dev/replay.npz` and these files in `neighbors/` for seed 17:

- `dev.npz` from [neighbor_cache](../experiments/neighbor_cache.py)
- `h55_gate.npz`, `h5_fusion_17.pt`, `h54_linear_17.pt`
- `h56_base_17.npz`, `h57_17.pt`, `h57_weighted_17.npz`

See the [experiment guide](experiments.md) for upstream steps. The public demo
can be viewed without the local data. A new CLI run directory alone does not
contain the upstream files.

~~~bash
python -m pip install opencv-python-headless
python visualize.py --map /path/to/boston/map.gpkg --token dfa6f3c41e105d7c --seed 17 --out artifacts/demo
~~~

Choose an empty output directory. Existing boston.gif and boston.mp4 in that
directory will be replaced. The GIF pauses on the final frame. The MP4 uses
MPEG-4 Part 2 at 1280 x 720 and 10 fps. Use a desktop player if browser playback
is unavailable.

The renderer checks the split and clip ordering. The student cache has no token
column, so it checks the ordered parent drives and all recorded local targets.
It replays the weighted model on one clip and checks the saved first plan
(0.1 mm tolerance), all gate decisions and both full-clip mean errors (1 mm
tolerance). A mismatch stops generation. No raw logs, map files or checkpoints
are included in the demo.

