**Summary of V5.1-V5.11, negative results and reproduction: [v512.md](v512.md).**

# V5.1 LiDAR odometry

Run from the repository root with NumPy, SciPy, Matplotlib and Pillow. This pilot uses the local nuScenes trainval metadata from V4.1 and LiDAR part 01. The default scene is scene-0001. Files stay under the ignored artifacts/v51 directory.

~~~powershell
python -m unittest v5.test_odometry
python -m v5.prepare
python -m v5.odometry
python -m v5.evaluate
python -m v5.export
python -m v5.verify
~~~

Preparation reads samples and sweeps in the linked LiDAR stream between the first and last keyframes. It checks links and timestamps and stages selected files, with a separate reference pose file. Reusing a scene folder assumes the same archive. Use a fresh --out directory when changing archives, then pass the corresponding scene directory as --root to odometry and evaluation.

Odometry starts from the identity and uses only measured XYZ, timestamps and fixed extrinsics. The first vehicle frame defines the map. X points forward and Y left. A constant-motion guess scales by the actual elapsed time. A robust point-to-plane ICP fit updates a six-degree-of-freedom pose using a local map of up to five anchor scans. This is an independent baseline without loop closure, per-point motion compensation or dynamic-object rejection.

Evaluation checks the exact reference timestamps. ATE is 3D position RMSE after first-pose alignment only. No later pose is used to fit a transformation. RPE uses pairs spanning 1 second within 25 ms. The runtime covers per-scan reading, filtering, registration and map updates, excluding extraction, final export and evaluation. It is an offline measurement. The plotted point cloud is accumulated with estimated poses and filtered by height for visualization. A single scene cannot demonstrate generalization.

## Outputs

Open map.html locally to rotate and zoom the estimated map. Shift-drag pans. Time controls reveal trajectories over the final static point cloud. The preview samples up to 160,000 vertices deterministically. The binary map.ply preserves all voxel-filtered map vertices, in meters. Both files contain private scene data.

The trajectory.csv rows include the estimated and reference XYZ, Euclidean error, solver iterations, inlier search fraction, absolute plane residual median and elapsed milliseconds. Alignment diagnostics are zero on initialization. metrics.json summarizes errors and timing. checks.json includes a scan fingerprint, gap list and map verification. Iteration limit hits indicate the stopping tolerance was not met earlier, and are not independently classified as tracking losses.

# V5.8 Multi-frame vehicle tracking with ego-motion compensation

Design, development results and the frozen decision rules: v5/v58.md. A constant-velocity Kalman tracker runs over the
V4.5 perceived vehicles (three front cameras, 2 Hz keyframes) and is compared with the V4.5 two-keyframe association.
Ego motion comes from the reference poses (arm T) or from LiDAR keyframe odometry with the V5.6 settings and no
reference pose (arm O). Development used part 08; the test block is part 09 without the log shared with part 08.

~~~powershell
python -m unittest discover -s v5
python -m v5.tune58                       # development grid on part 08
python -m v5.eval58 --split dev --arms D,B,T,N
python -m v5.ego58 --split dev
python -m v5.eval58 --split dev --arms T,O --no-forecast --tag _odometry
python -m v5.prepare58                    # part-09 metadata, selection; checks results/v58_freeze.json first
python -m v5.frames58 extract
python -m v5.frames58 project
python -m v4.yolo44c --root artifacts/v58/test
python -m v5.frames58 objects
python -m v5.ego58 --split test
python -m v5.eval58 --split test          # the three pre-registered decisions
~~~

Results go to results/v58_*; figures and all frames, scans and perception outputs stay under the ignored
artifacts/v58 directory. Annotations and reference poses are read only for scoring and for putting every arm's output
in one frame; arm O never reads a reference pose for its tracking.

# V5.9-5.11 Keyframe odometry: failure check and vehicle removal

Design, development results (including amendment A1, a heading retry after a flagged pair) and the frozen decision
rules: v5/v59.md. Arms I (V5.8 odometry), F (inlier-fraction failure check with heading retry), A (F without all
detected vehicle points) and M (F without the points of vehicles tracked as moving). Development: part 08; test:
part 05.

~~~powershell
python -m unittest discover -s v5
python -m v5.points59 --split dev
python -m v5.odom59 --split dev --sweep
python -m v5.eval59 --split dev --sweep
python -m v5.odom59 --split dev
python -m v5.eval59 --split dev
python -m v5.prepare59                    # part-05 metadata and selection; checks results/v59_freeze.json first
python -m v5.frames59 extract
python -m v5.frames59 project
python -m v4.yolo44c --root artifacts/v59/test
python -m v5.frames59 objects
python -m v5.points59 --split test
python -m v5.odom59 --split test
python -m v5.eval59 --split test          # the three pre-registered decisions
~~~

# V5.12 Summary

~~~powershell
python -m v5.plot512        # figures/v5_*.png and results/v512_summary.csv from the committed results only
~~~

# V5.13 "Not moving" registration failures: motion prior and 20 Hz tracking

Design, diagnosis, development results and frozen decision rules: v5/v513.md. LiDAR archives and metadata only.
Development: parts 08 and 05; test: parts 06 and 03.

~~~powershell
python -m v5.scans513 --split dev
python -m v5.odom513 --sweep
python -m v5.eval513 --sweep
python -m v5.odom513 --split dev08
python -m v5.odom513 --split dev
python -m v5.eval513 --split dev
python -m v5.scans513 --split test        # checks results/v513_freeze.json first
python -m v5.odom513 --split test
python -m v5.eval513 --split test         # the three pre-registered decisions
~~~

# V5.14 Choosing registrations by elevated-point overlap (last LiDAR-odometry round)

Design, development, frozen rules and test report: v5/v514.md. LiDAR archives and metadata only.
Development: parts 05, 03 and 06; test: parts 02, 04 and 07 (191 scenes). Both decisions hold: gross failures
fall from 16 to 5 with keyframes only (K) and to 3 with the 20 Hz sweeps (V), with none added.

~~~powershell
python -m v5.scans514 --archives E:\nuscene    # checks results/v514_freeze.json first
python -m v5.odom514 --split test
python -m v5.eval514 --split test              # the two pre-registered decisions
python -m v5.odom514 --split dev
python -m v5.eval514 --split dev
python -m v5.plot514                           # figures/v5_odometry.png, from the committed results
~~~
