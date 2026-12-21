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
