# Frozen temporal models on Pittsburgh

The full temporal model reduces Pittsburgh ADE from 0.8287 to 0.7604 m compared with Motion. All 40 held-out drives improve. Only 0.0045 m separates the full model from its architecture-matched control. Extra tracks consistently hurt starts across the three seeds. Keep Motion as the reference and retain both temporal variants for evaluation.

## Protocol

The models trained on 20,468 nuScenes windows in 680 scenes. Model weights and training normalizers were fixed before reading Pittsburgh labels. The 5,088 nuScenes validation windows and 9,258 Mini external windows were previously examined. Pittsburgh is a custom holdout from the nuPlan v1.1 training split. It is neither an official test score nor a new city for the project.

Group database names by removing the two trailing numeric offsets. Of 204 Pittsburgh parent drives, exclude the three already represented in any Mini partition (18 databases). Sort the remaining drives by SHA-256 of the UTF-8 string `pittsburgh-v1:` followed by the parent ID. Take the first 40 drives (321 databases) and reserve 161 drives (1,221 databases) for future work. The split manifest is written before extraction. Selected databases pass ZIP CRC during reading. The rest of the archive was not extracted or integrity-tested. No parent, scene or current-frame token overlaps Mini.

Within each scene, sample nearest frames on a 0.5 s grid and discard windows with intervals outside 0.35 to 0.65 s. The 109,682 overlapping windows cover 3,875 scenes. Five poses predict six future positions. The original constant-velocity baseline uses the recorded forecast intervals. Both variants retain the same 21 candidate-aware inputs. Four tokens use the first four ego positions relative to the fifth pose and corresponding interval lengths. Tracks are chosen at the current frame within 40 m. Per-vehicle positions and changes are encoded before masked mean pooling at each interval. A one-layer, four-head Transformer reads four time tokens plus a query derived from the original features. The matched control zeroes the additional tracks during both training and inference. It still sees the original candidate.

## Pittsburgh results in metres

| Model | ADE | FDE | Deceleration ADE | Start ADE | Hold ADE |
|---|---:|---:|---:|---:|---:|
| Motion | 0.8287 | 1.9455 | 0.9282 | 1.8315 | 0.2940 |
| Single | 0.8463 | 1.9794 | 0.9274 | 1.7850 | 0.3322 |
| Mean 5 | 0.7993 | 1.8777 | 0.9676 | 1.7071 | 0.3243 |
| Attention 5 | 0.8049 | 1.8911 | 0.9646 | 1.6815 | 0.3112 |
| Temporal masked | 0.7649 | 1.8085 | 0.8983 | 1.5413 | 0.2815 |
| Temporal full | 0.7604 | 1.7941 | 0.8996 | 1.5828 | 0.2642 |

Deceleration requires a forward candidate and a speed drop over 1 m/s by the final interval (6,465 windows). Start and hold require initial speed below 0.5 m/s and peak future displacement at least 2 m or at most 0.5 m respectively (4,170 and 24,706 windows). These labels are used only for evaluation.

Paired differences use window-weighted error averaged across seeds 17, 37 and 73, resampling whole drives 5,000 times with replacement (seed 20261212). The 95% percentile intervals condition on these checkpoints. They do not capture retraining uncertainty. Full minus masked ADE is -0.0045 m overall [-0.0066, -0.0024], +0.0013 m during deceleration [-0.0030, +0.0054] and +0.0415 m at starts [+0.0358, +0.0470]. Overall differences by seed are -0.0186, +0.0070 and -0.0019 m. Only two drives improve at starts. The lower hold error may indicate a tendency to predict less movement. Check signed longitudinal errors before interpreting it as a behavioral mechanism.

On nuScenes, full versus Motion improves ADE from 0.8079 to 0.7709 m but worsens deceleration from 0.8517 to 0.8895 m. Mini shows a similar tradeoff (overall 0.5515 to 0.5291 m, deceleration 0.7233 to 0.7638 m). Use separate development drives for the next iteration and keep a fresh evaluation partition before tuning.

## Reproduction

Use Python 3.11+ with SQLite deserialize support, the project requirements and PyTorch. Follow the base README to train Motion and extract Mini first. The local reference used CPU, batch 256 and 30 epochs. All checkpoints and caches stay under artifacts.

~~~bash
python -m experiments.prepare_topk /path/to/v1.0-trainval
python -m experiments.train_topk --device cpu --out artifacts/cpu256
python -m experiments.train_topk --temporal --device cpu
python -m experiments.transfer_topk build artifacts /path/to/data/cache/mini
python -m experiments.pittsburgh /path/to/nuplan-v1.1_train_pittsburgh.zip artifacts/target.npz artifacts
python -m experiments.evaluate_temporal artifacts artifacts
python -m unittest discover -s tests
~~~

The second evaluation argument locates the original Motion checkpoints and Mini target cache. The evaluation writes two CSV files in the first directory. [Scores by seed](../results/temporal_scores.csv) and [paired intervals](../results/temporal_paired.csv).
