# V4.1 nuScenes camera and LiDAR audit

From the repository root, use Python with NumPy and Pillow. Use a fresh ignored directory for each archive.

~~~powershell
$root = "artifacts/v41-new"
$part = "$env:USERPROFILE/Downloads/v1.0-trainval08_keyframes.tgz"
python v4/stage.py "$env:USERPROFILE/Downloads/v1.0-trainval_meta.tgz" $root
python v4/index.py $part $root
python v4/subset.py $root
python v4/index.py $part $root --example
python v4/audit.py $root
python -m unittest v4.test_geometry
~~~

The first scan indexes seven channels. The second scan reads the same archive and saves only the example with the smallest sample token. The audit requires exact file membership and pairs by sample token. It uses the sensor-to-ego calibration and the ego-to-world pose at each acquisition time. Dynamic objects may move between acquisitions. No point-wise deskew or occlusion filtering is performed.

The private manifest.jsonl is ordered by scene and LiDAR timestamp. Paths are archive member names. Split by scene before sampling clips. Keep nuPlan experiments separate. The example projection uses yellow for near and blue for far points. Only the example images and point cloud were decoded. The audit summary covers part 08 alone.

## V4.2 offline viewer

With the V4.1 files in artifacts/v41, run from the repository root in the NumPy/Pillow environment.

~~~powershell
python -m v4.viewer --scene scene-0821 --count 6
python -m unittest v4.test_geometry v4.test_viewer
Start-Process .\artifacts\v42\v42.html
~~~

Pass --root for a different V4.1 directory and --archive for the matching keyframes archive. Use --out to preserve the default output when changing scenes. The local integration test uses the default directories. The HTML embeds sampled images and point coordinates. Keep it private along with the cache. The first run scans the archive once. Later runs reuse cached members.

The time buttons show elapsed LiDAR time. Frame indices are sampled uniformly, with no interpolation. Select a return on the image or BEV to highlight the same point ID. Esc clears it. Arrows change frames. Coordinates are in the ego frame at the LiDAR timestamp, rounded to centimeters for display. Forward is up and left is left. Color represents horizontal range, saturated at 50 m. Projections use unrounded positions and camera-time poses. Points in the image bounds may still be occluded. The plot does not track objects across frames or estimate a map.

## V4.3 Qwen3-VL pilot

Run python -m v4.prepare_vlm after building V4.2. The private artifacts/v43/v43_pilot.zip contains 36 original images, a task manifest, vlm.py and review.py. Do not publish the bundle, review HTML or raw data. The images are fed separately without overlays, future frames, labels, scene descriptions or point clouds. There is no view fusion or control output.

Unzip in a fresh folder with PyTorch and matching torchvision installed. Run in that folder with access to the model weights. The default downloads Qwen/Qwen3-VL-2B-Instruct when uncached. Use --model with a local weights directory for offline use. Use --device cpu for FP32 CPU inference.

~~~bash
python -m pip install "transformers==4.57.3" pillow
python vlm.py --all-views --check
python vlm.py --limit 1
python vlm.py
python vlm.py --all-views
python review.py
~~~

Open review.html locally. The first inference covers one front image. The second invocation completes six front images. The last covers all cameras, skipping verified outputs. Invalid responses are retained as .invalid and retried on the next invocation. Keep different model versions and devices in separate folders. Do not replace local weights in place. A valid JSON response does not establish accuracy. Mark ambiguous cases separately and compare against independent labels before drawing conclusions. All six timestamps come from one drive.

## V4.3b blind image annotation and paired evaluation

Run from the repository root after V4.3 preparation. The offline form embeds all 36 original JPEGs and no predictions. It binds exports to the task manifest. Use one tab and export backups before moving the file. Do not publish the form, labels or raw predictions.

~~~powershell
python -m v4.v43b build
Start-Process artifacts/v43b/annotate.html
python -m v4.v43b score --labels "$env:USERPROFILE/Downloads/labels.json" --predictions artifacts/v43/pilot/predictions
python -m unittest discover -s v4
~~~

Judge each camera independently before opening review.html. The first six images are front views. Use visible for direct evidence, not_seen for no visible evidence and uncertain for ambiguous cues. An unanswered field stays blank. Vehicle includes parked motor vehicles. Cyclist means a rider on a bicycle. Temporary barriers exclude curbs. Wet road denotes visible surface moisture, not friction. Lens obstruction requires a localized visual cue. Preserve the original blind export when reviewing errors.

The scorer matches token and camera, verifies the full input record and image hash, rejects mixed settings and duplicate successful predictions, and prioritizes a successful retry over an invalid attempt. Use a separate --out directory for each run. Partial exports are supported with --labels. metrics.json records the reference hash and reports by camera, field and pooled field judgments. pairs.csv contains all matched fields for auditing.

- Primary descriptive measure correct_over_known divides correct binary answers by all definite human labels. Abstentions, invalid outputs and missing predictions earn no credit. Read alongside coverage and image counts.
- Coverage is the fraction of definite labels with a binary prediction. Accuracy, precision, recall and F1 on decided pairs exclude model abstentions. Visible is positive. Undefined denominators give null.
- agreement_3way compares the three labels on every answered field with valid output. The free-text evidence is for manual review only.
- A complete run requires 36 valid responses and 252 answered fields, including uncertain judgments. These are correlated observations from one scene. Do not infer cross-scene performance.
