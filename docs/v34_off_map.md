# V3.3b closed-loop evaluation and V3.4 off-map diagnosis

Keep G frozen. Attention is a development candidate. Its Boston off-map rate
rose for every seed against Flat. The two-city averages alone cannot justify
a replacement. No Las Vegas data or Round 9 source changes enter this study.

## Six-second non-reactive H2 replay

[Runs](../results/v33_closed.csv) and [paired comparisons](../results/v33_paired.csv).
Each model uses the same low-speed fallback, 16-draw medoid and H2 executor.
Boston has 1,683 clips from 30 drives and Singapore has 8,075 from 100 drives.
Three variants and seeds 17, 37 and 73 give 87,822 evaluations of 9,758 clips.
Overlap is a replay proxy. Off-map means the ego reference point fell outside
the evaluated polygon union at least once after the initial frame.

| City | Model | Mean error (m) | Overlap (%) | Off-map (%) |
|---|---|---:|---:|---:|
| Boston | Flat | 1.5520 | 3.624 | 1.287 |
| Boston | Mean | 1.5096 | 3.605 | 1.367 |
| Boston | Attention | 1.4949 | 3.268 | 1.604 |
| Singapore | Flat | 1.7720 | 1.540 | 3.096 |
| Singapore | Mean | 1.7270 | 1.498 | 2.696 |
| Singapore | Attention | 1.7096 | 1.486 | 2.526 |

Differences below subtract the reference from Attention. Average matched seeds
within clip, then bootstrap whole drives 5,000 times with seed 20261212.
Intervals are exploratory 95% percentiles, conditional on these seeds, with
no adjustment for multiple comparisons.

| City | Reference | Error change in cm [interval] | Off-map change in percentage points [interval] |
|---|---|---:|---:|
| Boston | Flat | -5.71 [-8.54, -2.76] | +0.317 [+0.037, +0.586] |
| Boston | Mean | -1.47 [-3.14, +0.14] | +0.238 [0.000, +0.494] |
| Singapore | Flat | -6.24 [-7.56, -4.96] | -0.570 [-0.761, -0.382] |
| Singapore | Mean | -1.74 [-3.20, -0.33] | -0.169 [-0.397, +0.041] |

Mean accounts for much of the gain over Flat. Boston's incremental error
benefit over Mean is uncertain. Singapore seed 37 has higher off-map than Flat
despite the pooled reduction. Hold departure changes versus Flat were 0 and
+0.028 percentage points respectively. These contrasts do not test R1 safety gates.

## V3.4 paired diagnosis

[Subgroups](../results/v34_off_map.csv) and [repeat cases](../results/v34_cases.csv).
Added and removed count matched clip-seed transitions from inside to outside
and vice versa. Repeat counts require at least two seeds in the same direction.
Clip indices are zero-based within city in the verified replay order. Drive
indices are zero-based in sorted unique parent order. Groups can overlap.

- Boston had 39 additions and 23 removals. Initial speed at least 2/3 m/s
  accounts for 38 and 21 respectively. This label describes only the first
  planning step. Branches can switch later. Removing any one drive leaves a
  net increase of 0.264 to 0.392 percentage points.
- Boston's 173 turns contributed 21 additions and 15 removals. The remaining
  1,510 clips contributed 18 and 8. The turn interval spans zero. Eight clips
  across seven drives repeatedly regressed, four in each group. Clip 1065
  improved for all seeds. Inspect 657 and 691 first as a same-drive pair.
- Singapore had 236 additions and 374 removals. Turns accounted for 120 of
  138 net removals. A global turn penalty risks losing this benefit.
- All logged future reference points passed the same polygon check. That
  does not exclude local boundary errors around the simulated path. A turn
  means absolute wrapped logged heading change of at least 30 degrees over
  six seconds. Future poses are diagnostic labels only.

## Next test

Capture all 16 draws, the selected plan and executed trace at the first
departure for repeat cases and matched improvements. Check whether a feasible
alternative existed and whether H2 diverged from the selected plan. Test an
inference-only map reranker on identical draws if selection is implicated.
Otherwise inspect route generation or tracking first. Keep both cities,
the three seeds and the reference controllers fixed. Report false starts,
overlap, off-map, progress and latency alongside error. Cached replay duration
is unsuitable for inference benchmarks. No new planner was evaluated here.

## Reproduction

Use the V3.3 inputs and maps from the development cache. Replace BOSTON_MAP
and SINGAPORE_MAP with the corresponding GeoPackage paths.

~~~sh
python -m v3.replay boston BOSTON_MAP
python -m v3.replay singapore SINGAPORE_MAP
python -m v3.status --export
python -m v3_reports.v33_paired
python -m v3_reports.v34_diagnose BOSTON_MAP SINGAPORE_MAP
python -m unittest discover -s tests -p "test_v3*.py"
~~~
