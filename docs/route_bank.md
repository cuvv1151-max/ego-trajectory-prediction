# Directed lane proposals for turns

Keep the student as reference and advance Map-8 for low-speed correction. Map-8 reduced the three-second turn miss rate from 43.18% to 21.21%. At eight candidates it beat the circular-arc control by 9.47 percentage points (paired 95% interval 3.85 to 16.50 points). Its final blended turn ADE was essentially unchanged and false departures increased.

## Open-loop development results

Boston development has 1,683 scenes across 30 drives, including 88 turns with at least 30 degrees net heading change by 3 s. A miss means all candidate endpoints are over 2 m from the recorded endpoint. Minima are retrospective coverage diagnostics. The deployed predictor cannot use these minima to select a route.

| Bank | Overall minADE | Turn minADE | Turn minFDE | Turn miss | Turn blended ADE |
|---|---:|---:|---:|---:|---:|
| Student 4 | .28476 | .87097 | 2.25791 | 43.18% | 1.18467 |
| Arc 4 | .38288 | .88959 | 2.16708 | 45.45% | 1.19594 |
| Map 4 | .36671 | .85060 | 1.92105 | 34.47% | 1.19596 |
| Arc 8 | .26655 | .70199 | 1.65286 | 30.68% | 1.18893 |
| Map 8 | .25283 | .68553 | 1.44261 | 21.21% | 1.18871 |
| Map 8 + intent | .25283 | .68553 | 1.44261 | 21.21% | 1.18560 |

The four-slot replacements lose overall coverage. Expanding to eight preserves all original modes. At matched K=8 the turn minADE difference was -1.65 cm (-6.34 to +3.14 cm). The clearest map gain is endpoint coverage. The fixed bonus for originals guarantees that no proposal can outrank its parent before intent adjustment. Turn Top-1 ADE stays 1.25037 m for Map-8 by construction.

![Best and worst matched endpoint effects at seed 17](../figures/route_bank.png)

At seed 17, 197afb93c76e gains 3.46 m in minimum endpoint error. A green branch follows the recorded left turn but the orange blend goes right. In ad8f6d6bbebe a purple arc covers the left turn and the green proposals bend right. The minimum endpoint error worsens by 5.16 m. These selected extremes do not identify whether lane matching, successor choice or the recorded maneuver explains the failure. The [turn table](../results/route_turns.csv) averages seeds.

## Six-second replay

Only the eight-slot expansions and cached student were compared in nonreactive replay. Rebuild candidates at each of 12 decisions. Distances are metres.

| Bank | Mean | Turn mean | Slowing | Overlap | Off map | False departure |
|---|---:|---:|---:|---:|---:|---:|
| Student 4 | 1.72005 | 4.71106 | 2.69631 | 5.33% | 5.35% | 10.27% |
| Arc 8 | 1.73895 | 4.88493 | 2.71413 | 5.41% | 5.33% | 11.02% |
| Map 8 | 1.70172 | 4.48854 | 2.64477 | 5.11% | 3.47% | 11.02% |
| Map 8 + intent | 1.70088 | 4.49390 | 2.61961 | 5.11% | 3.55% | 10.92% |

Map-8 minus student was -22.25 cm on turns (-38.00 to -4.86 cm) and -1.83 cm overall (-3.55 to -0.08 cm). The false departure rate rose 0.75 points (+0.17 to +1.51). Intent changed overall error versus Map-8 by -0.08 cm (-0.46 to +0.29 cm). Average seeds 17, 37 and 73 before 5,000 paired bootstrap resamples of whole drives. Intervals are exploratory. No previous test logs were used. Next compare an unchanged low-speed student fallback in both expansions to separate the effect of arc fallback from lane proposals.

## Reproduction and assumptions

Use the [Boston caches](neighbors.md) and the balanced sampling checkpoints from [intent balancing](intent_balance.md). No new training. Both controls share the map-aware student. Arc expansion uses no additional map lookup for geometry. Sort original modes by log probability. Each supplies cumulative predicted path length. Arc curvature approximates the leading mode with offsets 0, +0.045, -0.045 and 0 per metre. Map expansion projects the current pose onto a matched centerline, follows directed successors without cycles up to 12 segments and 16 complete paths, then keeps up to four distinct routes ordered by agreement with the leading forecast. Require endpoint separation over 1 m at a common progress distance. Reuse routes cyclically for remaining speed profiles. Preserve the initial world offset and taper it over 12 m. Use arc fallback if no valid path or leading progress below 2 m. Of 88 turns, 84 to 86 used map geometry and 29 to 31 had multiple distinct routes. Candidate counts refer to slots and do not guarantee unique trajectories.

Four-slot controls retain two original modes plus two proposals. Eight slots retain all four plus four proposals. Each proposal inherits its parent score minus log(3) and mean deviation divided by 2 m. Map-8 + intent adds the previous six-way ego classifier probability to each corresponding logit. It changes scores only. Labels and future positions enter evaluation only.

[Scores](../results/route_scores.csv) | [Contrasts](../results/route_pairs.csv) | [Coverage](../results/route_coverage.csv)

Set BOS to the Boston GeoPackage in Bash. Append --resume only after an interruption with identical code and caches.

~~~bash
set -e
for seed in 17 37 73
do
    python -m experiments.route_bank "$BOS" "$seed"
done
python -m experiments.route_report
cp artifacts/joint/route_*.csv results/
python -m experiments.plot_route_bank
python -m unittest discover -s tests
~~~
