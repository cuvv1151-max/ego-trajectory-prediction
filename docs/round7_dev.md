# Round 7 development

This page records development for the [round 7 plan](round7_plan.md). The round 7 test drives and the untouched remainder have not been read.

## 7a: MPC implementation

The executor lives in `src/models/mpc.py`. A new replay loop, `src/simulation/executor.py`, accepts any executor. The round 6 replay code is untouched, so the earlier locks stay valid.

- **Equivalence.**
  - The pursuit executor reproduces the existing replay bit for bit, on synthetic scenes and on 400 real clips.
  - An MPC whose only candidate is the zero offset also reproduces it exactly.
- **Drivable area.** The union of lane, connector and intersection polygons is rasterized once per map at 0.5 m cells, with pixel centres on the grid. The Boston map has polygons with holes; each covers its exterior minus its holes, as in the metric, and a hole never removes area covered by another polygon. The first Boston grid run stopped at the earlier no-holes check, before any replay. Cell-level errors at polygon edges only affect the cost. The map-departure metric still uses the exact polygon test. On a small test map with a long perimeter, the raster agreed with the exact test on 99.3% of random points at 0.25 m cells.
- **Other vehicles.** A vehicle is checked only if it could reach the ego vehicle within 3 s. The bound uses both speeds, the ego vehicle's 2.5 m/s² acceleration limit, both rectangles and the margin. No vehicle that could touch the ego vehicle is skipped.
- **Ties** go to the unmodified pursuit command.
- **Speed.** On 400 clips with the calibrated switch and two CPU threads, one replay took 6 to 7 s with the pursuit tracker and 13 to 14 s with the MPC. For timing and the code path, the MPC ran on 400 clips of the round 6b Singapore test cache. Their outcomes were not computed or used for any decision.

## Scale check behind Amendment 1

Each synthetic scene is a straight 12 m wide road with one stopped vehicle ahead. The planner keeps driving at the initial speed, so the pursuit tracker hits the vehicle in every scene. Each cell gives the share of three episodes, with slightly different gaps, in which the MPC still touched the vehicle. The settings were w_m = 10, m = 0 and the registered 0.9 discount.

| Contact weight w_c | 5 m/s, 25 m | 10 m/s, 40 m | 10 m/s, 60 m | 15 m/s, 80 m |
|---:|---:|---:|---:|---:|
| 10 | 1.00 | 1.00 | 1.00 | 1.00 |
| 100 | 0 | 0 | 0 | 1.00 |
| 1000 | 0 | 0 | 0 | 0 |

w_c = 10 cannot stop for a stopped vehicle at urban speeds. [Amendment 1](round7_plan.md#amendments) therefore replaced the grid's contact weights {10, 100} with {100, 1000}. It was recorded before any MPC replay on real development data.

## Running the 7a grid

For each city and seed, `dev` replays R0 and the eight configurations on every development clip. It never overwrites an output. The R0 replay is also compared with the round 6.5 calibrated replay; they should match exactly.

~~~text
python -m experiments.round7_mpc dev BOSTON_MAP boston SEED
python -m experiments.round7_mpc dev SINGAPORE_MAP singapore SEED
python -m experiments.round7_mpc report boston
python -m experiments.round7_mpc report singapore
python -m experiments.round7_mpc choose
~~~

`choose` applies the plan's rule to both cities. It writes `results/round7_executor.json`, which names the configuration that goes forward, or the pursuit tracker if none qualifies.
