"""G in closed loop with the C++ planner inside (deploy/plan.md).

    python -m deploy.replay MAP_BOSTON MAP_SINGAPORE [JOBS]

Every replay is experiments/v2_p5.py replay in a process of its own; only the diffusion model that it loads is the C++
planner instead of PyTorch. Finished replays in artifacts/deploy/replays are kept.
"""
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from deploy.graph import FOLDER, SEEDS, model_file

THREADS = 2  # for every replay, whatever the number of jobs


def output(city, seed):
    return FOLDER/f"replays/{city}_{seed}.npz"


def one(map_path, city, seed):
    from deploy.native import Planner, install
    from experiments import v2_p5
    from src.simulation import v2_policy
    path = output(city, seed)
    part = path.with_name(f"{path.stem}.part.npz")
    planner = Planner(model_file(seed), THREADS)
    install()
    v2_policy.load_model = lambda _: (planner, dict(seed=seed, variant="route"))  # this process does nothing else
    v2_p5.output = lambda *_: part
    v2_p5.replay(map_path, city, [seed], THREADS)
    part.replace(path)


def main(boston, singapore, jobs=4):
    maps = dict(boston=boston, singapore=singapore)
    todo = [(maps[city], city, seed) for city in ("singapore", "boston") for seed in SEEDS  # the longest first
            if not output(city, seed).exists()]
    FOLDER.joinpath("replays").mkdir(parents=True, exist_ok=True)
    print(len(todo), "replays to run,", jobs, "at a time", flush=True)
    with ProcessPoolExecutor(jobs) as pool:
        for future in as_completed([pool.submit(one, *task) for task in todo]):
            future.result()


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]), *(int(a) for a in sys.argv[3:]))
