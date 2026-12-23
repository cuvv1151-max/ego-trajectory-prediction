"""Does the planner in its container give PyTorch's plans? (deploy/plan.md, E4)

    docker build -t ego-planner deploy/cpp
    python -m deploy.container ego-planner     # prints one line of JSON

The weights of G are not in the repository. The model here is G's network with random weights, planning random scenes.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SCENES = 200


def random_planner(seed=0):
    """G's network without training. Layers that start at zero get weights too, so that every path counts."""
    import torch
    from src.models.v2_diffusion import DiffusionPlanner
    from tests.test_v2_planner import synthetic
    torch.manual_seed(seed)
    model = DiffusionPlanner().eval()
    for parameter in model.parameters():
        if not parameter.any():
            torch.nn.init.normal_(parameter, std=.02)
    samples, table = synthetic(SCENES, 48, 176, 400, seed)
    model.set_scale(samples["target"])
    return model, samples, table


def main(image):
    from deploy.graph import SAMPLES, export
    from deploy.native import write_scenes
    from src.models.v2_diffusion import choose, sample_rows
    model, samples, table = random_planner()
    keys = [(0, i, 0) for i in range(SCENES)]
    expected = sample_rows(model, samples, table, True, keys, SAMPLES, 1)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp).resolve()
        export(model, folder/"planner.onnx")
        write_scenes(folder/"scenes", samples, table, keys, SAMPLES)
        user = ["--user", f"{os.getuid()}:{os.getgid()}"] if hasattr(os, "getuid") else []  # who then owns the plans
        run = subprocess.run(["docker", "run", "--rm", *user, "-v", f"{folder}:/work", image, "--model",
                              "/work/planner.onnx", "--scenes", "/work/scenes", "--out", "/work/out", "--threads", "2",
                              "--rounds", "3"], check=True, capture_output=True, text=True)
        plans, chosen = np.load(folder/"out/plans.npy"), np.load(folder/"out/chosen.npy")
    size = subprocess.run(["docker", "image", "inspect", "--format", "{{.Size}}", image], check=True,
                          capture_output=True, text=True).stdout
    python = subprocess.run(["docker", "run", "--rm", "--entrypoint", "sh", image, "-c",
                             "command -v python3 || command -v python || echo none"], check=True, capture_output=True,
                            text=True).stdout.strip()
    gap, choice = np.abs(plans - expected).max(), np.abs(chosen - choose(expected)).max((1, 2))
    record = dict(image_mb=round(int(size)/1e6, 1), python=python, scenes=SCENES, max_gap_m=float(f"{gap:.3g}"),
                  other_choice=int((choice > .001).sum()), program=json.loads(run.stdout))
    print(json.dumps(record))
    if python != "none" or gap > .001 or record["other_choice"]:
        raise SystemExit("E4 does not hold")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
