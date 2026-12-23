# The diffusion planner outside Python

G's diffusion planner as an ONNX graph, a C++17 library and program around ONNX Runtime, and a Docker image without Python. The questions, measurements and pass rules were written before the formal run: [plan](plan.md), [report](report.md) (both in Chinese).

On a laptop CPU with two threads, a plan takes 8.8 ms instead of PyTorch's 18.0 ms. Over 6,000 scenes the plans differ by at most 0.061 mm, and no closed-loop outcome changes on 9,758 clips and three seeds. The registered speed rule, at most half of PyTorch's time in each of five rounds, was missed in one round (0.525).

| File | Content |
|---|---|
| `graph.py` | Exports the PyTorch planner twice: as it stands, and rewritten for one scene without masks (767 instead of 2,096 operations) |
| `cpp/` | The planner in C++: slot trimming, lane geometry, inference and choice of the plan; a command-line program; a C interface; `ctest` checks; the Dockerfile |
| `native.py` | Builds and calls the C++ planner from Python, and puts it in place of the PyTorch model in a closed-loop replay |
| `check.py`, `replay.py`, `report.py`, `run.py` | The measurements of the plan, the replays, the pass rules, and all of it in one command |
| `container.py` | Compares the Docker image with PyTorch |

## Use

~~~bash
pip install -r requirements.txt -r deploy/requirements.txt
python -m unittest discover -s deploy -t .     # small random models; needs neither data nor weights

python -m deploy.graph                         # artifacts/deploy/planner_{17,37,73}.onnx from G's weights
python -m deploy.run MAP_BOSTON MAP_SINGAPORE  # every measurement of the plan
~~~

The C++ part needs no Python. CMake builds it, and the ONNX Runtime library is opened by path at run time:

~~~bash
cmake -S deploy/cpp -B build && cmake --build build --config Release && ctest --test-dir build -C Release
build/ego_planner --runtime libonnxruntime.so --model planner.onnx --scenes FOLDER --out FOLDER --threads 2 --rounds 3

docker build -t ego-planner deploy/cpp
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/work:/work" ego-planner \
  --model /work/planner.onnx --scenes /work/scenes --out /work/out
~~~

`native.write_scenes` writes the scene folder. The program saves all sixteen plans and the chosen one of every scene, and prints its load time and latency percentiles.

`cpp/third_party/onnxruntime` holds the C and C++ headers of ONNX Runtime 1.32.0 (MIT licence).
