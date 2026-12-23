"""The C++ planner (deploy/cpp) from Python: build it, call it, and put it in place of the PyTorch model in a replay.

    python -m deploy.native     # builds artifacts/deploy/build

The build needs a C++17 compiler only: CXX, g++ or clang++ where there is one, and otherwise the clang that comes with
the ziglang package. The variable EGO_PLANNER_BUILD names a finished build to use instead, such as CMake's. ONNX
Runtime is the library inside the installed onnxruntime package, opened by path.
"""
import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from src.models.v2_diffusion import start_noise

CPP = Path(__file__).resolve().parent/"cpp"
BUILD = Path(__file__).resolve().parents[1]/"artifacts/deploy/build"
WINDOWS = os.name == "nt"
LIBRARY = "ego_planner.dll" if WINDOWS else "libego_planner.so"
PROGRAM = "ego_planner.exe" if WINDOWS else "ego_planner"


def runtime():
    """The ONNX Runtime library of the installed Python package."""
    import onnxruntime
    name = "onnxruntime.dll" if WINDOWS else "libonnxruntime.*"
    return next((Path(onnxruntime.__file__).parent/"capi").glob(name))


def compiler():
    """The command that compiles C++."""
    found = os.environ.get("CXX") or (None if WINDOWS else shutil.which("g++") or shutil.which("clang++"))
    zig = [sys.executable, "-m", "ziglang", "c++", *(["-target", "x86_64-windows-gnu"] if WINDOWS else [])]
    return [found] if found else zig


def build(folder=BUILD):
    """Compile the library and the program unless they already come from these sources. Returns the folder."""
    if os.environ.get("EGO_PLANNER_BUILD"):
        return Path(os.environ["EGO_PLANNER_BUILD"])
    folder = Path(folder)
    command = [*compiler(), "-std=c++17", "-O3", f"-I{CPP/'third_party/onnxruntime'}"]
    sources = sorted([*CPP.glob("*.cpp"), *CPP.glob("*.hpp")])
    texts = [p.read_text(encoding="utf-8") for p in sources]
    stamp = hashlib.sha256("\0".join([*command, *texts]).encode()).hexdigest()
    done = folder/"stamp.txt"
    if not (done.exists() and done.read_text() == stamp):
        folder.mkdir(parents=True, exist_ok=True)
        shared, link = (["-shared"], []) if WINDOWS else (["-shared", "-fPIC"], ["-ldl"])
        for out, main, extra in ((LIBRARY, "c_api.cpp", shared), (PROGRAM, "main.cpp", [])):
            subprocess.run([*command, *extra, str(CPP/"planner.cpp"), str(CPP/main), "-o", str(folder/out), *link],
                           check=True)
        done.write_text(stamp)
    return folder


class _Scene(ctypes.Structure):
    _fields_ = [("ego", ctypes.c_void_p), ("times", ctypes.c_void_p), ("speed", ctypes.c_float),
                ("vehicles", ctypes.c_void_p), ("vehicle_used", ctypes.c_void_p), ("vehicle_slots", ctypes.c_int),
                ("segments", ctypes.c_void_p), ("flags", ctypes.c_void_p), ("lane_slots", ctypes.c_int),
                ("pose", ctypes.c_void_p)]


class _Segments(ctypes.Structure):
    _fields_ = [("points", ctypes.c_void_p), ("heading", ctypes.c_void_p), ("rows", ctypes.c_int64)]


TYPES = dict(ego=np.float32, times=np.float32, speed=np.float32, agents=np.float32, agent_mask=np.uint8,
             segments=np.int32, lane_flags=np.uint8, pose=np.float64)


def arrays(samples):
    """The planner's inputs from scene samples (src/datasets/v2_samples.py), in the types that C++ reads."""
    return {name: np.ascontiguousarray(samples[name], kind) for name, kind in TYPES.items()}


class Planner:
    """One ONNX model behind the C++ library. Calls take scene samples in the format of src/datasets/v2_samples.py."""

    def __init__(self, model, threads, folder=None):
        self.library = library = ctypes.CDLL(str(Path(folder or build()).resolve()/LIBRARY))
        library.ego_planner_open.restype = ctypes.c_void_p
        library.ego_planner_open.argtypes = [*[ctypes.c_char_p]*2, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        library.ego_planner_samples.argtypes = library.ego_planner_close.argtypes = [ctypes.c_void_p]
        library.ego_planner_plan.argtypes = [*[ctypes.c_void_p]*5, ctypes.c_char_p, ctypes.c_int]
        self.error, self.handle = ctypes.create_string_buffer(1024), None
        self.handle = library.ego_planner_open(str(runtime()).encode(), str(Path(model).resolve()).encode(), threads,
                                               self.error, len(self.error))
        if not self.handle:
            raise RuntimeError(self.error.value.decode(errors="replace"))
        self.samples = library.ego_planner_samples(self.handle)

    def close(self):
        if self.handle:
            self.library.ego_planner_close(self.handle)
            self.handle = None

    __del__ = close

    def plan(self, a, i, table, noise):
        """All plans (samples, 6, 2) of row i of arrays(samples), and the index of the medoid."""
        at = lambda x, row=None: x.ctypes.data + (0 if row is None else row*x.strides[0])
        scene = _Scene(at(a["ego"], i), at(a["times"], i), float(a["speed"][i]), at(a["agents"], i),
                       at(a["agent_mask"], i), a["agent_mask"].shape[1], at(a["segments"], i), at(a["lane_flags"], i),
                       a["segments"].shape[1], at(a["pose"], i))
        points, heading = (np.ascontiguousarray(x, np.float64) for x in (table.points, table.heading))
        noise = np.ascontiguousarray(noise, np.float32)
        assert noise.shape == (self.samples, 6, 2)
        plans = np.empty((self.samples, 6, 2), np.float32)
        best = self.library.ego_planner_plan(self.handle, ctypes.byref(scene),
                                             ctypes.byref(_Segments(at(points), at(heading), len(points))),
                                             at(noise), at(plans), self.error, len(self.error))
        if best < 0:
            raise RuntimeError(self.error.value.decode(errors="replace"))
        return plans, best

    def rows(self, samples, table, keys):
        """The chosen plan of every row (n, 6, 2), from the starting noise of its key."""
        a, out = arrays(samples), np.empty((len(keys), 6, 2), np.float32)
        for i, noise in enumerate(start_noise(keys, self.samples) if len(keys) else ()):
            plans, best = self.plan(a, i, table, noise)
            out[i] = plans[best]
        return out


def install():
    """Let src/simulation/v2_lazy.py LazyHybrid take a Planner where it takes the PyTorch model.

    LazyHybrid calls sample_rows for all plans and then chooses. For a Planner, which has already chosen, the
    replacement returns that one plan. Every other model goes to the original function."""
    from src.simulation import v2_lazy
    original = v2_lazy.sample_rows
    if getattr(original, "native", False):
        return

    def sample_rows(model, samples, table, route, keys, count, size=512):
        if not isinstance(model, Planner):
            return original(model, samples, table, route, keys, count, size)
        assert route and count == model.samples
        return model.rows(samples, table, keys)[:, None]
    sample_rows.native = True
    v2_lazy.sample_rows = sample_rows


def write_scenes(folder, samples, table, keys, count):
    """The input folder of the ego_planner program."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, value in dict(arrays(samples), points=np.asarray(table.points, np.float64),
                            heading=np.asarray(table.heading, np.float64), noise=start_noise(keys, count)).items():
        np.save(folder/f"{name}.npy", value)


if __name__ == "__main__":
    print("built", build(), "with", " ".join(compiler()))
