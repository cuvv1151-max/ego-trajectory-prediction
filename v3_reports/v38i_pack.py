"""Package a small Boston inference benchmark, separate from official replays."""
import io
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
from v3_reports import v38_draws as d
from src.models.v2_diffusion import batch, start_noise

r = d.r


def main():
    import sys
    from pathlib import Path
    r.torch.set_num_threads(2)
    city, path = "boston", Path(sys.argv[1])
    r.check_map(path, city)
    _, key = r.audit()
    with ZipFile(r.OUT/"v32_results.zip") as archive:
        model, _ = r.read_model(archive, "attention", 17, key)
    data = r.load(city)
    ctx = d.initial(data)
    active = np.flatnonzero(ctx.state[:, 3].astype(np.float32) >= 2/3)
    ids = np.random.default_rng(3809).choice(active, 128, replace=False)
    sub = d.subset(ctx, ids)
    scene = d.scene_tokens(sub, d.K)
    lights = d.Rows(r.Lights.load(r.signals(city), data), ids)
    routes = r.read_routes(city, data)
    _, index = r.index_for(path, city)
    lanes = d.map_tokens(sub, index, lights, [routes[i] for i in ids], d.M)
    features = dict(ego=scene.ego, times=scene.times, speed=scene.speed, agents=scene.agents,
                    agent_mask=scene.mask, segments=lanes.segments.astype(np.int32),
                    lane_flags=lanes.attributes.astype(np.uint8), pose=sub.history[:, -1])
    inputs = batch(features, np.arange(len(ids)), index, True)
    noise = r.torch.from_numpy(start_noise([(17, int(i), 0) for i in ids], 16))
    ref = model.sample(inputs, noise)
    with np.load(d.OUT/"boston_17.npz") as z:
        np.testing.assert_array_equal(z["ids"], active)
        np.testing.assert_array_equal(z["T"], data["T"])
        err = np.abs(z["draws"][np.searchsorted(active, ids)] - ref.numpy()).max()
        print("V3.8a max absolute difference (m)", err)
        r.require(err < .001, "reference mismatch")
    buf = io.BytesIO()
    r.torch.save(dict(state=model.state_dict(), inputs=inputs, noise=noise, ref=ref), buf)
    target = r.OUT/"v38i_gpu.zip"
    with ZipFile(target.with_suffix(".tmp"), "w", ZIP_DEFLATED) as out:
        out.writestr("batch.pt", buf.getvalue())
        for file in ("v3/temporal.py", "src/models/v2_diffusion.py", "src/models/v2_planner.py",
                     "src/datasets/scene_context.py", "src/features/signals.py", "src/features/hdmap.py"):
            out.write(Path(__file__).resolve().parents[1]/file, file)
        for folder in ("src", "src/models", "src/datasets", "src/features", "v3"):
            out.writestr(folder+"/__init__.py", "")
        out.write(Path(__file__).resolve().parents[1]/"v3_reports/v38i_bench.py", "bench.py")
    target.with_suffix(".tmp").replace(target)
    print(target, target.stat().st_size)


if __name__ == "__main__":
    main()
