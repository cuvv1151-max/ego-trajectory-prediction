"""FP32 diffusion benchmark including host transfers. Does not write replay files."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter
import torch
from v3.temporal import TemporalDiffusion


def picks(x):
    return torch.linalg.norm(x[:, :, None]-x[:, None], dim=-1).mean(-1).sum(2).argmin(1)


def measure(data, device, repeats):
    model = TemporalDiffusion("attention")
    model.load_state_dict(data["state"])
    model.eval().to(device)

    def sample():
        batch = {k: v.to(device) for k, v in data["inputs"].items()}
        return model.sample(batch, data["noise"].to(device)).cpu()

    sample()
    seconds = []
    for _ in range(repeats):
        start = perf_counter()
        out = sample()
        seconds.append(perf_counter() - start)
    ref = data["ref"]
    if out.shape != ref.shape or not torch.isfinite(out).all():
        raise ValueError("Invalid predictions")
    result = dict(device=device, shape=list(out.shape), median_ms=1000*median(seconds),
                  max_abs_m=(ref-out).abs().max().item(),
                  changed_medoid=int((picks(out) != picks(ref)).sum()),
                  mean_point_m=torch.linalg.norm(ref-out, dim=-1).mean().item())
    print(json.dumps(result), flush=True)
    return median(seconds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda", "xpu"], default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    torch.set_num_threads(2)
    print("torch", torch.__version__)
    if args.device != "cpu":
        backend = getattr(torch, args.device, None)
        if not backend or not backend.is_available():
            parser.error(args.device + " unavailable")
        print(backend.get_device_name(0))
    data = torch.load(Path(__file__).with_name("batch.pt"), map_location="cpu", weights_only=True)
    cpu = measure(data, "cpu", args.repeats)
    if args.device != "cpu":
        gpu = measure(data, args.device, args.repeats)
        print("Diffusion-only speedup vs same-host 2-thread CPU", round(cpu/gpu, 3))
