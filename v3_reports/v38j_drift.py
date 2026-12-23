"""Run from the extracted pilot directory using python - via SSH stdin."""
import json
import numpy as np
import torch
from v3_reports import v38j_pilot as pilot


def diagnose(data, arm, cpu, gpu):
    gap = np.linalg.norm(cpu[0][:,:,:2]-gpu[0][:,:,:2], axis=-1)
    if not np.isfinite(gap).all():
        raise ValueError("Invalid position difference")
    ref = np.abs(cpu[2]["final_error"] - data[arm+"final_error"])
    bad = np.flatnonzero((gap.max(1) > .001) | (ref > .001))
    for i in bad:
        hit = np.flatnonzero(gap[i] > .001)
        tick = int(gap[i].argmax())
        at = int(hit[0]) if len(hit) else None
        yield dict(arm=arm, clip=int(data["ids"][i]), peak_tick=tick,
                   peak_mm=float(gap[i,tick]*1000), first_over_mm_tick=at,
                   cpu_reference_final_error_diff_mm=float(ref[i]*1000),
                   cpu_choices=cpu[1][i].tolist(), cuda_choices=gpu[1][i].tolist(),
                   position_mm=np.round(gap[i]*1000,5).tolist())


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    inputs = pilot.load()
    for arm in pilot.ARMS:
        cpu = pilot.run(inputs, "cpu", arm)
        gpu = pilot.run(inputs, "cuda", arm)
        print(arm, json.dumps(pilot.compare(cpu,gpu)), flush=True)
        for row in diagnose(inputs[0], arm, cpu, gpu):
            print(json.dumps(row), flush=True)
