"""Matched distance-only and signal-aware single-policy replays."""
import sys
from pathlib import Path
import numpy as np
import torch
from experiments.evaluate_consensus import checked
from experiments.evaluate_loop import align, measure
from experiments.evaluate_multimodal import save
from experiments.train_bc import histories
from experiments.train_distill import blend, load_student, ade
from experiments.train_ppo import OUT, SEEDS, read_replay, verified
from experiments.closed_loop import run
from src.features.hdmap import read_map
from src.features.signals import SignalContext
from src.models.signal_policy import SignalHead, signal_terms

MODES = ("distance", "light")


def train(layers, seed):
    d = read_replay("train")
    pack = torch.load(OUT / f"distill_data_{seed}.pt", weights_only=True, map_location="cpu")
    assert (pack["seed"], pack["digest"]) == (seed, verified())
    np.testing.assert_array_equal(d["idx"], pack["idx"].numpy())
    x, prior, pred, _, truth = pack["data"]
    with np.load(OUT / "lights_train.npz") as cache:
        np.testing.assert_array_equal(d["idx"], cache["idx"])
        feat = torch.from_numpy(cache["features"].reshape(-1, 7))
    v = []
    for ids in histories():
        i, j = ids[-2:]
        delta = d["poses"][:, j, :2] - d["poses"][:, i, :2]
        v.append(np.linalg.norm(delta, axis=1) / (d["times"][:, j] - d["times"][:, i]))
    speed = torch.tensor(np.concatenate(v), dtype=torch.float32)
    torch.testing.assert_close(speed.log1p(), x[:, 0, 17], atol=1e-5, rtol=1e-5)
    student = load_student(layers, d["parent"], seed, "student")
    valid, _ = signal_terms(pred, speed, feat, "light")
    with torch.no_grad():
        logits = student.model(x[valid], prior[valid])[0].logits
    pred, speed, feat, truth = [a[valid] for a in (pred, speed, feat, truth)]
    print(seed, "eligible/red/green/change", len(speed), feat[:, 2:5].sum(0), flush=True)
    rows, heads = [], {}
    for mode in MODES:
        head = SignalHead(mode)
        opt = torch.optim.Adam(head.parameters(), lr=.03)
        for step in range(101):
            score = head(logits, pred, speed, feat)
            error = ade(blend(pred, score.softmax(1)), truth)
            if step in (0, 100):
                rows.append([seed, mode, step, len(speed), int(feat[:, 2].sum()),
                             int(feat[:, 3].sum()), int(feat[:, 4].sum()), error.item()])
            if step == 100:
                break
            loss = error + .001 * head.weight.square().sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        heads[mode] = head.eval()
        print(mode, rows[-1], head.weight.detach(), flush=True)
    save(f"signal_fit_{seed}", "seed model step examples red green changes train_ade", rows)
    torch.save({k:h.state_dict() for k,h in heads.items()}, OUT / f"signal_heads_{seed}.pt")
    return student, heads


class SignalPolicy:
    def __init__(self, student, head, signals):
        self.student, self.head, self.signals = student, head, signals
        self.tick = 0
        self.active = []

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        pred, prior, obs = self.student.encode_candidates(pose, raw, actors)
        dist, _ = self.student.model(obs, prior)
        v = torch.tensor(np.linalg.norm(raw[:, 6:8], axis=1) / raw[:, 11], dtype=torch.float32)
        feat = torch.from_numpy(self.signals.features(pose, self.tick))
        valid, _ = signal_terms(pred, v, feat, self.head.mode)
        self.active.append(valid.numpy())
        self.tick += 1
        scores = self.head(dist.logits, pred, v, feat)
        prob = torch.where(valid[:, None], scores.softmax(1), dist.probs)
        return blend(pred, prob).numpy()


def evaluate(path, seed):
    assert seed in SEEDS
    torch.set_num_threads(3)
    layers = read_map(path)
    student, heads = train(layers, seed)
    d = read_replay("dev")
    with np.load(OUT / "train.npz") as z:
        for k in ("T", "parent"):
            assert set(z[k]).isdisjoint(d[k])
    signals = SignalContext(path, layers, OUT / "signals_dev.npz", d)
    result = dict(idx=d["idx"], parent=d["parent"])
    baseline = checked(OUT / f"distill_metrics_{seed}.npz", d, "student/")
    result.update({"student/" + k:v for k, v in baseline.items()})
    rings = list(layers[1].values()) + layers[2]
    with np.load(OUT / f"student_dev_{seed}.npz") as z:
        np.testing.assert_array_equal(z["idx"], d["idx"])
        original = z["trace"]
    for mode, head in heads.items():
        policy = SignalPolicy(student, head, signals)
        trace = run(policy, "greedy", d["poses"][:, :5], d["times"][:, :5], d["boxes"], d["offsets"])
        active = np.stack(policy.active, 1)
        assert active.shape == (len(trace), 12)
        keep = ~active.any(1)
        np.testing.assert_allclose(trace[keep], original[keep], atol=1e-5, rtol=0)
        np.savez(OUT / f"signal_{mode}_{seed}.npz", idx=d["idx"], trace=trace, active=active)
        pose = align(trace, d["times"][:, 4:])
        stats = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
        stats["reaches_2m"] = (np.linalg.norm(pose[:, :, :2]-pose[:, :1, :2], axis=2).max(1)>=2).astype(float)
        result.update({mode + "/" + k:v for k,v in stats.items()})
        print(mode, seed, "affected", (~keep).sum(), flush=True)
    np.savez(OUT / f"signal_metrics_{seed}.npz", **result)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]), int(sys.argv[2]))
