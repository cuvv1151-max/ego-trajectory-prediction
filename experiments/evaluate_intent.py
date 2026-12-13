"""Four-class diagnosis at t=0 and matched six-second development replay."""
import csv
from pathlib import Path
import sys
import numpy as np
import torch

from experiments.evaluate_bc import summary
from experiments.evaluate_consensus import checked
from experiments.evaluate_loop import align, measure
from experiments.evaluate_multimodal import save
from experiments.train_bc import histories
from experiments.train_distill import blend
from experiments.train_intent import EPOCHS, LOSS_WEIGHTS, targets
from experiments.train_ppo import OUT, SEEDS, Selector, read_replay, verified
from src.features.hdmap import read_map
from src.models.intent import CLASSES, IntentNet, reweight

METHODS = ("student", "traj_only", "aux", "fusion", "balanced", "balanced_fusion")


class IntentPolicy(Selector):
    first = None

    @torch.no_grad()
    def plan(self, mode, pose, raw, actors):
        pred, prior, obs = self.encode_candidates(pose, raw, actors)
        speed = torch.tensor(np.linalg.norm(raw[:, 6:8], axis=1)/raw[:, 11], dtype=torch.float32)
        scores, logits = self.model(obs, prior, speed)
        if self.first is None:
            self.first = (speed, logits)
        if mode.endswith("fusion"):
            scores = reweight(scores, logits, pred, speed)
        return blend(pred, scores.softmax(1)).numpy()


def evaluate(path, seed, extra=False):
    assert seed in SEEDS
    torch.set_num_threads(3)
    d = read_replay("dev")
    with np.load(OUT / "train.npz") as tr:
        for key in ("parent", "T"):
            assert set(tr[key]).isdisjoint(d[key])
    result = dict(idx=d["idx"], parent=d["parent"])
    base = checked(OUT / f"distill_metrics_{seed}.npz", d, "student/")
    result.update({"student/" + k:v for k, v in base.items()})
    layers = read_map(path)
    rings = list(layers[1].values()) + layers[2]
    if extra:
        result.update(checked(OUT / f"intent_metrics_{seed}.npz", d))
    for name in (METHODS[-2:] if extra else METHODS[1:]):
        source = {"fusion":"aux", "balanced_fusion":"balanced"}.get(name, name)
        pack = torch.load(OUT / f"intent_{source}_{seed}.pt", weights_only=True, map_location="cpu")
        assert (pack["seed"], pack["digest"], pack["epochs"], pack["alpha"]) == (
            seed, verified(), EPOCHS, LOSS_WEIGHTS[source])
        model = IntentNet(pack["width"])
        model.load_state_dict(pack["state"])
        policy = IntentPolicy(layers, d["parent"], seed, model.eval(), "ppo_v3")
        trace = policy.rollout(d, name)
        if name in ("aux", "balanced"):
            speed, y = targets(d, histories()[:1])
            torch.testing.assert_close(policy.first[0], speed, atol=1e-5, rtol=1e-5)
            logits = policy.first[1]
            tag = "intent" if name == "aux" else "balanced"
            np.savez(OUT / f"{tag}_cls_{seed}.npz", idx=d["idx"], y=y.numpy(), logits=logits.numpy())
        elif name.endswith("fusion"):
            torch.testing.assert_close(logits, policy.first[1])
        np.testing.assert_allclose(trace[:, 0, :3], d["poses"][:, 4])
        np.savez(OUT / f"intent_{name}_dev_{seed}.npz", idx=d["idx"], trace=trace)
        pose = align(trace, d["times"][:, 4:])
        stats = measure(pose, d["poses"][:, 4:], d["boxes"], d["offsets"], rings, trace)
        peak = np.linalg.norm(pose[:, :, :2] - pose[:, :1, :2], axis=2).max(1)
        stats["reaches_2m"] = (peak >= 2).astype(float)
        result.update({name + "/" + k:v for k, v in stats.items()})
        print(seed, name, stats["mean_error"].mean(), flush=True)
    np.savez(OUT / f"intent_metrics_{seed}.npz", **result)


def classification(y, pred):
    cm = np.bincount(4*y + pred, minlength=16).reshape(4, 4)
    support, calls, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    return cm, np.column_stack([tp/np.maximum(calls, 1), tp/np.maximum(support, 1),
                               2*tp/np.maximum(support+calls, 1)])


def aggregate():
    rows, matrices, scores = [], [], []
    dev = read_replay("dev")
    _, y = targets(dev, histories()[:1])
    for seed in SEEDS:
        for method in LOSS_WEIGHTS:
            with (OUT / f"intent_train_{method}_{seed}.csv").open() as f:
                header, *records = csv.reader(f)
            assert len(records) == EPOCHS
            rows.extend(records)
        for method, tag in (("aux", "intent"), ("balanced", "balanced")):
            with np.load(OUT / f"{tag}_cls_{seed}.npz") as z:
                np.testing.assert_array_equal(z["idx"], dev["idx"])
                np.testing.assert_array_equal(y.numpy(), z["y"])
                cm, metrics = classification(z["y"], z["logits"].argmax(1))
            for i, label in enumerate(CLASSES):
                matrices.append([method, seed, label, *cm[i]])
                scores.append([method, seed, label, cm[i].sum(), *metrics[i]])
            scores.append([method, seed, "macro", cm.sum(), *metrics.mean(0)])
    save("intent_training", " ".join(header), rows)
    save("intent_confusion", "model seed actual " + " ".join(CLASSES), matrices)
    save("intent_classification", "model seed label support precision recall f1", scores)
    summary("intent", METHODS, [(m, b) for j, m in enumerate(METHODS) for b in METHODS[:j]])


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        aggregate()
    else:
        evaluate(Path(sys.argv[1]), int(sys.argv[2]), "--extra" in sys.argv[3:])
