"""Cache logged training features and report initial decision coverage."""
import sys
from pathlib import Path
import numpy as np
from experiments.evaluate_multimodal import save
from experiments.evaluate_progress import groups
from experiments.prepare_signals import FRAMES
from experiments.train_ppo import OUT, read_replay
from src.features.hdmap import read_map
from src.features.signals import SignalContext


def audit(path):
    layers = read_map(path)
    rows, follow = [], []
    for part in ("train", "dev"):
        d = read_replay(part)
        signals = SignalContext(path, layers, OUT / f"signals_{part}.npz", d)
        steps = 7 if part == "train" else 1
        feats = np.stack([signals.features(d["poses"][:, FRAMES[4+j]], j) for j in range(steps)])
        np.savez(OUT / f"lights_{part}.npz", idx=d["idx"], features=feats)
        # Post-hoc only: keep the original pose fixed to query the same approach.
        initial = d["poses"][:, 4]
        later = np.stack([signals.features(initial, tick) for tick in range(1, 12)])
        for group, mask in groups(d).items():
            selected = mask & (feats[0, :, 2] > 0)
            subsequent = later[:, selected]
            green_seen = (subsequent[:, :, 3] > 0).any(0)
            all_red = (subsequent[:, :, 2] > 0).all(0)
            follow.append([part, group, selected.sum(), green_seen.sum(), all_red.sum(),
                           (~green_seen & ~all_red).sum()])
            a = feats[0, mask]
            red, green = a[:, 2] > 0, a[:, 3] > 0
            assert (a[:, 0] == a[:, [2,3,5,6]].sum(1)).all()
            rows.append([part, group, len(a), int(signals.present[mask, 4].sum()),
                         *[int(a[:, j].sum()) for j in (0, 5, 6, 2, 3)],
                         int(a[green, 4].sum()), int(a[red, 4].sum())])
            print(rows[-1])
        print(part, "anchor totals", feats.sum((0, 1)), flush=True)
    save("signal_followup", "split subset initial_red later_green always_red incomplete_no_green", follow)
    save("signal_coverage", "split subset episodes any_status approach missing conflict red green "
         "recent_to_green recent_to_red", rows)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
