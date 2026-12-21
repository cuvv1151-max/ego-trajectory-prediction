"""Recall denominator across all views, including abstentions, once per scan point."""
import json
import numpy as np
from v5.fusion57 import OUT,KIT,reference


def report(folder):
    tasks = json.loads((KIT/'tasks.json').read_text())
    annotations = json.loads((OUT/'reference.json').read_text())
    metrics = json.loads((folder/'median/metrics.json').read_text())
    totals = {1:0,2:0}
    for token in sorted({t['token'] for t in tasks}):
        with np.load(OUT/token/'scan.npz') as scan:
            truth = reference(scan['points'],scan['world'],annotations[token])
        seen = np.zeros(len(truth),bool)
        for t in tasks:
            if t['token']==token:
                with np.load(OUT/token/(t['camera']+'.npz')) as view:
                    seen[view['ids']] = True
        for c in totals:
            totals[c] += int(np.count_nonzero(truth[seen]&c))
    for c,label in [(1,'vehicle'),(2,'pedestrian')]:
        hit = metrics[label]['matched']
        print(label,hit,'of',totals[c],hit/totals[c] if totals[c] else None)


if __name__=='__main__':
    import sys
    from pathlib import Path
    report(Path(sys.argv[1]))
